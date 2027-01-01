"""和弦條件式 Masked Infilling Transformer（雙向 encoder）。

    h_t = E(x_t) + PE(t) + Σ_{k∈M} 1[t ∈ bar k] · W_c e(φ(c_k))
    p_θ(x_t | x_C, c_M) = softmax(Linear(Encoder(h)))
    L = -Σ_{t∈M} log p_θ(x_t | x_C, c_M)

    python Models/simple_transformer.py     # 檢查 shape 與參數量
"""
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataloader.POPloader import (MODES, N_OUT, N_ROOT, N_TOKENS, NO_ROOT,
                                  QUALITIES, STEPS_PER_BAR)


class PositionalEmbedding(nn.Module):
    """Sinusoidal PE(t)。"""

    def __init__(self, dim, max_len):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1)
        freq = torch.exp(torch.arange(0, dim, 2) * (-math.log(10000.0) / dim))
        pe = torch.zeros(max_len, dim)
        pe[:, 0::2] = torch.sin(pos * freq)
        pe[:, 1::2] = torch.cos(pos * freq)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, length):
        return self.pe[:length]


class ChordEncoder(nn.Module):
    """W_c e(φ(c_k))：和弦查表嵌入。

    cond = "none" Ⓐ  沒有和弦
           "abs"  Ⓑ  φ = (root, quality)
           "rel"  Ⓒ  φ = ((root - tonic) mod 12, quality, mode)，移調不變
    """

    def __init__(self, cond, dim, chord_dim=64):
        super().__init__()
        assert cond in ("none", "abs", "rel"), cond
        self.cond = cond
        if cond != "none":
            n_phi = N_ROOT * len(QUALITIES) * (len(MODES) if cond == "rel" else 1)
            self.e = nn.Embedding(n_phi, chord_dim)
            self.W_c = nn.Linear(chord_dim, dim, bias=False)

    def phi(self, chord):
        """(..., 4) 的 root, quality, tonic, mode -> 查表 index"""
        root, quality, tonic, mode = chord.unbind(-1)
        if self.cond == "abs":
            return root * len(QUALITIES) + quality
        degree = torch.where(root == NO_ROOT, root, (root - tonic) % 12)
        return (degree * len(QUALITIES) + quality) * len(MODES) + mode

    def forward(self, chord, mask):
        """chord (B, bars, 4)、mask (B, T) -> (B, T, dim)，遮罩區以外為 0"""
        c = self.W_c(self.e(self.phi(chord)))                   # (B, bars, dim)
        c = c.repeat_interleave(STEPS_PER_BAR, dim=1)           # 逐小節廣播
        return c * mask.unsqueeze(-1)


class MHAttention(nn.Module):
    """雙向 multi-head self-attention（沒有 causal mask）。"""

    def __init__(self, dim, heads, dropout):
        super().__init__()
        assert dim % heads == 0
        self.heads, self.dropout = heads, dropout
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)

    def forward(self, h):
        B, T, D = h.shape
        q, k, v = self.qkv(h).view(B, T, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        h = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        return self.out(h.transpose(1, 2).reshape(B, T, D))


class EncoderBlock(nn.Module):
    """Pre-norm：h + Attn(LN(h))，h + FFN(LN(h))。"""

    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = MHAttention(dim, heads, dropout)
        self.ffn = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(4 * dim, dim))
        self.drop = nn.Dropout(dropout)

    def forward(self, h):
        h = h + self.drop(self.attn(self.norm1(h)))
        return h + self.drop(self.ffn(self.norm2(h)))


class SimpleTransformer(nn.Module):
    def __init__(self, cond="none", dim=384, layers=8, heads=6, dropout=0.1, max_len=512):
        super().__init__()
        self.token = nn.Embedding(N_TOKENS, dim)
        nn.init.normal_(self.token.weight, std=dim ** -0.5)
        self.scale = math.sqrt(dim)     # 讓 E(x) 與 PE 的量級相當
        self.pos = PositionalEmbedding(dim, max_len)
        self.chord = ChordEncoder(cond, dim)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(EncoderBlock(dim, heads, dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, N_OUT)

    def forward(self, x, mask, chord=None):
        """x (B, T)、mask (B, T) bool、chord (B, bars, 4) -> logits (B, T, N_OUT)"""
        h = self.token(x) * self.scale + self.pos(x.size(1))
        if self.chord.cond != "none":
            h = h + self.chord(chord, mask)
        h = self.drop(h)
        for block in self.blocks:
            h = block(h)
        return self.head(self.norm(h))


def infilling_loss(logits, target, mask):
    """只在遮罩區 M 上算 cross-entropy，取每個 token 的平均（nats）。"""
    return F.cross_entropy(logits[mask], target[mask])


if __name__ == "__main__":
    x = torch.randint(0, N_OUT, (2, 16 * STEPS_PER_BAR))
    mask = torch.zeros_like(x, dtype=torch.bool)
    mask[:, 64:128] = True
    chord = torch.zeros(2, 16, 4, dtype=torch.long)
    for cond in ("none", "abs", "rel"):
        model = SimpleTransformer(cond)
        logits = model(x, mask, chord)
        n = sum(p.numel() for p in model.parameters())
        print(f"{cond:4s} logits {tuple(logits.shape)}  {n / 1e6:.2f}M params  "
              f"loss {infilling_loss(logits, x, mask).item():.3f}")
