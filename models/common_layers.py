"""Transformer 共用基礎層（自原版 simple_transformer 抽出，供 v3 模型使用）。

包含：
- `PositionalEmbedding`: 正弦波位置編碼 PE(t)
- `ChordEncoder`: 和弦查表嵌入（對應圖二 式 (4)）
- `MHAttention`: 雙向 Multi-Head Self-Attention（無 causal mask）
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from dataloader.pop_common import MODES, N_ROOT, NO_ROOT, QUALITIES, STEPS_PER_BAR


class PositionalEmbedding(nn.Module):
    """正弦波位置編碼 PE(t)。"""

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
    """W_c e(φ(c_k))：和弦查表嵌入，僅加在遮罩區小節（對應圖二 式 (4)）。

    cond:
        - "none": 不使用和弦條件
        - "abs" : 絕對和弦 φ = (root, quality)
        - "rel" : 相對和弦 φ = ((root - tonic) mod 12, quality, mode)，對移調不變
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
        """將 (..., 4) 的 (root, quality, tonic, mode) 映射為查表索引。"""
        root, quality, tonic, mode = chord.unbind(-1)
        if self.cond == "abs":
            return root * len(QUALITIES) + quality
        degree = torch.where(root == NO_ROOT, root, (root - tonic) % 12)
        return (degree * len(QUALITIES) + quality) * len(MODES) + mode

    def forward(self, chord, mask):
        """chord `(B, bars, 4)`、mask `(B, T)` -> `(B, T, dim)`，遮罩區以外為 0。"""
        c = self.W_c(self.e(self.phi(chord)))             # (B, bars, dim)
        c = c.repeat_interleave(STEPS_PER_BAR, dim=1)     # 廣播到每個 16 分音符格點
        return c * mask.unsqueeze(-1)


class MHAttention(nn.Module):
    """雙向 Multi-Head Self-Attention（沒有 causal mask，可同時看前後文 A 與 C）。"""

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
