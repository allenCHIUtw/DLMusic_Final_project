"""PR-derived pre-LN bidirectional SA -> gated humming CA -> FFN.

The roll embedding/heads and music padding mask are deliberate extensions.
No labels are accepted by the numerical network.
"""
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from hum2edit.domain import PipelineError
from hum2edit.adapters.tokenizer import PR_SPEC, ROLL_SPEC


@dataclass(frozen=True)
class NetworkConfig:
    dim: int = 256
    layers: int = 8
    heads: int = 8
    dropout: float = 0.1
    max_len: int = 512
    cell_dim: int = 8
    gate: bool = True
    chord_condition: bool = False

    def __post_init__(self):
        for name in ('dim', 'layers', 'heads', 'max_len', 'cell_dim'):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise PipelineError(f'{name} must be a positive integer')
        if type(self.chord_condition) is not bool:
            raise PipelineError("network.chord_condition must be boolean")
        if self.dim % 2 or self.dim % self.heads:
            raise PipelineError('dim must be even and divisible by heads')
        if not math.isfinite(self.dropout) or not 0 <= self.dropout < 1 or type(self.gate) is not bool:
            raise PipelineError('Invalid dropout/gate')


class HumEncoder(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.pitch = nn.Embedding(50, dim)
        self.feat = nn.Sequential(nn.Linear(5, dim), nn.GELU(), nn.Linear(dim, dim))
        self.null = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.norm = nn.LayerNorm(dim)

    def forward(self, hum, target, hum_on, pe):
        count = target.sum(1)
        length = int(count.max())
        order = torch.sort((~target).to(torch.int8), dim=1, stable=True).indices[:, :length]
        h = hum.gather(1, order[..., None].expand(-1, -1, 3))
        rel, voiced, onset = h.unbind(-1)
        idx = torch.where(voiced > 0, rel.round().clamp(-24, 24) + 24, 49).long()
        angle = 2 * math.pi * rel / 12
        features = torch.stack([rel / 12, angle.sin() * voiced, angle.cos() * voiced, voiced, onset], -1)
        memory = self.pitch(idx) + self.feat(features) + pe[order]
        valid = (torch.arange(length, device=target.device)[None] < count[:, None]) & hum_on[:, None]
        memory = torch.cat([self.null.expand(len(hum), 1, -1), memory], 1)
        valid = torch.cat([torch.ones(len(hum), 1, dtype=torch.bool, device=target.device), valid], 1)
        return self.norm(memory), valid


class SelfAttention(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)

    def forward(self, h, valid):
        n, t, d = h.shape
        q, k, v = self.qkv(h).view(n, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=valid[:, None, None, :],
                                             dropout_p=self.dropout if self.training else 0.0)
        return self.out(out.transpose(1, 2).reshape(n, t, d))


class CrossAttention(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, 2 * dim)
        self.out = nn.Linear(dim, dim)

    def forward(self, h, memory, valid):
        n, t, d = h.shape
        q = self.q(h).view(n, t, self.heads, -1).transpose(1, 2)
        k, v = self.kv(memory).view(n, memory.size(1), 2, self.heads, -1).permute(2, 0, 3, 1, 4)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=valid[:, None, None, :],
                                             dropout_p=self.dropout if self.training else 0.0)
        return self.out(out.transpose(1, 2).reshape(n, t, d))


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config.dim
        self.ln1, self.ln2, self.ln3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.sa = SelfAttention(d, config.heads, config.dropout)
        self.ca = CrossAttention(d, config.heads, config.dropout)
        self.ffn = nn.Sequential(nn.Linear(d, 4*d), nn.GELU(), nn.Dropout(config.dropout), nn.Linear(4*d, d))
        self.drop = nn.Dropout(config.dropout)
        self.alpha = nn.Parameter(torch.zeros(())) if config.gate else None

    def forward(self, h, music_valid, memory, memory_valid):
        u = h + self.drop(self.sa(self.ln1(h), music_valid))
        gate = self.alpha.tanh() if self.alpha is not None else 1.0
        v = u + gate * self.drop(self.ca(self.ln2(u), memory, memory_valid))
        return v + self.drop(self.ffn(self.ln3(v)))


class BidirectionalNetwork(nn.Module):
    def __init__(self, spec, config=NetworkConfig()):
        super().__init__()
        if spec not in (PR_SPEC, ROLL_SPEC):
            raise PipelineError('Unsupported numerical ModelSpec')
        self.spec, self.config = spec, config
        d = config.dim
        if spec == PR_SPEC:
            self.embed = nn.ModuleList(nn.Embedding(n, d) for n in (132, 132, 4098, 11))
            for embedding in self.embed:
                nn.init.normal_(embedding.weight, std=d ** -0.5)
            self.heads = nn.ModuleList(nn.Linear(d, n) for n in (130, 130, 4096, 9))
        else:
            self.state_embed = nn.ModuleList(nn.Embedding(5, config.cell_dim) for _ in range(3))
            self.velocity_embed = nn.ModuleList(nn.Embedding(11, config.cell_dim) for _ in range(3))
            self.roll_projection = nn.Linear(3 * 128 * config.cell_dim * 2, d)
            # Flattened OFF/NO_VEL cells share a large constant component. Without
            # normalization the projection can grow enough to swamp temporal PE.
            self.roll_input_norm = nn.LayerNorm(d)
            self.state_heads = nn.ModuleList(nn.Linear(d, 128 * 3) for _ in range(3))
            self.velocity_heads = nn.ModuleList(nn.Linear(d, 128 * 8) for _ in range(3))
        pos = torch.arange(config.max_len)[:, None]
        freq = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
        pe = torch.zeros(config.max_len, d)
        pe[:, 0::2], pe[:, 1::2] = (pos * freq).sin(), (pos * freq).cos()
        self.register_buffer('pe', pe, persistent=False)
        self.hum = HumEncoder(d)
        self.chord_encoder = (nn.Sequential(nn.Linear(12, 64), nn.GELU(), nn.Linear(64, d))
                              if config.chord_condition else None)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.layers))
        self.norm = nn.LayerNorm(d)

    def forward(self, condition, select=None, hum_on=None, chord_on=None):
        x = condition.music
        if condition.spec != self.spec:
            raise PipelineError('Network and input ModelSpec differ')
        n, t = x.shape[:2]
        if t > self.config.max_len:
            raise PipelineError('Input exceeds network max_len')
        valid, target = condition.valid_mask, condition.target_mask
        if valid.shape != (n, t) or not valid.any(1).all() or (target & ~valid).any():
            raise PipelineError('Invalid music padding/target mask')
        if select is not None and (select.shape != valid.shape or (select & ~valid).any()):
            raise PipelineError('Output selection includes padding')
        if not torch.isfinite(condition.humming).all():
            raise PipelineError('Nonfinite humming features')
        if self.spec == PR_SPEC:
            h = sum(e(x[..., k]) for k, e in enumerate(self.embed)) * math.sqrt(self.config.dim / 4)
        else:
            cells = [torch.cat([self.state_embed[r](x[:, :, r, :, 0]),
                                self.velocity_embed[r](x[:, :, r, :, 1])], -1) for r in range(3)]
            h = self.roll_input_norm(self.roll_projection(torch.stack(cells, 2).flatten(2)))
        h = h + self.pe[:t]
        if self.chord_encoder is not None and condition.chords is not None:
            chords, available = condition.chords, condition.chord_available
            if (chords.shape != (n, t, 12) or available is None or available.shape != (n, t)
                    or available.dtype != torch.bool or not torch.isfinite(chords).all()
                    or ((chords != 0) & (chords != 1)).any()):
                raise PipelineError('Invalid grid16 chord features/mask')
            if chord_on is None:
                chord_on = torch.ones(n, dtype=torch.bool, device=x.device)
            if chord_on.shape != (n,) or chord_on.dtype != torch.bool:
                raise PipelineError('chord_on must be one bool per sample')
            gate = valid & target & available & chord_on[:, None]
            h = h + self.chord_encoder(chords.to(h.dtype)) * gate[..., None].to(h.dtype)
        h = self.drop(h)
        if hum_on is None:
            hum_on = torch.ones(n, dtype=torch.bool, device=x.device)
        memory, memory_valid = self.hum(condition.humming, target, hum_on, self.pe)
        for block in self.blocks:
            h = block(h, valid, memory, memory_valid)
        h = self.norm(h)
        if select is not None:
            h = h[select]
        if self.spec == PR_SPEC:
            return {name: head(h) for name, head in zip(('melody', 'bass', 'harmony', 'velocity'), self.heads)}
        shape = h.shape[:-1]
        state = torch.stack([head(h).reshape(*shape, 128, 3) for head in self.state_heads], -3)
        velocity = torch.stack([head(h).reshape(*shape, 128, 8) for head in self.velocity_heads], -3)
        return {'state': state, 'velocity': velocity}
