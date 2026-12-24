"""【V5A3】哼唱＋和弦條件式補全 Transformer：逐格和弦（規格第 2 節），其餘和 V5A2 相同。

和弦（唯一的模型改動；仍只在輸入端加一次，cross-attention 的 K/V 只有哼唱）
    輸入 (B, T, 6)，每格查自己的和弦；查表沿用 V5A2 的「根音×性質×調式」合用表，權重形狀不變
    chord_scope  mask：只加在遮罩格（同 V5A2）；all：前後文也加
    chord_bass   加和弦低音（轉位）嵌入；chord_onset 加「這格換和弦」嵌入。兩者從 0 開始，所以初始輸出和沒開時相同

沿用 V5A2 的三個開關（全關 = V5A1；V5A1、V5A2 的 checkpoint 都能直接載入）：
    hum_k      每個 16 分格切 K 小段；第 j 段（0 起算）位置 u_j = (j + 0.5)/K。K = 1 就是 V5A1 的整數格位置
    time_bias  cross-attention 加 −(t − u_j)² / 2w²；w 每層一個、可學，初始 4 格。∅ token 與 B 以外的格不加
    copy       旋律起音的音高 = (1 − g)·照抄分佈 + g·模型自己的分佈；要不要起音、HOLD、REST 仍由模型決定

t 用格子的中心（t + 0.5）計算，和 u_j 同一把尺；逐格對齊時 t 與 u_j 的差才會剛好是 0。
旋律輸出是 log p^mel，對它再做 softmax 不變，所以 CE、風格損失、抽樣都能直接使用。

    python models/hum_chord_transformer_v5a3.py          # 自我檢查（含：每小節和弦時和 V5A1、V5A2 輸出相同）
"""
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataloader.chord_timeline_v5a3 import BASS_, N_CHORD, ONSET, TONIC, finalize, repeat_bars  # noqa: E402
from dataloader.pop_common import NO_ROOT, N_ROOT  # noqa: E402
from dataloader.POPloader_v5a3 import HOLD, MEL, N_IN, N_OUT, STEPS_PER_BAR  # noqa: E402
from models.common_layers import ChordEncoder, MHAttention, PositionalEmbedding  # noqa: E402


class CellChordEncoder(ChordEncoder):
    """Φ_t = W_c [ e(φ(c_t)) + e_β(φ(β_t)) + flag_t · e_on ]。e 與 W_c 的名稱、形狀和 ChordEncoder 相同。"""

    def __init__(self, cond, dim, scope="mask", bass=False, onset=False, chord_dim=64):
        super().__init__(cond, dim, chord_dim)
        assert scope in ("mask", "all"), scope
        if cond == "none" and (bass or onset or scope == "all"):
            raise ValueError("chord = none 時不能開 chord_bass、chord_onset 或 chord_scope = all")
        self.scope = scope
        self.e_bass = nn.Parameter(torch.zeros(N_ROOT, chord_dim)) if bass else None     # 不用亂數：各組的初始權重相同
        self.e_on = nn.Parameter(torch.zeros(chord_dim)) if onset else None

    def forward(self, chord, mask):
        """chord (B, T, 6)、mask (B, T) -> (B, T, dim)"""
        if chord.shape[1:] != (mask.shape[1], N_CHORD):
            raise ValueError(f"和弦要是逐格的 (B, {mask.shape[1]}, {N_CHORD})，現在是 {tuple(chord.shape)}")
        z = self.e(self.phi(chord[..., :4]))
        if self.e_bass is not None:
            b = chord[..., BASS_]
            if self.cond == "rel":
                b = torch.where(b == NO_ROOT, b, (b - chord[..., TONIC]) % 12)
            z = z + self.e_bass[b]
        if self.e_on is not None:
            z = z + chord[..., ONSET, None] * self.e_on
        z = self.W_c(z)
        return z if self.scope == "all" else z * mask.unsqueeze(-1)


def sin_pe(pos, dim):
    """任意（可為小數）位置的正弦位置編碼，公式同 PositionalEmbedding。pos (...,) -> (..., dim)"""
    freq = torch.exp(torch.arange(0, dim, 2, device=pos.device) * (-math.log(10000.0) / dim))
    ang = pos.float().unsqueeze(-1) * freq
    return torch.stack([torch.sin(ang), torch.cos(ang)], -1).flatten(-2)


class CrossAttention(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, 2 * dim)
        self.out = nn.Linear(dim, dim)      # W_o：正常初始化（gate 從 0 開始，所以 W_o 不能也是 0）

    def forward(self, u, c, valid, bias=None):
        """valid (B, L) bool；bias (B, T, L)：加在 attention 分數上的時間偏好"""
        B, T, D = u.shape
        L, H = c.size(1), self.heads
        q = self.q(u).view(B, T, H, -1).transpose(1, 2)
        k, v = self.kv(c).view(B, L, 2, H, -1).permute(2, 0, 3, 1, 4)
        attn = valid[:, None, None, :]
        if bias is not None:
            attn = bias.to(q.dtype)[:, None].masked_fill(~attn, -torch.inf)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=attn, dropout_p=self.dropout if self.training else 0.0)
        return self.out(o.transpose(1, 2).reshape(B, T, D))


class HumEncoderLayer(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.sa = CrossAttention(dim, heads, dropout)           # q、k、v 都來自哼唱本身
        self.ffn = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * dim, dim))
        self.drop = nn.Dropout(dropout)

    def forward(self, c, valid):
        y = self.ln1(c)
        c = c + self.drop(self.sa(y, y, valid))
        return c + self.drop(self.ffn(self.ln2(c)))


class HumEncoder(nn.Module):
    """E_h（式 10）：小段特徵 → d 維，加上位置 u_j 的編碼，過雙向編碼層，最前面接 ∅ token。"""

    def __init__(self, dim, max_rel=24, layers=2, heads=8, dropout=0.1):
        super().__init__()
        self.max_rel, self.dim = max_rel, dim
        self.pitch = nn.Embedding(2 * max_rel + 2, dim)        # 四捨五入的相對音高；最後一個 = 無聲
        self.feat = nn.Sequential(nn.Linear(5, dim), nn.GELU(), nn.Linear(dim, dim))
        self.layers = nn.ModuleList(HumEncoderLayer(dim, heads, dropout) for _ in range(layers))
        self.null = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.norm = nn.LayerNorm(dim)

    def forward(self, hum, cells, hum_on, pos):
        """hum (B, J, 3)、cells (B, J) 有效小段、pos (B, J) 在視窗中的位置 -> C (B, 1+J, d)、valid (B, 1+J)"""
        B, J, _ = hum.shape
        rel, voiced, onset = hum.unbind(-1)
        idx = torch.where(voiced > 0, rel.round().clamp(-self.max_rel, self.max_rel) + self.max_rel,
                          torch.full_like(rel, 2 * self.max_rel + 1)).long()
        ang = 2 * math.pi * rel / 12
        feats = torch.stack([rel / 12, torch.sin(ang) * voiced, torch.cos(ang) * voiced, voiced, onset], -1)
        c = self.pitch(idx) + self.feat(feats) + sin_pe(pos, self.dim)
        if len(self.layers):
            keys = cells.clone()
            keys[:, 0] = True                                   # 至少一個 key，避免 NaN
            for layer in self.layers:
                c = layer(c, keys)
        c = torch.cat([self.null.expand(B, 1, -1).to(c.dtype), c], 1)
        valid = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=hum.device), cells & hum_on[:, None]], 1)
        return self.norm(c), valid


class Block(nn.Module):
    """pre-LN：SA → 門控 CA（可加時間偏好）→ FFN。"""

    def __init__(self, dim, heads, dropout, gate=True, time_bias=False, w_init=4.0):
        super().__init__()
        self.ln1, self.ln2, self.ln3 = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.sa = MHAttention(dim, heads, dropout)
        self.ca = CrossAttention(dim, heads, dropout)
        self.ffn = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * dim, dim))
        self.drop = nn.Dropout(dropout)
        self.alpha = nn.Parameter(torch.zeros(())) if gate else None
        self.log_w = nn.Parameter(torch.tensor(math.log(w_init))) if time_bias else None

    def gate(self):
        return torch.tanh(self.alpha) if self.alpha is not None else 1.0

    def forward(self, h, c, valid, dist2=None):
        u = h + self.drop(self.sa(self.ln1(h)))
        bias = -dist2 / (2 * torch.exp(2 * self.log_w)) if self.log_w is not None else None
        v = u + self.gate() * self.drop(self.ca(self.ln2(u), c, valid, bias))
        return v + self.drop(self.ffn(self.ln3(v)))


class PitchCopy(nn.Module):
    """式 (25)：由 attention 決定每個起音要抄哪一段哼唱的音高 d_j，再由閘門 g 和模型自己的分佈混合。"""

    def __init__(self, dim, w_init=4.0):
        super().__init__()
        self.q, self.k = nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.gate = nn.Linear(dim, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)                          # 一開始 g = 0.5
        self.log_w = nn.Parameter(torch.tensor(math.log(w_init)))

    def forward(self, h, c, draft, usable, dist2, logits):
        """h (B,T,d)；c (B,J,d)；draft (B,J)；usable (B,J) 有聲且哼唱開著；logits (B,T,130)
        -> log p^mel (B,T,130)、attention (B,T,J)、g (B,T)（不能照抄的樣本 g = 1）"""
        score = self.q(h).float() @ self.k(c).float().transpose(1, 2) / math.sqrt(h.size(-1))
        score = score - dist2 / (2 * torch.exp(2 * self.log_w))
        has = usable.any(1)
        score = score.masked_fill(~(usable | ~has[:, None])[:, None], -torch.inf)
        A = score.softmax(-1)
        p_copy = A.new_zeros(*A.shape[:2], HOLD).scatter_add(2, draft.clamp(min=0)[:, None].expand_as(A), A)
        logp = logits.float().log_softmax(-1)
        log_on = logp[..., :HOLD].logsumexp(-1, keepdim=True)
        z = self.gate(h).float()
        mix = torch.logaddexp(F.logsigmoid(-z) + torch.log(p_copy + 1e-10), F.logsigmoid(z) + logp[..., :HOLD] - log_on)
        out = torch.cat([log_on + mix, logp[..., HOLD:]], -1)
        g = torch.where(has[:, None], torch.sigmoid(z[..., 0]), 1.0)
        return torch.where(has[:, None, None], out, logp), A * has[:, None, None], g


class HumChordTransformer(nn.Module):
    def __init__(self, chord="rel", dim=256, layers=8, heads=8, dropout=0.1, gate=True, max_len=512,
                 hum_layers=0, bar_pos=False, hum_k=1, time_bias=False, copy=False, mute_unvoiced=False,
                 chord_scope="mask", chord_bass=False, chord_onset=False):
        """mute_unvoiced：哼唱完全無聲時自動關掉哼唱條件（文件 10.4）。新參數的預設值 = V5A1。chord_*：見 CellChordEncoder。"""
        super().__init__()
        self.embed = nn.ModuleList(nn.Embedding(n, dim) for n in N_IN)
        for e in self.embed:
            nn.init.normal_(e.weight, std=dim ** -0.5)
        self.scale = math.sqrt(dim / len(N_IN))
        self.pos = PositionalEmbedding(dim, max_len)
        self.chord = CellChordEncoder(chord, dim, chord_scope, chord_bass, chord_onset)
        self.hum = HumEncoder(dim, layers=hum_layers, heads=heads, dropout=dropout)
        self.bar_pos = nn.Embedding(STEPS_PER_BAR, dim) if bar_pos else None
        if bar_pos:
            nn.init.normal_(self.bar_pos.weight, std=0.02)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(Block(dim, heads, dropout, gate, time_bias) for _ in range(layers))
        self.norm = nn.LayerNorm(dim)
        self.heads = nn.ModuleList(nn.Linear(dim, n) for n in N_OUT)
        self.hum_k, self.time_bias, self.mute_unvoiced = hum_k, time_bias, mute_unvoiced
        self.copy = PitchCopy(dim) if copy else None

    def forward(self, x, mask, chord, hum, draft=None, chord_on=None, hum_on=None, select=None, aux=False):
        """x (B,T,4)、mask (B,T)（連續一段）、chord (B,T,6)、hum (B,T·K,3) 與 draft (B,T·K) 靠前排放。

        回傳四個聲部的 logits（copy 時旋律是 log p）；select (B,T) bool 時只回傳那些格。
        aux=True 另回傳 {"attn": (B,T,J), "g": (B,T)}（只有 copy 模型有），畫圖用。
        """
        B, T, _ = x.shape
        K, dev = self.hum_k, x.device
        ones = torch.ones(B, dtype=torch.bool, device=dev)
        chord_on = ones if chord_on is None else chord_on
        hum_on = ones if hum_on is None else hum_on

        count = mask.sum(1) * K
        J = int(count.max())
        hum = hum[:, :J]
        cells = torch.arange(J, device=dev)[None] < count[:, None]
        if self.mute_unvoiced:
            hum_on = hum_on & ((hum[..., 1] > 0) & cells).any(1)
        lo = mask.int().argmax(1)
        u = (torch.arange(J, device=dev) + 0.5) / K
        dist2 = None
        if self.time_bias or self.copy is not None:
            t = torch.arange(T, device=dev)[None] - lo[:, None] + 0.5
            dist2 = (t[..., None] - u).float() ** 2 * mask[..., None]           # B 以外的格不加懲罰

        h = sum(e(x[..., k]) for k, e in enumerate(self.embed)) * self.scale + self.pos(T)
        if self.bar_pos is not None:
            h = h + self.bar_pos(torch.arange(T, device=dev) % STEPS_PER_BAR)
        if self.chord.cond != "none":
            h = h + self.chord(chord, mask) * chord_on[:, None, None].to(h.dtype)
        c, valid = self.hum(hum, cells, hum_on, lo[:, None] + u - 0.5)
        h = self.drop(h)
        d_null = F.pad(dist2, (1, 0)) if self.time_bias else None                # ∅ token 的懲罰固定為 0
        for block in self.blocks:
            h = block(h, c, valid, d_null)
        h = self.norm(h)
        info = {}
        pick = (lambda z: z) if select is None else (lambda z: z[select])
        out = [head(pick(h)) for head in self.heads]
        if self.copy is not None:
            if draft is None:
                raise ValueError("copy 模型需要 draft（見 POPloader_v5a3.pack_hum）")
            d = draft[:, :J]
            usable = cells & (d >= 0) & hum_on[:, None]
            logp, A, g = self.copy(h, c[:, 1:], d, usable, dist2, self.heads[MEL](h))
            out[MEL] = pick(logp)
            info = {"attn": A.detach(), "g": g.detach()}
        return (out, info) if aux else out


def ce_loss(logits_sel, target, mask, per_window=False):
    """L_CE（式 12）。per_window=False：所有遮罩格平均（V5A1）；True：先對每個視窗平均，長短遮罩權重相同。
    回傳 (loss, 四個聲部各自的平均)。"""
    tgt = target[mask]
    parts = torch.stack([F.cross_entropy(lg.float(), tgt[:, k], reduction="none")
                         for k, lg in enumerate(logits_sel)], -1)                  # (N, 4)
    if per_window:
        n = mask.sum(1)
        wt = (1.0 / n.clamp(min=1))[:, None].expand_as(mask)[mask] / (n > 0).sum()
        return (parts.sum(-1) * wt).sum(), (parts * wt[:, None]).sum(0).detach()
    return parts.sum(-1).mean(), parts.mean(0).detach()


def load_model(path, device="cpu"):
    """讀 V5A3、V5A2 或 V5A1 的 checkpoint（run 資料夾或 .pt），回傳 (model.eval(), ck)。"""
    path = Path(path)
    path = path / "best.pt" if path.is_dir() else path
    if not path.exists():
        sys.exit(f"找不到 checkpoint：{path}")
    ck = torch.load(path, map_location=device, weights_only=False)
    model = HumChordTransformer(**ck["model_args"]).to(device)
    model.load_state_dict(ck["model"])
    return model.eval(), ck


# ---------------------------------------------------------------- 自我檢查

def _selftest():
    torch.manual_seed(0)
    ok = True

    def check(name, cond):
        nonlocal ok
        ok &= bool(cond)
        print(f"  {'✓' if cond else '✗'} {name}")

    close = lambda a, b, tol=1e-4: all(torch.allclose(p, q, atol=tol) for p, q in zip(a, b))
    B, T, K = 3, 256, 4
    x = torch.stack([torch.randint(0, n, (B, T)) for n in N_OUT], -1)
    mask = torch.zeros(B, T, dtype=torch.bool)
    for i, (a, b) in enumerate([(64, 96), (128, 192), (16, 144)]):
        mask[i, a:b] = True
    xin = torch.where(mask[..., None], torch.tensor(N_OUT), x)
    bars = torch.stack([torch.randint(0, 12, (B, 16)), torch.randint(1, 16, (B, 16)),
                        torch.randint(0, 12, (B, 16)), torch.randint(0, 2, (B, 16))], -1)
    chord = torch.stack([torch.from_numpy(finalize(repeat_bars(c.numpy()))) for c in bars])

    def packed(K):
        hum, draft = torch.zeros(B, T * K, 3), torch.full((B, T * K), -1)
        for i, n in enumerate((mask.sum(1) * K).tolist()):
            v = torch.rand(n) < 0.9
            hum[i, :n] = torch.stack([torch.randn(n) * 3 * v, v.float(), ((torch.rand(n) < 0.3) & v).float()], -1)
            draft[i, :n] = torch.where(v, torch.randint(55, 80, (n,)), -1)
        return hum, draft

    # 開關全關 = V5A1（若本 repo 未包含舊版 v5a1 檔案則略過回歸對照）
    try:
        from models.hum_chord_transformer_v5a1 import HumChordTransformer as V5A1
    except ImportError:
        V5A1 = None
        print("  - 略過 V5A1 回歸對照（未包含舊版 hum_chord_transformer_v5a1.py）")
    if V5A1 is not None:
        cfg = dict(chord="rel", dim=64, layers=2, heads=4, hum_layers=2)
        old, new = V5A1(**cfg).eval(), HumChordTransformer(**cfg).eval()
        for b in old.blocks:
            b.alpha.data.fill_(0.7)
        new.load_state_dict(old.state_dict())
        hum1, _ = packed(1)
        grid = torch.zeros(B, T, 3)
        for i in range(B):
            grid[i, mask[i]] = hum1[i, :int(mask[i].sum())]
        with torch.no_grad():
            check("開關全關時，載入 V5A1 權重後輸出相同", close(old(xin, mask, bars, grid), new(xin, mask, chord, hum1)))

    hum, draft = packed(K)
    cfg = dict(chord="rel", dim=64, layers=2, heads=4, hum_layers=2)
    full = dict(**cfg, hum_k=K, time_bias=True, copy=True, mute_unvoiced=True)
    torch.manual_seed(5)
    m = HumChordTransformer(**full).eval()
    for b in m.blocks:
        b.alpha.data.fill_(0.7)
    try:
        from models.hum_chord_transformer_v5a2 import HumChordTransformer as V5A2
    except ImportError:
        V5A2 = None
        print("  - 略過 V5A2 回歸對照（未包含舊版 hum_chord_transformer_v5a2.py）")
    if V5A2 is not None:
        torch.manual_seed(5)
        old2 = V5A2(**full).eval()
        check("同一個種子，初始權重和 V5A2 相同", all(torch.equal(p, q) for p, q in zip(old2.state_dict().values(), m.state_dict().values())))
        for b in old2.blocks:
            b.alpha.data.fill_(0.7)
        with torch.no_grad():
            u, v = old2(xin, mask, bars, hum, draft), m(xin, mask, chord, hum, draft)
            check(f"每小節和弦：輸出和 V5A2 相同（最大差 {max((p - q).abs().max().item() for p, q in zip(u, v)):.1e}）", close(u, v, 1e-5))

    with torch.no_grad():
        v = m(xin, mask, chord, hum, draft)

        ch2 = chord.clone()
        ch2[0, 72:80, 0] = (ch2[0, 72:80, 0] + 3) % 12              # 遮罩內，只改第 4 小節的後半
        ctx = chord.clone()
        ctx[0, :64, 0] = (ctx[0, :64, 0] + 3) % 12                  # 只改前後文的和弦
        torch.manual_seed(5)
        al = HumChordTransformer(**full, chord_scope="all").eval()
        check("小節內後半換和弦會改變輸出", not close(v, m(xin, mask, ch2, hum, draft)))
        check("scope = mask 不看前後文的和弦；scope = all 會看", close(v, m(xin, mask, ctx, hum, draft))
              and not close(al(xin, mask, chord, hum, draft), al(xin, mask, ctx, hum, draft)))
        torch.manual_seed(5)
        ex = HumChordTransformer(**full, chord_bass=True, chord_onset=True).eval()
        for b in ex.blocks:
            b.alpha.data.fill_(0.7)
        low = chord.clone()
        low[..., BASS_] = (low[..., 0] + 4) % 12
        check("低音、換和弦旗標剛開始時不影響輸出", close(v, ex(xin, mask, low, hum, draft), 1e-5))
        ex.chord.e_bass.data.normal_()
        ref, up = ex(xin, mask, low, hum, draft), low.clone()
        up[..., [0, TONIC, BASS_]] = (up[..., [0, TONIC, BASS_]] + 5) % 12
        check("rel：和弦、調性、低音一起移調時輸出不變；只改低音會變", close(ref, ex(xin, mask, up, hum, draft))
              and not close(ref, ex(xin, mask, chord, hum, draft)))
    ex.train()
    ce_loss(ex(xin, mask, low, hum, draft, select=mask), x, mask)[0].backward()
    check("低音與旗標嵌入有梯度", ex.chord.e_bass.grad.abs().sum() > 0 and ex.chord.e_on.grad.abs().sum() > 0)
    for b in m.blocks:
        b.alpha.data.fill_(0.7)
    with torch.no_grad():
        out, info = m(xin, mask, chord, hum, draft, aux=True)
        check("輸出 shape", all(o.shape == (B, T, n) for o, n in zip(out, N_OUT)))
        check("旋律輸出是 log 機率（總和 1）", torch.allclose(out[MEL].exp().sum(-1), torch.ones(B, T), atol=1e-4))
        check("select 和全部算再取出相同", close([o[mask] for o in out], m(xin, mask, chord, hum, draft, select=mask)))
        solo = m(xin[:1], mask[:1], chord[:1], hum[:1], draft[:1])
        check("批次中其他樣本（不同遮罩長度）不影響結果", close([o[:1] for o in out], solo))
        off = torch.zeros(B, dtype=torch.bool)
        a, ia = m(xin, mask, chord, hum, draft, hum_on=off, aux=True)
        b = m(xin, mask, chord, hum + 1, (draft + 5).clamp(max=127), hum_on=off)
        check("哼唱關閉：g = 1，且哼唱內容不影響輸出", bool((ia["g"] == 1).all()) and close(a, b))
        z = hum.clone()
        z[..., :] = 0
        check("完全無聲 = 哼唱關閉", close(a, m(xin, mask, chord, z, torch.full_like(draft, -1))))

        m.copy.gate.bias.data.fill_(-30.0)
        lp, inf = m(xin, mask, chord, hum, draft, aux=True)
        p = lp[MEL][0, 64, :HOLD].exp()
        used = set(draft[0][draft[0] >= 0].tolist())
        check("g → 0 時，起音只會出現哼唱裡有的音高", p[[v for v in range(128) if v not in used]].sum() < 1e-6)
        on0 = HumChordTransformer.forward(m, xin, mask, chord, hum, draft)[MEL][..., HOLD:]
        m.copy.gate.bias.data.fill_(30.0)
        hi = m(xin, mask, chord, hum, draft)[MEL]
        check("照抄不改變 HOLD／REST 的機率（節奏由模型決定）", torch.allclose(on0, hi[..., HOLD:], atol=1e-4))
        m.copy.gate.bias.data.zero_()

    m.train()
    out = m(xin, mask, chord, hum, draft, select=mask)
    loss, _ = ce_loss(out, x, mask)
    loss.backward()
    check("w、閘門、照抄 attention 都有梯度",
          all(p.grad is not None and p.grad.abs().sum() > 0 for p in
              (m.blocks[0].log_w, m.blocks[0].alpha, m.copy.log_w, m.copy.gate.weight, m.copy.q.weight)))
    check("梯度都是有限值", all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None))
    lw = ce_loss([o.detach() for o in out], x, mask, True)[0]
    ref = torch.stack([ce_loss([o.detach()[(torch.arange(B)[:, None].expand_as(mask)[mask]) == i] for o in out],
                               x[i:i + 1], mask[i:i + 1])[0] for i in range(B)]).mean()
    check("per_window 等於各視窗平均的平均", torch.allclose(lw, ref, atol=1e-4))
    for tag, kw in (("V5A1／F2", {}), ("F3", dict(hum_k=4, time_bias=True)), ("F4", dict(hum_k=4, time_bias=True, copy=True))):
        n = sum(p.numel() for p in HumChordTransformer("rel", hum_layers=2, **kw).parameters())
        print(f"    {tag}：{n / 1e6:.3f}M 參數")
    print("全部通過" if ok else "有項目沒通過")
    return ok


if __name__ == "__main__":
    sys.exit(0 if _selftest() else 1)
