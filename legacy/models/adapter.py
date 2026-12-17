"""v2：凍結底模 Ⓐ ＋ 每層並聯的和弦 cross-attention adapter。

每一層（圖：chord_infilling_arch_v2_layer.png）
    u  = LN₁(h)
    Q  = RoPE(u W_q)              W_q 共用底模、凍結
    K′ = RoPE(c_M W′_k)           W′_k、W′_v 由底模的 W_k、W_v 複製初始化
    V′ = c_M W′_v
    h′ = h + SelfAttn(u) + Z · softmax(QK′ᵀ/√d) V′      Z 初始化為 0 → 一開始完全等於 Ⓐ
    h  = h′ + FFN(LN₂(h′))

c_M 只取遮罩小節的和弦嵌入（每小節廣播 16 格），不同遮罩長度補齊後用 padding mask 擋掉。

cond  Ⓑ abs      φ = (root, quality)
      Ⓒ rel      φ = ((root − tonic) mod 12, quality, mode)
      Ⓓ shuffle  和 Ⓑ 同樣的編碼，但和弦換成批次中另一首歌的（批次只有 1 首時，根音移 6 個半音）
                 和弦分布相同、但和旋律對不上；Ⓑ 贏過 Ⓓ 才代表有用的是和弦內容，而不是多出來的參數

CFG：guidance = λ 時 logits = ℓ_Ⓐ + λ (ℓ_cond − ℓ_Ⓐ)；λ = 1 就是條件模型本身。

    python Models/adapter.py      # 自我檢查：Z=0 時等於底模、只有 adapter 會更新、RoPE、參數量
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataloader.POPloader import NO_ROOT, STEPS_PER_BAR
from Models.simple_transformer import ChordEncoder, SimpleTransformer

ADAPTER_CONDS = ("abs", "rel", "shuffle")


def rope(x, pos, base=10000.0):
    """x (B, H, L, d)、pos (L,) 或 (B, L) 的整數格位置 -> 旋轉後的 x。內積只和位置差有關。"""
    d = x.size(-1)
    freq = base ** (-torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d)
    ang = pos.float().unsqueeze(-1) * freq                     # (..., L, d/2)
    if ang.dim() == 3:
        ang = ang.unsqueeze(1)                                  # (B, 1, L, d/2)
    cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
    x1, x2 = x[..., : d // 2], x[..., d // 2:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1)


class ChordCrossAttention(nn.Module):
    """一層的 adapter：W′_k、W′_v、Z 可訓練，W_q 借用底模（不複製、不更新）。"""

    def __init__(self, self_attn, dropout):
        super().__init__()
        dim = self_attn.out.in_features
        self.heads, self.dropout = self_attn.heads, dropout
        self.self_attn = [self_attn]          # 用 list 包住：不註冊成子模組，參數不重複存
        w, b = self_attn.qkv.weight.detach(), self_attn.qkv.bias.detach()
        self.k, self.v = nn.Linear(dim, dim), nn.Linear(dim, dim)
        with torch.no_grad():
            self.k.weight.copy_(w[dim:2 * dim]); self.k.bias.copy_(b[dim:2 * dim])
            self.v.weight.copy_(w[2 * dim:]);    self.v.bias.copy_(b[2 * dim:])
        self.z = nn.Linear(dim, dim)
        nn.init.zeros_(self.z.weight)
        nn.init.zeros_(self.z.bias)

    def forward(self, u, c, c_pos, c_valid):
        """u (B, T, D) 是 LN₁ 的輸出；c (B, L, D)、c_pos (B, L)、c_valid (B, L) bool。"""
        B, T, D = u.shape
        L, H = c.size(1), self.heads
        qkv = self.self_attn[0].qkv
        q = F.linear(u, qkv.weight[:D], qkv.bias[:D]).view(B, T, H, -1).transpose(1, 2)
        k = self.k(c).view(B, L, H, -1).transpose(1, 2)
        v = self.v(c).view(B, L, H, -1).transpose(1, 2)
        q = rope(q, torch.arange(T, device=u.device))
        k = rope(k, c_pos)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=c_valid[:, None, None, :],
                                             dropout_p=self.dropout if self.training else 0.0)
        return self.z(out.transpose(1, 2).reshape(B, T, D))


class ChordAdapterModel(nn.Module):
    def __init__(self, base, cond, dropout=0.1, chord_dim=64):
        super().__init__()
        assert cond in ADAPTER_CONDS, cond
        assert base.chord.cond == "none", "底模必須是 Ⓐ（不看和弦）"
        self.cond = cond
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        dim = base.head.in_features
        self.chord = ChordEncoder("rel" if cond == "rel" else "abs", dim, chord_dim)
        self.cross = nn.ModuleList(ChordCrossAttention(b.attn, dropout) for b in base.blocks)
        self.base.eval()

    def train(self, mode=True):
        super().train(mode)
        self.base.eval()                      # 底模凍結：不開 dropout
        return self

    def adapter_state_dict(self):
        return {k: v for k, v in self.state_dict().items() if not k.startswith("base.")}

    # ------------------------------------------------------------ 和弦 token

    def chord_tokens(self, chord, mask):
        """只取遮罩區的和弦嵌入，回傳 c (B, L, D)、格位置 (B, L)、有效 (B, L)，L = 批次內最長的遮罩。"""
        if self.cond == "shuffle":
            if chord.size(0) > 1:
                chord = chord.roll(1, dims=0)
            else:
                chord = chord.clone()
                has = chord[..., 0] != NO_ROOT
                chord[..., 0] = torch.where(has, (chord[..., 0] + 6) % 12, chord[..., 0])
        per_bar = self.chord.W_c(self.chord.e(self.chord.phi(chord)))         # (B, bars, D)
        per_step = per_bar.repeat_interleave(STEPS_PER_BAR, dim=1)            # (B, T, D)
        count = mask.sum(1)
        L = int(count.max())
        order = torch.sort((~mask).to(torch.int8), dim=1, stable=True).indices[:, :L]  # 遮罩格依時間排前面
        c = per_step.gather(1, order.unsqueeze(-1).expand(-1, -1, per_step.size(-1)))
        valid = torch.arange(L, device=mask.device)[None] < count[:, None]
        return c, order, valid

    # ------------------------------------------------------------ forward

    def conditional(self, x, mask, chord):
        base = self.base
        c, c_pos, c_valid = self.chord_tokens(chord, mask)
        h = base.token(x) * base.scale + base.pos(x.size(1))
        h = base.drop(h)
        for block, cross in zip(base.blocks, self.cross):
            u = block.norm1(h)
            h = h + block.drop(block.attn(u)) + cross(u, c, c_pos, c_valid)
            h = h + block.drop(block.ffn(block.norm2(h)))
        return base.head(base.norm(h))

    def forward(self, x, mask, chord, guidance=1.0):
        logits = self.conditional(x, mask, chord)
        if guidance == 1.0:
            return logits
        with torch.no_grad():
            uncond = self.base(x, mask)
        return uncond + guidance * (logits - uncond)


ROOT = Path(__file__).resolve().parents[1]


def ckpt_path(path):
    path = Path(path)
    return path / "best.pt" if path.is_dir() else path


def load_base(path, device="cpu"):
    """讀 Ⓐ 的 checkpoint，回傳 (model, ck)。"""
    path = ckpt_path(path)
    ck = torch.load(path, map_location=device, weights_only=True)
    if ck["model_args"]["cond"] != "none" or ck["model_args"].get("adapter"):
        raise ValueError(f"{path} 不是 Ⓐ（cond={ck['model_args']['cond']}）")
    model = SimpleTransformer(**ck["model_args"]).to(device)
    model.load_state_dict(ck["model"])
    return model, ck


def base_ref(path):
    """存進 checkpoint 的底模路徑：在專案內就存相對路徑，搬動專案也找得到。"""
    path = ckpt_path(path).resolve()
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def load_adapter_state(model, state):
    """只載入 adapter 的參數，並確認沒有漏掉或多出來的 key。"""
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [k for k in missing if not k.startswith("base.")]
    if missing or unexpected:
        raise RuntimeError(f"adapter checkpoint 不相符：缺 {missing[:5]}，多 {unexpected[:5]}")


def load_model(path, device="cpu"):
    """讀 v1（SimpleTransformer）或 v2（ChordAdapterModel）的 checkpoint，回傳 (model, ck)。"""
    path = ckpt_path(path)
    ck = torch.load(path, map_location=device, weights_only=True)
    args = ck["model_args"]
    if not args.get("adapter"):
        model = SimpleTransformer(**args).to(device)
        model.load_state_dict(ck["model"])
        return model.eval(), ck
    ref = Path(args["base"])
    base, base_ck = load_base(ref if ref.is_absolute() else ROOT / ref, device)
    if base_ck.get("epoch") != args.get("base_epoch"):
        print(f"⚠️ {path}：底模 {ref} 的 epoch 和訓練 adapter 時不同"
              f"（{base_ck.get('epoch')} vs {args.get('base_epoch')}），結果可能不對")
    model = ChordAdapterModel(base, args["cond"], args["dropout"]).to(device)
    load_adapter_state(model, ck["model"])
    return model.eval(), ck


# ---------------------------------------------------------------- 自我檢查

def _selftest():
    torch.manual_seed(0)
    T, B = 256, 3
    base = SimpleTransformer("none", dim=64, layers=2, heads=4, dropout=0.1)
    x = torch.randint(0, 130, (B, T))
    mask = torch.zeros(B, T, dtype=torch.bool)
    mask[0, 64:96] = True          # 2 小節
    mask[1, 128:192] = True        # 4 小節
    mask[2, 32:96] = True
    chord = torch.stack([torch.randint(0, 12, (B, 16)), torch.randint(1, 16, (B, 16)),
                         torch.randint(0, 12, (B, 16)), torch.randint(0, 2, (B, 16))], -1)
    ok = True

    def check(name, cond):
        nonlocal ok
        ok &= bool(cond)
        print(f"  {'✓' if cond else '✗'} {name}")

    base.eval()
    for cond in ADAPTER_CONDS:
        print(f"[{cond}]")
        m = ChordAdapterModel(base, cond).eval()
        with torch.no_grad():
            same = (m(x, mask, chord) - base(x, mask)).abs().max().item()
        check(f"Z = 0 時輸出等於底模（最大差 {same:.1e}）", same < 1e-5)

        # 訓練一步：只有 adapter 會變
        m.train()
        before = {k: v.clone() for k, v in base.state_dict().items()}
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-2)
        for _ in range(3):
            loss = F.cross_entropy(m(x, mask, chord)[mask], x[mask])
            opt.zero_grad(); loss.backward(); opt.step()
        check("底模參數完全沒變", all(torch.equal(before[k], v) for k, v in base.state_dict().items()))
        check("Z 已離開 0", m.cross[0].z.weight.abs().sum().item() > 0)
        check("底模仍在 eval 模式（不開 dropout）", not base.training)
        m.eval()

        with torch.no_grad():
            ref = m(x, mask, chord)
            if cond != "shuffle":
                other = chord.clone(); other[~mask.view(B, 16, 16).any(-1)] = 0
                diff_out = (m(x, mask, other) - ref).abs().max().item()
                check(f"遮罩外的和弦不影響輸出（最大差 {diff_out:.1e}）", diff_out < 1e-5)
                inside = chord.clone(); inside[0, 4, 0] = (inside[0, 4, 0] + 5) % 12
                check("遮罩內的和弦會影響輸出", (m(x, mask, inside) - ref).abs().max().item() > 1e-4)
                solo = m(x[1:2], mask[1:2], chord[1:2])
                check(f"批次中其他樣本不影響結果（最大差 {(solo - ref[1:2]).abs().max().item():.1e}）",
                      (solo - ref[1:2]).abs().max().item() < 1e-4)
            g0 = m(x, mask, chord, guidance=0.0)
            check("guidance = 0 等於底模", (g0 - base(x, mask)).abs().max().item() < 1e-5)

    print("[RoPE]")
    q, k = torch.randn(1, 1, 1, 64), torch.randn(1, 1, 1, 64)
    dots = [(rope(q, torch.tensor([t])) * rope(k, torch.tensor([t - 7]))).sum().item() for t in (7, 50, 200)]
    check(f"內積只看位置差（{', '.join(f'{d:.4f}' for d in dots)}）", max(dots) - min(dots) < 1e-4)

    print("[參數量，正式設定 dim 384 × 8 層]")
    big = ChordAdapterModel(SimpleTransformer("none"), "rel")
    n_train = sum(p.numel() for p in big.parameters() if p.requires_grad)
    n_base = sum(p.numel() for p in big.base.parameters())
    check(f"adapter {n_train / 1e6:.2f}M（設計估計約 3.6M）、底模 {n_base / 1e6:.2f}M", 3.4e6 < n_train < 3.8e6)
    print("\n全部通過" if ok else "\n有項目沒通過")
    return ok


if __name__ == "__main__":
    sys.exit(0 if _selftest() else 1)
