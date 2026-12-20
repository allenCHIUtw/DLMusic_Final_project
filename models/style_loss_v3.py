"""v3 可微的時頻風格 loss ψ（圖 hum_chord_infilling_v3.png (A) 紅色區、(C)）。

對輸出分布 p_θ 取期望的閉式特徵，不需要取樣，所以對 θ 可微（(E)③）。

分析窗  W = M ∪ 前後各 w 格（含接縫）；W 中不屬於 M 的格是已知前後文，p_t = δ(x_t)。
音級    c_t = m_t + b_t + h_t ∈ R^12：旋律、低音起音的音級 one-hot，加上和聲的音級集合 multi-hot。
        r(v) 只計起音（HOLD 不算新的啟動），所以 c_t 只由該格 token 決定，F r(v) 就是 c(v)。
和聲 Gram    G = (1/|W|) Σ_{t∈W} c_t c_tᵀ ∈ R^{12×12}
             E_p‖G − G*‖²_F = ‖E_p[G] − G*‖²_F + tr Cov(G)
             各格獨立、格內各 stream 也獨立（因式分解的輸出），所以 Cov(G) 是逐格變異相加，
             每格的 E‖c cᵀ‖² 由各 stream 的一到四階動差組合而成，見 _gram_terms。
節奏調變譜   S_b(ω_k) = |Σ_{t∈W} o_{t,b} e^{−iω_k t}|²，b ∈ {mel, bass, harm}（三個聲部即三個音域），
             ω_k = 2πk/|W|，k = 0..⌊|W|/2⌋；μ_{t,b} = Σ_v p_t(v) o_b(v)
             E_p[S_b(ω)] = |Σ_t μ_{t,b} e^{−iωt}|² + Σ_t μ_{t,b}(1 − μ_{t,b})
L_style = E_p‖G − G*‖² + β · mean_{b,k} (log(ε + E_p[S_b(ω_k)]) − log(ε + S_b(ω_k; x)))²
（圖上寫 Σ_{b,k}；這裡取平均，讓 2 小節和 4 小節的遮罩權重相同，常數倍數由 β 吸收。）

style_distance() 是同一組特徵在「取樣結果」上的版本（one-hot，沒有變異項），只當評估指標。

    python models/style_loss_v3.py      # 用 Monte Carlo 驗證閉式期望值
"""
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataloader.POPloader_v3 import BASS, HARM, MEL, N_OUT  # noqa: E402

BANDS = ("mel", "bass", "harm")


class StyleFeatures(torch.nn.Module):
    """存放查表（token -> 音級、起音），並計算各格的動差。"""

    def __init__(self):
        super().__init__()
        pc = torch.zeros(N_OUT[MEL], 12)
        pc[torch.arange(128), torch.arange(128) % 12] = 1
        bits = ((torch.arange(N_OUT[HARM])[:, None] >> torch.arange(12)) & 1).float()
        n = bits.sum(1)
        self.register_buffer("pc", pc, persistent=False)                   # (130, 12)
        self.register_buffer("bits", bits, persistent=False)               # (4096, 12)
        self.register_buffer("outer", (bits[:, :, None] * bits[:, None, :]).view(-1, 144), persistent=False)
        self.register_buffer("n1", n, persistent=False)
        self.register_buffer("n2", n ** 2, persistent=False)
        self.register_buffer("nb", n[:, None] * bits, persistent=False)

    def moments(self, target, mask=None, probs=None):
        """每格每個 stream 的動差，dict of (B, T, ...)。

        mu (B,T,3,12) = E[c^k]；M_h (B,T,12,12) = E[h hᵀ]（旋律、低音的 E[c cᵀ] = diag(mu)）；
        a1 (B,T,3) = E‖c^k‖²；a2 (B,T,3) = E‖c^k‖⁴；v (B,T,3,12) = E[‖c^k‖² c^k]；on (B,T,3) = P(起音)。
        給了 probs（遮罩格的 [p_mel, p_bass, p_harm]，各 (N, n_k)）時，遮罩格換成期望值。
        """
        tm, tb, th = target[..., MEL], target[..., BASS], target[..., HARM]
        mu_m, mu_b, mu_h = self.pc[tm], self.pc[tb], self.bits[th]
        M_h = self.outer[th].unflatten(-1, (12, 12))
        on_m, on_b = mu_m.sum(-1), mu_b.sum(-1)
        a1_h, a2_h, v_h = self.n1[th], self.n2[th], self.nb[th]
        on_h = (th != 0).to(self.bits.dtype)
        if probs is not None:
            pm, pb, ph = probs
            sel = mask[..., None]
            mu_m = mu_m.masked_scatter(sel, pm @ self.pc)
            mu_b = mu_b.masked_scatter(sel, pb @ self.pc)
            mu_h = mu_h.masked_scatter(sel, ph @ self.bits)
            M_h = M_h.masked_scatter(mask[..., None, None], (ph @ self.outer).unflatten(-1, (12, 12)))
            on_m = on_m.masked_scatter(mask, pm[:, :128].sum(-1))
            on_b = on_b.masked_scatter(mask, pb[:, :128].sum(-1))
            a1_h = a1_h.masked_scatter(mask, ph @ self.n1)
            a2_h = a2_h.masked_scatter(mask, ph @ self.n2)
            v_h = v_h.masked_scatter(sel, ph @ self.nb)
            on_h = on_h.masked_scatter(mask, 1 - ph[:, 0])
        return {"mu": torch.stack([mu_m, mu_b, mu_h], 2), "M_h": M_h,
                "a1": torch.stack([on_m, on_b, a1_h], -1),      # one-hot：‖c‖² = ‖c‖⁴ = 起音
                "a2": torch.stack([on_m, on_b, a2_h], -1),
                "v": torch.stack([mu_m, mu_b, v_h], 2),
                "on": torch.stack([on_m, on_b, on_h], -1)}


def window(mask, w):
    """W = M 前後各延伸 w 格：回傳 (B, T) float 權重、起點 (B,)、長度 (B,)。"""
    B, T = mask.shape
    t = torch.arange(T, device=mask.device)
    first = torch.where(mask, t, T).min(1).values
    last = torch.where(mask, t, -1).max(1).values
    lo, hi = (first - w).clamp(min=0), (last + w).clamp(max=T - 1)
    wt = ((t >= lo[:, None]) & (t <= hi[:, None])).float()
    return wt, lo, hi - lo + 1


def _gram_terms(mo):
    """回傳 E[A_t] (B,T,12,12) 與 E‖A_t‖²_F (B,T)，A_t = c_t c_tᵀ。"""
    mu, a1, a2, v = mo["mu"], mo["a1"], mo["a2"], mo["v"]
    M = [torch.diag_embed(mu[:, :, 0]), torch.diag_embed(mu[:, :, 1]), mo["M_h"]]
    outer = lambda a, b: a[..., :, None] * b[..., None, :]
    dot = lambda a, b: (a * b).sum(-1)
    quad = lambda a, Q, b: (a[..., :, None] * Q * b[..., None, :]).sum((-1, -2))
    m = [mu[:, :, k] for k in range(3)]
    EA = M[0] + M[1] + M[2]
    pairs = [(0, 1), (0, 2), (1, 2)]
    for i, j in pairs:
        EA = EA + outer(m[i], m[j]) + outer(m[j], m[i])

    # s = ‖c‖² = Σ_k a_k + 2 Σ_{i<j} b_ij，a_k = ‖c^k‖²，b_ij = c^i·c^j；E‖A‖² = E[s²]
    A1 = [a1[..., k] for k in range(3)]
    A2 = [a2[..., k] for k in range(3)]
    V = [v[:, :, k] for k in range(3)]
    e_aa = sum(A2) + sum(A1[i] * A1[j] for i in range(3) for j in range(3) if i != j)
    e_ab = 0
    for i, j in pairs:
        for k in range(3):
            if k == i:
                e_ab = e_ab + dot(V[i], m[j])
            elif k == j:
                e_ab = e_ab + dot(m[i], V[j])
            else:
                e_ab = e_ab + A1[k] * dot(m[i], m[j])
    e_bb = sum((M[i] * M[j]).sum((-1, -2)) for i, j in pairs)
    e_bb = e_bb + 2 * (quad(m[1], M[0], m[2]) + quad(m[0], M[1], m[2]) + quad(m[0], M[2], m[1]))
    E_s2 = e_aa + 4 * e_ab + 4 * e_bb
    return EA, E_s2


def _spectrum(on, wt, lo, length):
    """E[S_b(ω_k)] 的兩項：|Σ μ e^{−iωt}|² 與 Σ μ(1−μ)；回傳 (B,3,K)、(B,3)、有效 k (B,K)。"""
    B, T, _ = on.shape
    K = int(length.max()) // 2 + 1
    t = torch.arange(T, device=on.device)
    tau = (t[None] - lo[:, None]).clamp(min=0).to(on.dtype)                 # (B, T)
    k = torch.arange(K, device=on.device).to(on.dtype)
    ang = 2 * math.pi * k[None, :, None] * tau[:, None, :] / length[:, None, None].to(on.dtype)   # (B, K, T)
    x = (on * wt[..., None]).transpose(1, 2)                                 # (B, 3, T)
    re = torch.einsum("bst,bkt->bsk", x, torch.cos(ang))
    im = torch.einsum("bst,bkt->bsk", x, torch.sin(ang))
    var = (on * (1 - on) * wt[..., None]).sum(1)                             # (B, 3)
    kvalid = k[None] <= (length[:, None] // 2).float()
    return re ** 2 + im ** 2, var, kvalid


def style_loss(feat, logits_sel, target, mask, w=16, beta=1.0, eps=1.0):
    """計算閉式可微時頻風格損失 L_style（對應圖二 式 (12)）。

    將前三個 stream（mel, bass, harm）的 softmax 機率分布代入閉式動差，
    在分析窗 `W = M ± w`（預設 w=16，前後各延伸 1 小節）上比較：
      1. 和聲 Gram 矩陣期望平方誤差：`E_p||G - G*||_F^2 = ||E[G] - G*||_F^2 + tr Cov(G)`
      2. 節奏調變譜（三個聲部的起音 DFT 能量）log 均方誤差

    Args:
        feat: `StyleFeatures` 查表緩衝模組。
        logits_sel: `model(..., select=mask)` 回傳的 logits list。
        target: `(B, T, 4)` 目標標準答案 token。
        mask: `(B, T)` bool，遮罩區 M。
        w: 分析窗向遮罩前後延伸的格數（預設 16 格 = 1 小節）。
        beta: 節奏調變譜項相對於 Gram 項的權重。
        eps: log 平滑常數（避免 log(0)）。

    Returns:
        `(total_style_loss, gram_loss_detached, spec_loss_detached)`，每筆樣本各一個純量 `(B,)`。
    """
    probs = [lg.to(torch.promote_types(lg.dtype, torch.float32)).softmax(-1) for lg in logits_sel[:3]]
    wt, lo, length = window(mask, w)
    pred = feat.moments(target, mask, probs)
    true = feat.moments(target)
    n = length.float()

    # 1. 和聲 Gram 期望平方距離（含均值誤差與變異數項）
    EA, E_s2 = _gram_terms(pred)
    A_true, _ = _gram_terms(true)
    EG = (EA * wt[..., None, None]).sum(1) / n[:, None, None]
    G_true = (A_true * wt[..., None, None]).sum(1) / n[:, None, None]
    var_t = (E_s2 - EA.pow(2).sum((-1, -2))).clamp(min=0)
    gram = (EG - G_true).pow(2).sum((-1, -2)) + (var_t * wt).sum(1) / n ** 2

    # 2. 節奏調變譜 log 均方誤差（式 (12)）
    pow_pred, var, kvalid = _spectrum(pred["on"], wt, lo, length)
    pow_true, _, _ = _spectrum(true["on"], wt, lo, length)
    ES = pow_pred + var[..., None]
    d = (torch.log(eps + ES) - torch.log(eps + pow_true)) ** 2
    spec = (d * kvalid[:, None]).sum((1, 2)) / (3 * kvalid.sum(1))
    return gram + beta * spec, gram.detach(), spec.detach()


@torch.no_grad()
def style_distance(feat, tokens, target, mask, w=16, eps=1.0):
    """取樣結果的風格距離：‖G(x̂) − G(x)‖² 與 log 調變譜的均方差（每筆一個值）。"""
    wt, lo, length = window(mask, w)
    n = length.float()
    A_hat, _ = _gram_terms(feat.moments(tokens))
    A_true, _ = _gram_terms(feat.moments(target))
    gram = (((A_hat - A_true) * wt[..., None, None]).sum(1) / n[:, None, None]).pow(2).sum((-1, -2))
    p_hat, _, kvalid = _spectrum(feat.moments(tokens)["on"], wt, lo, length)
    p_true, _, _ = _spectrum(feat.moments(target)["on"], wt, lo, length)
    d = (torch.log(eps + p_hat) - torch.log(eps + p_true)) ** 2
    spec = (d * kvalid[:, None]).sum((1, 2)) / (3 * kvalid.sum(1))
    return gram, spec


# ---------------------------------------------------------------- 自我檢查

def _selftest(n_mc=20000):
    torch.manual_seed(0)
    feat = StyleFeatures().double()
    ok = True

    def check(name, a, b, tol):
        nonlocal ok
        good = abs(a - b) <= tol * max(1.0, abs(b))
        ok &= good
        print(f"  {'✓' if good else '✗'} {name}: 閉式 {a:.5f}，Monte Carlo {b:.5f}")

    B, T = 2, 48
    mask = torch.zeros(B, T, dtype=torch.bool)
    mask[0, 16:32] = True
    mask[1, 8:40] = True
    target = torch.stack([torch.randint(0, 130, (B, T)), torch.randint(0, 130, (B, T)),
                          torch.randint(0, 4096, (B, T)) * (torch.rand(B, T) < 0.5), torch.randint(0, 9, (B, T))], -1)
    N = int(mask.sum())
    # 集中在少數類別的分布，變異才明顯
    logits = []
    for n_cls in (130, 130, 4096):
        lg = torch.full((N, n_cls), -9.0, dtype=torch.float64)
        for r in range(N):
            idx = torch.randint(0, n_cls, (4,))
            lg[r, idx] = torch.randn(4, dtype=torch.float64)
        if n_cls == 130:
            lg[:, 128:] = torch.randn(N, 2, dtype=torch.float64)
        logits.append(lg)
    logits.append(torch.zeros(N, 9, dtype=torch.float64))

    for w in (0, 6):
        loss, gram, spec = style_loss(feat, logits, target, mask, w=w, beta=1.0)
        # Monte Carlo：依 p 取樣整個遮罩區，計算樣本特徵
        gs, ss = [], []
        probs = [lg.softmax(-1) for lg in logits[:3]]
        wt, lo, length = window(mask, w)
        true = feat.moments(target)
        A_true, _ = _gram_terms(true)
        G_true = (A_true * wt[..., None, None]).sum(1) / length[:, None, None]
        draws = [torch.multinomial(p, n_mc, replacement=True).T for p in probs]   # (n_mc, N)
        S_sum = 0
        for i in range(0, n_mc, 500):
            nb = min(500, n_mc - i)
            tok = target[None].repeat(nb, 1, 1, 1)
            for k in range(3):
                col = tok[..., k]
                col[:, mask] = draws[k][i:i + nb]
            tok = tok.view(nb * B, T, 4)
            mo = feat.moments(tok)
            A, _ = _gram_terms(mo)
            wt_r, lo_r, len_r = wt.repeat(nb, 1), lo.repeat(nb), length.repeat(nb)
            G = (A * wt_r[..., None, None]).sum(1) / len_r[:, None, None]
            gs.append((G - G_true.repeat(nb, 1, 1)).pow(2).sum((-1, -2)).view(nb, B))
            pw, _, _ = _spectrum(mo["on"], wt_r, lo_r, len_r)
            S_sum = S_sum + pw.view(nb, B, 3, -1).sum(0)
        mc_gram = torch.cat(gs).mean(0)
        ES_mc = S_sum / n_mc
        pred = feat.moments(target, mask, probs)
        pp, var, kvalid = _spectrum(pred["on"], wt, lo, length)
        ES = pp + var[..., None]
        for b in range(B):
            check(f"w={w} 第 {b} 筆 E‖G−G*‖²", gram[b].item(), mc_gram[b].item(), 0.03)
            sel = kvalid[b]
            rel = ((ES[b][:, sel] - ES_mc[b][:, sel]).abs() / (ES_mc[b][:, sel] + 1)).max().item()
            check(f"w={w} 第 {b} 筆 E[S_b(ω)] 最大相對差", rel, 0.0, 0.03)

    # 可微、而且 p = 真值 one-hot 時兩項都是 0
    lg = [l.clone().requires_grad_(True) for l in logits]
    loss, _, _ = style_loss(feat, lg, target, mask, w=4)
    loss.sum().backward()
    good = all(l.grad is not None and l.grad.abs().sum() > 0 for l in lg[:3])
    ok &= good
    print(f"  {'✓' if good else '✗'} 對 mel、bass、harm 的 logits 都有梯度")
    sharp = [torch.full((N, n), -50.0, dtype=torch.float64).scatter(1, target[mask][:, k:k + 1], 50.0)
             for k, n in enumerate((130, 130, 4096, 9))]
    loss0, g0, s0 = style_loss(feat, sharp, target, mask, w=4)
    good = loss0.abs().max().item() < 1e-6
    ok &= good
    print(f"  {'✓' if good else '✗'} p = 真值時 L_style = 0（{loss0.abs().max().item():.1e}）")
    print("全部通過" if ok else "有項目沒通過")
    return ok


if __name__ == "__main__":
    sys.exit(0 if _selftest() else 1)
