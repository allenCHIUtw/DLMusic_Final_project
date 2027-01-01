"""PR #1 expected Gram + log expected onset spectrum, with masked context.

PR moments and fourth-order expansion are ported from fixed reference commit
20cac7311fbb3d6362c22ff82b494245bc86b71c. Roll features are an explicit extension;
see docs/style_loss.md for assumptions, audit results, and differences.
"""
import math

import torch
from torch.nn import functional as F

from hum2edit.domain import PipelineError
from .tokenizer import PR_SPEC, ROLL_SPEC

STYLE_VERSION = 'expected-gram-log-expected-spectrum-v1'


class StyleFeatures(torch.nn.Module):
    """存放查表（token -> 音級、起音），並計算各格的動差。"""

    def __init__(self):
        super().__init__()
        pc = torch.zeros(130, 12)
        pc[torch.arange(128), torch.arange(128) % 12] = 1
        bits = ((torch.arange(4096)[:, None] >> torch.arange(12)) & 1).float()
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
        tm, tb, th = target[..., 0], target[..., 1], target[..., 2]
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


def _roll_terms(target, mask, logits):
    """Independent state cells; per-role pitch-class presence counts at ONSET.

    Octave duplicates collapse within each role. Different pitch classes use
    disjoint independent cells, so their aggregate counts are independent.
    """
    q = (target[..., 0] == 1).float()
    q = q.masked_scatter(mask[..., None, None], logits.float().softmax(-1)[..., 1])
    pc = torch.stack([1 - (1 - q[..., c::12]).prod(-1) for c in range(12)], -1)
    # Sum three independent role Bernoullis for each pitch class. Cumulants
    # yield raw moments E[c^2] and E[c^4], including uncertainty exactly.
    mu = pc.sum(-2)
    k2 = (pc * (1 - pc)).sum(-2)
    k3 = (pc * (1 - pc) * (1 - 2 * pc)).sum(-2)
    k4 = (pc * (1 - pc) * (1 - 6 * pc * (1 - pc))).sum(-2)
    e2 = mu.square() + k2
    e4 = mu.pow(4) + 6 * mu.square() * k2 + 3 * k2.square() + 4 * mu * k3 + k4
    ea = mu[..., :, None] * mu[..., None, :] + torch.diag_embed(k2)
    es2 = e2.sum(-1).square() + (e4 - e2.square()).sum(-1)
    on = 1 - (1 - q).prod(-1)
    return ea, es2, on


def analysis_window(mask, valid, w):
    """Contiguous gap ± w, clipped to real context; PAD has no duration."""
    if type(w) is not int or w < 0:
        raise PipelineError('style_window must be a nonnegative integer')
    if mask.shape != valid.shape or not mask.any(1).all() or (mask & ~valid).any():
        raise PipelineError('Style loss requires a nonempty valid gap')
    t = torch.arange(mask.shape[1], device=mask.device)
    for name, rows in (('gap', mask), ('valid context', valid)):
        first = torch.where(rows, t, mask.shape[1]).min(1).values
        last = torch.where(rows, t, -1).max(1).values
        if not torch.equal(last - first + 1, rows.sum(1)):
            raise PipelineError(f'Style loss requires contiguous {name}')
    first = torch.where(mask, t, mask.shape[1]).min(1).values
    last = torch.where(mask, t, -1).max(1).values
    wt = valid & (t >= (first-w)[:, None]) & (t <= (last+w)[:, None])
    lo = torch.where(wt, t, mask.shape[1]).min(1).values
    return wt, lo, wt.sum(1)


def _spectrum(on, wt, lo, length):
    """Same DFT frequencies as PR, using grouped exact-length real FFTs.

    Zero-padding to a common FFT length would change the frequency grid.
    Group by actual length and pad only the OUTPUT spectra for batching.
    """
    kmax = int(length.max()) // 2 + 1
    power = on.new_zeros((len(on), 3, kmax))
    for n in torch.unique(length).tolist():
        ids = (length == n).nonzero().flatten()
        positions = lo[ids, None] + torch.arange(n, device=on.device)
        x = on[ids].gather(1, positions[..., None].expand(-1, -1, 3)).transpose(1, 2)
        fft = torch.fft.rfft(x, n=n)
        values = fft.real.square() + fft.imag.square()
        power = power.index_copy(0, ids, F.pad(values, (0, kmax-values.shape[-1])))
    var = (on * (1-on) * wt[..., None]).sum(1)
    kvalid = torch.arange(kmax, device=on.device)[None] <= length[:, None] // 2
    return power, var, kvalid


class StyleLoss(torch.nn.Module):
    """No learned parameters; float32 even inside mixed-precision training."""

    def __init__(self):
        super().__init__()
        self.features = StyleFeatures()

    def forward(self, predictions, data, *, w=16, beta=1.0, eps=1.0):
        condition = data.condition
        mask, valid = condition.target_mask, condition.valid_mask
        if not torch.equal(data.select, mask):
            raise PipelineError('Style loss requires predictions for the complete gap')
        if (isinstance(beta, bool) or not isinstance(beta, (int, float)) or not math.isfinite(beta) or beta < 0
                or isinstance(eps, bool) or not isinstance(eps, (int, float)) or not math.isfinite(eps) or eps <= 0):
            raise PipelineError('style_beta must be nonnegative and style_eps positive')
        wt, lo, length = analysis_window(mask, valid, w)
        # Labels contain PAD outside B. Use visible A/C, labels ONLY inside B,
        # and replace invalid slots before any feature-table indexing.
        expand = (None,) * (data.labels.ndim - 2)
        target = torch.where(mask[(...,) + expand], data.labels, condition.music)
        target = torch.where(valid[(...,) + expand], target, torch.zeros_like(target))
        with torch.autocast(device_type=target.device.type, enabled=False):
            if condition.spec == PR_SPEC:
                if ((target[..., :2] < 0) | (target[..., :2] >= 130)).any() or ((target[..., 2] < 0) | (target[..., 2] >= 4096)).any():
                    raise PipelineError('Style features cannot index MASK/PAD tokens')
                self.features.to(target.device)
                probs = [predictions[key].float().softmax(-1) for key in ('melody', 'bass', 'harmony')]
                pred = self.features.moments(target, mask, probs)
                true = self.features.moments(target)
                ea, es2 = _gram_terms(pred)
                a_true, _ = _gram_terms(true)
                on, on_true = pred['on'], true['on']
            elif condition.spec == ROLL_SPEC:
                if ((target[..., 0] < 0) | (target[..., 0] >= 3)).any():
                    raise PipelineError('Style features cannot index MASK/PAD states')
                ea, es2, on = _roll_terms(target, mask, predictions['state'])
                a_true, _, on_true = _roll_terms(target, torch.zeros_like(mask), predictions['state'][:0])
            else:
                raise PipelineError('Unsupported style representation')
            n = length.float()
            delta = ((ea-a_true) * wt[..., None, None]).sum(1) / n[:, None, None]
            variance = (es2 - ea.square().sum((-1, -2))).clamp_min(0)
            gram = delta.square().sum((-1, -2)) + (variance * wt).sum(1) / n.square()
            power, var, kvalid = _spectrum(on, wt, lo, length)
            power_true, _, _ = _spectrum(on_true, wt, lo, length)
            error = ((eps+power+var[..., None]).log() - (eps+power_true).log()).square()
            spec = (error*kvalid[:, None]).sum((1, 2)) / (3*kvalid.sum(1))
            return gram + beta*spec, gram, spec

