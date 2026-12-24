"""【V5A3】自動對調：規則選出整段移調 k*，得到照抄用的絕對音高 d_j（文件式 29；圖式 26）。

和 eval_autotranspose_v5a1.py 同樣的四個特徵，改成向量化，並支援每格 K 小段：
    pc     移 k 後的音級，在前後文旋律音級分佈下的平均 log 機率
    reg    −((哼唱平均音高 + k − 前後文平均音高) / 12)²
    seam   −(接縫兩側音程絕對值平均) / 12
    chord  落在和弦內音的比例（依大概位置 u_j 查和弦；沒對齊時較不準）
只讀前後文，不讀遮罩區的答案。

    python dataloader/hum_draft_v5a3.py      # 自我檢查
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataloader.hum_degrade_v5a3 import hum_front  # noqa: E402
from dataloader.pop_common import HOLD, QUALITIES, REST, STEPS_PER_BAR  # noqa: E402

KS = np.arange(-36, 37)
BASE = 60
FEATS = ("pc", "reg", "seam", "chord")
# V5A1 在 POP909 val（逐格對齊的哼唱）上搜尋到的權重：runs/eval_autotranspose_v5a1/result.json 的 "pop"
W_ALIGNED = (0.14569108392243899, 0.22483208019516968, 0.34050064099525695, 0.2889761948871343)
WRONG = (-12, 12, -7, 7, -5, 5, -2, 2, -1, 1)     # 訓練時故意給錯的移調


def _chord_table():
    from src.eval_utils import CHORD_TONES
    table = np.zeros((len(QUALITIES), 12), bool)
    for q, name in enumerate(QUALITIES):
        if q:
            table[q, [t % 12 for t in CHORD_TONES[name]]] = True
    return table


_TABLE = None


def sounding(col):
    """旋律 token -> 每格正在發聲的音高；休止或未知為 -1。"""
    col = np.asarray(col)
    t = np.arange(len(col))
    last = np.maximum.accumulate(np.where(col != HOLD, t, -1))
    v = np.where(last >= 0, col[np.maximum(last, 0)], REST)
    return np.where(v < HOLD, v, -1)


def base_draft(pitch, onset):
    """哼唱 (J,) -> 以 BASE 為中心、逐音取整的音高 (J,) int；無聲為 -1。"""
    pitch = np.asarray(pitch, float)
    v = np.isfinite(pitch)
    out = np.full(len(pitch), -1, np.int64)
    if not v.any():
        return out
    rel = pitch - np.median(pitch[v])
    tune = np.angle(np.exp(2j * np.pi * rel[v]).mean()) / (2 * np.pi)       # 整體音準偏差
    q = hum_front(rel - tune + BASE, onset, "q")
    out[v] = np.rint(q[v]).astype(np.int64)
    return out


def features(d, mel, lo, hi, chord, K=1):
    """(len(KS), 4)。chord (T, ≥2) 逐格。mel：整個視窗的旋律輸入，遮罩區 [lo, hi) 不會被讀取；MASK 當成未知。"""
    global _TABLE
    if _TABLE is None:
        _TABLE = _chord_table()
    out = np.zeros((len(KS), len(FEATS)))
    ctx = np.where(mel > REST, REST, mel)
    left, right = sounding(ctx[:lo]), sounding(ctx[hi:])
    lv, rv = left[left >= 0], right[right >= 0]
    c = np.concatenate([lv, rv])
    j = np.flatnonzero(d >= 0)
    if not len(j) or not len(c):
        return out
    p = d[j][None] + KS[:, None]
    logp = np.log((np.bincount(c % 12, minlength=12) + 1.0) / (len(c) + 12))
    out[:, 0] = logp[p % 12].mean(1)
    out[:, 1] = -((p.mean(1) - c.mean()) / 12) ** 2
    seam = ([np.abs(p[:, 0] - lv[-1])] if len(lv) else []) + ([np.abs(p[:, -1] - rv[0])] if len(rv) else [])
    out[:, 2] = -np.mean(seam, 0) / 12
    cell = lo + j // K                                          # 第 j 小段所在的格（式 26）；V5A2 是查整小節
    root, quality = chord[cell, 0], chord[cell, 1]
    has = quality != 0
    if has.any():
        out[:, 3] = _TABLE[quality[has][None], (p[:, has] - root[has][None]) % 12].mean(1)
    return out


def choose_k(d, mel, lo, hi, chord, K=1, weights=W_ALIGNED):
    return int(KS[(features(d, mel, lo, hi, chord, K) @ np.asarray(weights)).argmax()])


def apply_k(d, k):
    return np.where(d >= 0, np.clip(d + k, 0, 127), -1)


def paste_tokens(pitch, onset, k, max_gap=2):
    """規則法 baseline：K=1 的哼唱 (16m,) 直接變成旋律 token，≤ max_gap 格的無聲縫用前一顆音補滿。"""
    d = apply_k(base_draft(pitch, onset), k)
    out, prev = np.full(len(d), REST, np.int64), -1
    for t, p in enumerate(d):
        if p >= 0:
            out[t] = HOLD if p == prev and not onset[t] else p
        prev = p
    t = 0
    while t < len(out):
        if out[t] != REST:
            t += 1
            continue
        e = t
        while e < len(out) and out[e] == REST:
            e += 1
        if 0 < t and e < len(out) and e - t <= max_gap:
            out[t:e] = HOLD
        t = e
    return out


def quantize_tokens(pitch, onset, k, n_steps, K=1, sd_pos=1.5, sd_ioi=1.0, metric=0.35):
    """傳統節奏量化 baseline：動態規劃把每顆音放到一個 16 分格。

    代價 = (離大概位置多遠)² / 2σ_pos² + (和前一音的間隔差多少)² / 2σ_ioi² + metric × 弱拍程度（0 正拍 … 4 反 16 分）
    參數是合理的手設值，沒有調過。
    """
    d = apply_k(base_draft(pitch, onset), k)
    starts = np.flatnonzero((d >= 0) & (np.asarray(onset) | (np.r_[-1, d[:-1]] != d)))
    out = np.full(n_steps, REST, np.int64)
    if not len(starts):
        return out
    starts = starts[:n_steps]                       # 一格最多一顆音
    u = starts / K
    grid = np.arange(n_steps)
    pos = grid % STEPS_PER_BAR
    weak = np.select([pos == 0, pos == 8, pos % 4 == 0, pos % 2 == 0], [0, 1, 2, 3], 4)
    local = (grid[None] - u[:, None]) ** 2 / (2 * sd_pos ** 2) + metric * weak[None]
    gap = grid[:, None] - grid[None]                # gap[g, g'] = g − g'
    cost, back = local[0].copy(), []
    for i in range(1, len(u)):
        tr = np.where(gap > 0, (gap - (u[i] - u[i - 1])) ** 2 / (2 * sd_ioi ** 2), np.inf) + cost[None]
        back.append(tr.argmin(1))
        cost = tr.min(1) + local[i]
    g = [int(cost.argmin())]
    for bk in reversed(back):
        g.append(int(bk[g[-1]]))
    g = g[::-1]
    for i, (s, c) in enumerate(zip(starts, g)):
        nxt = starts[i + 1] if i + 1 < len(starts) else len(d)
        dur = max(1, int(round((d[s:nxt] >= 0).sum() / K)))
        end = g[i + 1] if i + 1 < len(g) else n_steps
        e = end if end - (c + dur) <= 2 else c + dur
        out[c:min(e, end)] = HOLD
        out[c] = d[s]
    return out


def _selftest():
    ok = True

    def check(name, cond):
        nonlocal ok
        ok &= bool(cond)
        print(f"  {'✓' if cond else '✗'} {name}")

    H, R = HOLD, REST
    tune = [60, H, 62, H, 64, H, H, H, 65, H, 64, H, 62, H, H, H]
    mel = np.array(tune * 4)
    chord = np.tile([0, 1, 0, 0], (64, 1))
    lo, hi = 16, 32
    hum = sounding(mel[lo:hi]).astype(float) - 5.2
    on = mel[lo:hi] < HOLD
    d = base_draft(hum, on)
    k = choose_k(d, mel, lo, hi, chord)
    check("低 5.2 半音哼唱，自動對調後和原旋律相同", np.array_equal(apply_k(d, k), sounding(mel[lo:hi])))
    check("規則法還原旋律 token", np.array_equal(paste_tokens(hum, on, k), mel[lo:hi]))
    changed = mel.copy()
    changed[lo:hi] = 100
    check("不讀遮罩區的答案", choose_k(d, changed, lo, hi, chord) == k)
    h4, o4 = np.repeat(hum, 4), np.zeros(64, bool)
    o4[np.flatnonzero(on) * 4] = True
    check("K=4 選到同一個 k*", choose_k(base_draft(h4, o4), mel, lo, hi, chord, 4) == k)
    q = quantize_tokens(h4, o4, k, 16, 4)
    check("節奏量化：對齊的輸入會還原", np.array_equal(q, mel[lo:hi]))
    late = np.r_[np.zeros(2, bool), o4[:-2]]
    late[[0, 2]] = True, False
    q = quantize_tokens(np.r_[h4[:1], h4[:1], h4[:-2]], late, k, 16, 4)
    check("節奏量化：晚半格仍落在原本的拍子", np.array_equal(q < HOLD, mel[lo:hi] < HOLD))
    e = quantize_tokens(np.full(64, np.nan), np.zeros(64, bool), 0, 16, 4)
    check("全無聲時輸出休止", (e == R).all())
    print("全部通過" if ok else "有項目沒通過")
    return ok


if __name__ == "__main__":
    sys.exit(0 if _selftest() else 1)
