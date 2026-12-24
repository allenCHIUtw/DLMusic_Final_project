"""十篇論文的評估指標（只用 numpy／scipy，不碰模型）。對照「評估指標_十篇論文_公式與物理意義.md」。

token 格式同 dataloader/POPloader_v3：每格 (mel, bass, harm, vel)；mel／bass < 128 是起音音高，HOLD 延續，REST 休止；
harm 是起音格的 12 音級位元遮罩（沒有八度、沒有長度）。一小節 16 格。

    #1 Molina 2014、#2 Dynamic HumTrans   note_prf、frontend_scores：COn／COnP／COnPOff、只看音高、容許差八度、錯誤分類
    #3 Yang & Lerch 2020                  sample_features、set_oa_kld：組內／跨組距離 → KDE → OA、KLD
    #4 Jazz Transformer、#5 VLI           pc_entropy、groove、context_scores：H、GS，以及補全段和前後文的差距
    #6 Polyffusion                        hist_oa → D_P、D_D（和原曲同一段比）
    #7 InpaintNet、#5 VLI                 bradley_terry、mos
    #8 FAD、#9 FAD∞、#10 FMD               frechet_distance、frechet_inf（需要另外提供嵌入）
沒有實作：CPI（和弦是模型的輸入條件，不是輸出）、SI（16 小節視窗太短）、NLL（src/validate_v3.py 已有）。
"""
import numpy as np
from scipy import linalg
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.stats import gaussian_kde

HOLD, REST, NO_HARM = 128, 129, 0
MEL, BASS, HARM = 0, 1, 2
STEPS_PER_BAR = 16


# ---------------------------------------------------------------- token → 音符

def line_notes(col):
    """mel 或 bass 一條 token -> [(起格, 終格, 音高)]。"""
    notes, cur = [], None
    for t, tok in enumerate(col):
        tok = int(tok)
        if tok < HOLD:
            if cur: notes.append((cur[0], t, cur[1]))
            cur = (t, tok)
        elif tok != HOLD and cur:
            notes.append((cur[0], t, cur[1])); cur = None
    if cur: notes.append((cur[0], len(col), cur[1]))
    return notes


def onset_pcs(row):
    pcs = [int(row[k]) % 12 for k in (MEL, BASS) if row[k] < HOLD]
    return pcs + [pc for pc in range(12) if int(row[HARM]) >> pc & 1]


def any_onset(rows):
    return (rows[:, MEL] < HOLD) | (rows[:, BASS] < HOLD) | (rows[:, HARM] != NO_HARM)


# ---------------------------------------------------------------- #4 #5 H、GS 與前後文一致性

def pc_entropy(rows):
    """#4 H = −Σ h log2 h，h 是這段所有起音（mel、bass、harm）的 12 音級比例；沒有音回傳 nan。越低調性越明確。"""
    h = np.bincount([pc for r in rows for pc in onset_pcs(r)], minlength=12).astype(float)
    if h.sum() == 0: return np.nan
    h = h[h > 0] / h.sum()
    return float(-(h * np.log2(h)).sum())


def groove(rows):
    """一小節的起音 0/1 向量（Q = 16 格；Jazz Transformer 用 64 格）。"""
    return any_onset(rows).astype(int)


def gs(ga, gb):
    """#4 GS = 1 − (1/Q) Σ XOR(gᵃ, gᵇ)：兩小節起音型態相同的比例。"""
    return float(1 - np.mean(ga ^ gb))


def bars_of(mask):
    """遮罩 (T,) -> (遮罩內小節, 前後文小節) 的索引。"""
    nb = len(mask) // STEPS_PER_BAR
    inside = mask[:nb * STEPS_PER_BAR].reshape(nb, STEPS_PER_BAR).any(1)
    return np.flatnonzero(inside), np.flatnonzero(~inside)


def context_scores(seq, mask):
    """#5 VLI 的一致性：補全段和前後文的 H1（逐小節平均）差距、跨段 GS。

    dH1      |H1(補全段) − H1(前後文)|，越小越像同一個調性環境
    gs_cross 補全段每小節和前後文每小節的 GS 平均，越高節奏越接得上
    H1_mask  補全段自己的 H1（看調性清晰度）
    """
    ins, ctx = bars_of(mask)
    bar = lambda b: seq[b * STEPS_PER_BAR:(b + 1) * STEPS_PER_BAR]
    h = lambda bs: np.nanmean([pc_entropy(bar(b)) for b in bs]) if len(bs) else np.nan
    with np.errstate(all="ignore"), _quiet():
        hm, hc = h(ins), h(ctx)
        gm, gc = [groove(bar(b)) for b in ins], [groove(bar(b)) for b in ctx]
        cross = np.mean([gs(a, b) for a in gm for b in gc]) if gm and gc else np.nan
    return {"H1_mask": hm, "dH1": abs(hm - hc), "gs_cross": float(cross)}


class _quiet:
    def __enter__(self):
        import warnings
        self.w = warnings.catch_warnings(); self.w.__enter__(); warnings.simplefilter("ignore")
    def __exit__(self, *a): self.w.__exit__(*a)


# ---------------------------------------------------------------- #6 D_P、D_D

DUR_BINS = np.array([1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 10_000])


def region_notes(seq, mask):
    """遮罩區內起音的 mel + bass 音符（長度截在遮罩尾）。"""
    idx = np.flatnonzero(mask); a, b = idx[0], idx[-1] + 1
    return [n for k in (MEL, BASS) for n in line_notes(seq[a:b, k])]


def hist_oa(x, y, bins):
    """兩組數值的正規化直方圖重疊面積 Σ min(p, q)，0–1；任一邊空回傳 nan。"""
    if len(x) == 0 or len(y) == 0: return np.nan
    p, _ = np.histogram(x, bins); q, _ = np.histogram(y, bins)
    return float(np.minimum(p / p.sum(), q / q.sum()).sum())


def polyffusion_oa(seq, ref, mask):
    """#6 D_P：音高分布重疊；D_D：音長分布重疊。和原曲同一段比，1 = 完全一樣。

    Polyffusion 的逐小節／逐段細節沒查到；這裡對整個遮罩區算直方圖（音高 1 半音一格，音長分 10 級）。
    """
    a, b = region_notes(seq, mask), region_notes(ref, mask)
    return {"D_P": hist_oa([n[2] for n in a], [n[2] for n in b], np.arange(0, 129)),
            "D_D": hist_oa([n[1] - n[0] for n in a], [n[1] - n[0] for n in b], DUR_BINS)}


# ---------------------------------------------------------------- #3 Yang & Lerch

def sample_features(seq, mask):
    """遮罩區的音樂特徵（Yang & Lerch 的子集）。純量：PC、NC、PR、PI、IOI；向量：PCH、NLH。"""
    idx = np.flatnonzero(mask); rows = seq[idx[0]:idx[-1] + 1]
    notes = region_notes(seq, mask)
    pitches = [n[2] for n in notes]
    mel = [n[2] for n in line_notes(rows[:, MEL])]
    on = np.flatnonzero(any_onset(rows))
    pch = np.bincount([pc for r in rows for pc in onset_pcs(r)], minlength=12).astype(float)
    nlh, _ = np.histogram([n[1] - n[0] for n in notes], DUR_BINS)
    return {"PC": len(set(pitches)), "NC": int(len(notes) + sum(bin(int(r[HARM])).count("1") for r in rows)),
            "PR": (max(pitches) - min(pitches)) if pitches else 0,
            "PI": float(np.mean(np.abs(np.diff(mel)))) if len(mel) > 1 else 0.0,
            "IOI": float(np.mean(np.diff(on))) if len(on) > 1 else 0.0,
            "PCH": pch / max(pch.sum(), 1), "NLH": nlh / max(nlh.sum(), 1)}


def _dist(a, b):
    return float(np.linalg.norm(np.atleast_1d(a) - np.atleast_1d(b)))


def set_oa_kld(gen_feats, ref_feats, max_n=300, seed=0):
    """#3 每個特徵：組內距離（原曲兩兩）與跨組距離（生成 vs 原曲）各做 KDE，
    回傳 {特徵: (OA, KLD(組內‖跨組), 組內平均, 跨組平均)}。OA 越大、KLD 越小越像真實資料；
    生成組自己的組內平均明顯偏小代表多樣性下降。"""
    rng = np.random.default_rng(seed)
    pick = lambda f: [f[i] for i in rng.permutation(len(f))[:max_n]]
    G, R = pick(gen_feats), pick(ref_feats)
    out = {}
    for k in R[0]:
        intra = np.array([_dist(R[i][k], R[j][k]) for i in range(len(R)) for j in range(i + 1, len(R))])
        inter = np.array([_dist(g[k], r[k]) for g in G for r in R])
        gen_intra = np.array([_dist(G[i][k], G[j][k]) for i in range(len(G)) for j in range(i + 1, len(G))])
        oa, kld = _kde_compare(intra, inter)
        out[k] = {"OA": oa, "KLD": kld, "intra_ref": float(intra.mean()), "inter": float(inter.mean()),
                  "intra_gen": float(gen_intra.mean())}
    return out


def _kde_compare(p_s, q_s, n=1000):
    try:
        lo, hi = min(p_s.min(), q_s.min()), max(p_s.max(), q_s.max())
        if hi - lo < 1e-9: return 1.0, 0.0
        x = np.linspace(lo, hi, n); dx = x[1] - x[0]
        p, q = gaussian_kde(p_s)(x), gaussian_kde(q_s)(x)
        p, q = p / (p.sum() * dx), q / (q.sum() * dx)
        oa = float(np.minimum(p, q).sum() * dx)
        kld = float((p * np.log((p + 1e-12) / (q + 1e-12))).sum() * dx)
        return oa, kld
    except (np.linalg.LinAlgError, ValueError):
        return np.nan, np.nan


# ---------------------------------------------------------------- #1 #2 音符級轉譜

def note_prf(ref, est, onset_tol=0.05, pitch_tol=50.0, offset=False, offset_ratio=0.2, offset_min=0.05):
    """#1 Molina／mir_eval 的音符配對：ref、est = [(起秒, 終秒, MIDI 音高)]。

    起音差 ≤ onset_tol、音高差 ≤ pitch_tol cents；offset=True 時終點差 ≤ max(offset_ratio × 參考音長, offset_min)。
    一對一最大配對（二分圖），回傳 (P, R, F1, 配對數)。
    """
    if not ref or not est: return 0.0, 0.0, 0.0, 0
    r, e = np.asarray(ref, float), np.asarray(est, float)
    ok = (np.abs(r[:, None, 0] - e[None, :, 0]) <= onset_tol + 1e-9) & \
         (np.abs(r[:, None, 2] - e[None, :, 2]) * 100 <= pitch_tol + 1e-9)
    if offset:
        tol = np.maximum(offset_ratio * (r[:, 1] - r[:, 0]), offset_min)[:, None]
        ok &= np.abs(r[:, None, 1] - e[None, :, 1]) <= tol + 1e-9
    n = int((maximum_bipartite_matching(csr_matrix(ok.astype(np.int8)), perm_type="column") >= 0).sum())
    p, rc = n / len(e), n / len(r)
    return p, rc, (2 * p * rc / (p + rc) if n else 0.0), n


def error_types(ref, est, onset_tol=0.05, pitch_tol=50.0):
    """#1 的錯誤分類（簡化版）：

    ND  參考音在時間上和任何同音高（±pitch_tol）估計音都沒重疊的比例（分母：參考音數）
    PU  估計音在時間上和任何同音高參考音都沒重疊的比例（分母：估計音數）
    Split／Merged：參考音被 ≥ 2 個估計音各蓋住 ≥ 40%／估計音蓋住 ≥ 2 個參考音各 ≥ 40% 的比例（不看音高）
    """
    if not ref or not est: return {"ND": float(bool(ref)), "PU": float(bool(est)), "split": 0.0, "merged": 0.0}
    r, e = np.asarray(ref, float), np.asarray(est, float)
    ov = np.clip(np.minimum(r[:, None, 1], e[None, :, 1]) - np.maximum(r[:, None, 0], e[None, :, 0]), 0, None)
    same = np.abs(r[:, None, 2] - e[None, :, 2]) * 100 <= pitch_tol
    hit = (ov > 0) & same
    cov_r = ov / np.maximum(r[:, 1] - r[:, 0], 1e-6)[:, None] >= 0.4
    return {"ND": float((~hit.any(1)).mean()), "PU": float((~hit.any(0)).mean()),
            "split": float((cov_r.sum(1) >= 2).mean()), "merged": float((cov_r.sum(0) >= 2).mean())}


def frontend_scores(ref, est):
    """#2 Dynamic HumTrans 的設定加上 #1：COn、COnP、COnPOff、只看音高（起音容許 5 秒）。

    _octinv  容許差八度（#2 的設定）：整段平移 12k 個半音，每個指標各取 F1 最高的 k
    _keyinv  容許整段移調（本專案加的）：整段平移 k 個半音；v35 只把相對音高送進模型，這才是模型實際拿到的資訊
    再加錯誤分類（用 COnP 最好的八度平移計算）。"""
    kinds = {"COn": {"pitch_tol": 1e9}, "COnP": {}, "COnPOff": {"offset": True}, "pitch_only": {"onset_tol": 5.0}}
    shift = lambda k: [(a, b, p + k) for a, b, p in est]
    out = {}
    for suffix, ks in (("", [0]), ("_octinv", range(-36, 37, 12)), ("_keyinv", range(-24, 25))):
        for name, kw in kinds.items():
            out[name + suffix] = max((note_prf(ref, shift(k), **kw)[:3] for k in ks), key=lambda r: r[2])
    k8 = max(range(-36, 37, 12), key=lambda k: note_prf(ref, shift(k))[2])
    return out | error_types(ref, shift(k8))


def grid_notes(pitch, onset, edges, detune=True):
    """量化後的哼唱 (pitch 有 nan、onset) 與格邊界秒數 -> [(起秒, 終秒, 四捨五入音高)]。

    detune：先扣掉整段的音準偏差（exp(2πi·音高) 平均相位，同 dataloader/hum_snap）再四捨五入，和 v35 的吸附一致。"""
    voiced = np.isfinite(pitch)
    if detune and voiced.any():
        ang = 2 * np.pi * pitch[voiced]
        pitch = pitch - np.arctan2(np.sin(ang).sum(), np.cos(ang).sum()) / (2 * np.pi)
    notes, start = [], None
    close = lambda a, b: notes.append((float(edges[a]), float(edges[b]), int(round(np.median(pitch[a:b])))))
    for t in range(len(pitch)):
        if start is not None and (not voiced[t] or onset[t]):
            close(start, t); start = None
        if voiced[t] and start is None:
            start = t
    if start is not None: close(start, len(pitch))
    return notes


# ---------------------------------------------------------------- #5 #7 聽測

def bradley_terry(pairs, iters=200):
    """#7 成對比較 [(勝, 負)] -> {系統: 強度 s}（MM 演算法，平局請拆成各半勝）；P(i 勝 j) = sᵢ /(sᵢ + sⱼ)。"""
    items = sorted({x for p in pairs for x in p})
    idx = {k: i for i, k in enumerate(items)}
    W = np.zeros((len(items), len(items)))
    for w, l in pairs: W[idx[w], idx[l]] += 1
    s = np.ones(len(items)); N = W + W.T
    for _ in range(iters):
        denom = (N / (s[:, None] + s[None, :] + 1e-12)).sum(1)
        s = np.where(denom > 0, W.sum(1) / np.maximum(denom, 1e-12), s)
        s = s / np.exp(np.mean(np.log(np.maximum(s, 1e-12))))
    return dict(zip(items, s.tolist()))


def mos(scores):
    """#5 MOS：{系統: [1–5 分]} -> {系統: (平均, 95% CI 半寬)}。"""
    return {k: (float(np.mean(v)), float(1.96 * np.std(v, ddof=1) / np.sqrt(len(v))) if len(v) > 1 else np.nan)
            for k, v in scores.items()}


# ---------------------------------------------------------------- #8 #9 #10 Fréchet 距離

def frechet_distance(a, b):
    """#8 FAD／#10 FMD 的公式：‖μa − μb‖² + Tr(Σa + Σb − 2(ΣaΣb)^½)。a、b 是 (N, D) 嵌入。"""
    mu1, mu2 = a.mean(0), b.mean(0)
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    cov = linalg.sqrtm(s1 @ s2)
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * cov.real))


def frechet_inf(a, b, ns=None, reps=3, seed=0):
    """#9 FAD∞：不同樣本數 N 下的距離對 1/N 做線性回歸，取截距（依 FID∞ 的做法推論，未在原文逐字核對）。"""
    rng = np.random.default_rng(seed)
    ns = ns or np.linspace(max(len(b) // 5, a.shape[1] + 2), len(b), 6).astype(int)
    x, y = [], []
    for n in ns:
        for _ in range(reps):
            x.append(1 / n); y.append(frechet_distance(a, b[rng.choice(len(b), n, replace=False)]))
    return float(np.polyfit(x, y, 1)[1])


# ---------------------------------------------------------------- 自我檢查

def _selftest():
    ref = [(0.0, 0.5, 60), (0.5, 1.0, 62), (1.0, 2.0, 64)]
    assert note_prf(ref, ref)[2] == 1.0
    assert note_prf(ref, [(0.03, 0.5, 60), (0.5, 1.0, 63), (1.0, 2.0, 64)])[2] == 2 / 3
    assert note_prf(ref, [(0.03, 0.5, 60)], offset=True)[3] == 1
    assert frontend_scores(ref, [(a, b, p - 12) for a, b, p in ref])["COnP_octinv"][2] == 1.0
    assert frontend_scores(ref, [(a, b, p + 5) for a, b, p in ref])["COnP_keyinv"][2] == 1.0
    assert error_types(ref, [(0.0, 0.25, 60), (0.25, 0.5, 60)])["split"] == 1 / 3
    seq = np.full((64, 4), [HOLD, REST, NO_HARM, 8]); seq[::4, MEL] = 60; seq[::16, HARM] = 0b10010001
    assert abs(pc_entropy(seq[:16]) - pc_entropy(seq[16:32])) < 1e-9 and gs(groove(seq[:16]), groove(seq[16:32])) == 1
    m = np.zeros(64, bool); m[16:32] = True
    assert polyffusion_oa(seq, seq, m) == {"D_P": 1.0, "D_D": 1.0}
    assert grid_notes(np.array([60, 60, np.nan, 62.2]), np.array([1, 0, 0, 1], bool), np.arange(5) * 0.1, False) == \
        [(0.0, 0.2, 60), (0.30000000000000004, 0.4, 62)]
    s = bradley_terry([("a", "b")] * 3 + [("b", "a")])
    assert abs(s["a"] / (s["a"] + s["b"]) - 0.75) < 1e-3
    x = np.random.default_rng(0).normal(size=(500, 4))
    assert frechet_distance(x, x) < 1e-6 and frechet_distance(x, x + 1) > 3.9
    print("metrics 自我檢查通過")


if __name__ == "__main__":
    _selftest()
