"""【V5A3】音高誤差的參數化退化與哼唱特徵，內容和 V5A1 相同（複製自 hum_degrade_v5a1.py，獨立維護）。

v3 擬哼唱退化 g：h̃ = g(mel(x_M); θ_g, σ)（圖 hum_chord_infilling_v3.png (A) 黃色區）。

輸入是遮罩區的乾淨旋律（16 分格 token），輸出是逐格的哼唱特徵，和真人哼唱經過
pYIN / CREPE → 量化到 16 分格點之後的格式相同，所以測試時可以直接換成真人哼唱：

    pitch  (L,) float  每格的音高（MIDI，可帶小數）；無聲為 nan
    onset  (L,) bool   這格是不是一個新音的起點

退化成分（θ_g 給「σ = 1」時的強度，σ 線性縮放；transpose 不乘 σ，因為真人哼唱的調本來就任意）：
    transpose   整段移調 ∈ [−transpose, transpose−1] 半音        (E)⑦
    tune        整段微調 sd（半音）
    compress    音程壓縮 1 − κ：大跳唱不到位
    octave      八度錯誤率
    note        單音誤差 sd（半音）
    drift       慢速漂移 RMS（半音），時間尺度 drift_steps 格
    within      音符內逐格起伏 sd（半音）：顫音、滑音
    jitter      起音提早或延後 1 格的機率
    drop        漏音率（併入前一個音或變成休止）
    split       多音率（一個音唱成兩個；2/3 是同音重唱，1/3 是半音鄰音）
    unvoiced    逐格音高追蹤失敗（變無聲）
    gap         音尾換氣：音符最後一格無聲
    onset_miss  起音沒被偵測到（連音）

hum_features() 把 (pitch, onset) 轉成模型吃的 (L, 3) 特徵：音高減掉這段哼唱自己的中位數，
所以模型只看得到旋律走向，看不到絕對音高（哼唱的調任意，由前後文決定要補在哪個調）。

    python dataloader/hum_degrade_v5a3.py       # 自我檢查與範例
"""
import json
from pathlib import Path

import numpy as np

HOLD, REST = 128, 129

DEFAULT_THETA = {
    "transpose": 6, "tune": 0.25, "compress": 0.10, "octave": 0.03, "note": 0.30,
    "drift": 0.40, "drift_steps": 32, "within": 0.15, "jitter": 0.25, "drop": 0.08,
    "split": 0.08, "unvoiced": 0.05, "gap": 0.30, "onset_miss": 0.10,
}
# 乘上 σ 的成分；擬合等效 σ* 時也只比這些
SCALED = ("tune", "compress", "octave", "note", "drift", "within", "jitter", "drop",
          "split", "unvoiced", "gap", "onset_miss")
N_HUM_FEAT = 3


def load_theta(path=None):
    """θ_g：None 用預設值；JSON 可以是 θ 本身，或 fit_degrade_v3.py 的輸出（取 "theta"）。"""
    theta = dict(DEFAULT_THETA)
    if path:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        theta.update(data.get("theta", data))
    return theta


def token_notes(tokens, lead_pitch=None):
    """16 分格 token -> [[start, end, pitch, has_onset]]（end 不含）。

    遮罩區開頭若是 HOLD，代表前一個音延續進來：給了 lead_pitch 就把它當成一個沒有起音的音。
    """
    notes, cur = [], None
    if len(tokens) and tokens[0] == HOLD and lead_pitch is not None and lead_pitch < HOLD:
        cur = [0, None, int(lead_pitch), False]
    for t, tok in enumerate(list(tokens) + [REST]):
        if tok == HOLD:
            continue
        if cur is not None:
            cur[1] = t
            notes.append(cur)
        cur = [t, None, int(tok), True] if tok < HOLD else None
    return notes


def smooth_noise(n, scale, rng):
    """長度 n、時間尺度 scale 格、RMS 為 1 的平滑隨機曲線。"""
    if n == 0:
        return np.zeros(0)
    pad = int(3 * scale)
    white = rng.standard_normal(n + 2 * pad)
    k = np.arange(-pad, pad + 1)
    kernel = np.exp(-0.5 * (k / max(scale, 1e-6)) ** 2)
    curve = np.convolve(white, kernel / kernel.sum(), mode="same")[pad:pad + n]
    curve -= curve.mean()
    rms = np.sqrt(np.mean(curve ** 2))
    return curve / rms if rms > 1e-9 else np.zeros(n)


def simulate_hum(tokens, theta, sigma, rng, lead_pitch=None):
    """g(mel(x_M); θ, σ)：回傳 (pitch (L,) float，無聲為 nan；onset (L,) bool)。"""
    L = len(tokens)
    s = {k: theta[k] * sigma for k in SCALED}
    prob = lambda k: min(1.0, max(0.0, s[k]))
    notes = token_notes(tokens, lead_pitch)

    # 漏音：併入前一個相鄰的音，或直接變休止；至少留一個音
    kept = []
    for n in notes:
        if n[3] and len(notes) > 1 and rng.random() < prob("drop") and (kept or n is not notes[-1]):
            if kept and kept[-1][1] == n[0] and rng.random() < 0.5:
                kept[-1][1] = n[1]
            continue
        kept.append(n)
    notes = kept or notes[:1]

    # 多音：一個音唱成兩個（同音重唱或鄰音）
    out = []
    for n in notes:
        if n[1] - n[0] >= 2 and rng.random() < prob("split"):
            k = int(rng.integers(n[0] + 1, n[1]))
            out += [[n[0], k, n[2], n[3]], [k, n[1], n[2] + int(rng.choice([0, 0, 0, 0, -1, 1])), True]]
        else:
            out.append(list(n))
    notes = out

    # 節奏抖動：起音前後移 1 格，保持順序；前一個音若緊接著，就跟著伸縮
    for i, n in enumerate(notes):
        if not n[3] or rng.random() >= prob("jitter"):
            continue
        new = n[0] + int(rng.choice([-1, 1]))
        lo = notes[i - 1][0] + 1 if i else 0
        if lo <= new < n[1] and new >= 0:
            if i and notes[i - 1][1] == n[0]:
                notes[i - 1][1] = new
            elif i and notes[i - 1][1] > new:
                continue
            n[0] = new

    # 音高：音程壓縮 → 八度錯誤 → 單音誤差 → 整段移調與微調
    pitches = np.array([n[2] for n in notes], float)
    center = np.median(pitches)
    pitches = center + (1 - s["compress"]) * (pitches - center)
    pitches += 12 * rng.choice([-1, 1], len(pitches)) * (rng.random(len(pitches)) < prob("octave"))
    pitches += rng.normal(0, s["note"], len(pitches)) if s["note"] > 0 else 0
    T = int(theta["transpose"])
    pitches += (int(rng.integers(-T, T)) if T > 0 else 0) + (rng.normal(0, s["tune"]) if s["tune"] > 0 else 0)

    drift = s["drift"] * smooth_noise(L, theta["drift_steps"], rng)
    pitch = np.full(L, np.nan)
    onset = np.zeros(L, bool)
    for n, p in zip(notes, pitches):
        a, b = n[0], n[1]
        steps = np.arange(a, b)
        within = rng.normal(0, s["within"], len(steps)) if s["within"] > 0 else 0
        pitch[a:b] = p + drift[a:b] + within
        voiced = rng.random(len(steps)) >= prob("unvoiced")
        if b - a >= 2 and rng.random() < prob("gap"):
            voiced[-1] = False
        pitch[a:b][~voiced] = np.nan
        if n[3] and rng.random() >= prob("onset_miss"):
            first = np.flatnonzero(voiced)
            if len(first):
                onset[a + first[0]] = True
    return pitch, onset


FRONTS = ("id", "q")


def hum_front(pitch, onset, front="id"):
    """v5A1 式 (20) 哼唱前端 φ：偽哼唱與真人哼唱都必須走同一個 φ。

    id（B0）  原樣：逐格音高（可帶小數）
    q （B1）  逐音半音量化 Q(π)_t = round(median_{s∈note(t)} π_s)
              note(t) = 含 t 的「有聲連續段在起音處切開」的一段；音符內的起伏、漂移被抹平，只留音級
    B2*（CNN 轉譜，只在測試）不在這裡：需要另外的轉譜模型，待做。
    """
    if front == "id":
        return pitch
    if front != "q":
        raise ValueError(f"front 只能是 {FRONTS}：{front}")
    pitch = np.asarray(pitch, float)
    out = np.full(len(pitch), np.nan)
    voiced = np.isfinite(pitch)
    t = 0
    while t < len(pitch):
        if not voiced[t]:
            t += 1
            continue
        e = t + 1
        while e < len(pitch) and voiced[e] and not onset[e]:
            e += 1
        out[t:e] = np.round(np.median(pitch[t:e]))
        t = e
    return out


def hum_features(pitch, onset, front="id"):
    """(pitch, onset) -> (L, 3) float32：[φ(音高) − 這段哼唱的中位數, 有聲, 起音]；front 見 hum_front。"""
    pitch = hum_front(pitch, onset, front)
    voiced = np.isfinite(pitch)
    ref = np.median(pitch[voiced]) if voiced.any() else 0.0
    rel = np.where(voiced, pitch - ref, 0.0)
    return np.stack([rel, voiced, onset & voiced], -1).astype(np.float32)


# ---------------------------------------------------------------- 真人哼唱 → 16 分格

def quantize_f0(f0_midi, voiced, frame_times, step_edges, onset_times=(), min_voiced=0.5, jump=0.75):
    """逐 frame 的音高 -> 逐 16 分格的 (pitch, onset)，格式和 simulate_hum 相同。

    step_edges  (L+1,) 每格的起訖秒數
    onset_times 額外的起音時間（例如能量起音偵測），落在有聲格才算
    起音規則：由無聲變有聲、和前一格差超過 jump 半音、或格內有能量起音
    """
    L = len(step_edges) - 1
    pitch = np.full(L, np.nan)
    idx = np.searchsorted(step_edges, frame_times, side="right") - 1
    for i in range(L):
        sel = idx == i
        if sel.sum() and voiced[sel].mean() >= min_voiced:
            pitch[i] = np.median(f0_midi[sel & voiced])
    # 第一格之前一格長度內若有聲，第一格可能是延續進來的音
    pre = (frame_times >= 2 * step_edges[0] - step_edges[1]) & (frame_times < step_edges[0])
    before = np.median(f0_midi[pre & voiced]) if pre.sum() and voiced[pre].mean() >= min_voiced else np.nan
    has = np.isfinite(pitch)
    onset = np.zeros(L, bool)
    prev = np.concatenate([[before], pitch[:-1]])
    onset |= has & ~np.isfinite(prev)
    with np.errstate(invalid="ignore"):
        onset |= has & (np.abs(pitch - prev) >= jump)
    for t in onset_times:
        i = np.searchsorted(step_edges, t, side="right") - 1
        if 0 <= i < L and has[i]:
            onset[i] = True
    return pitch, onset


# ---------------------------------------------------------------- 自我檢查

def _selftest():
    rng = np.random.default_rng(0)
    ok = True

    def check(name, cond):
        nonlocal ok
        ok &= bool(cond)
        print(f"  {'✓' if cond else '✗'} {name}")

    toks = np.array([HOLD, HOLD, REST, 60, HOLD, HOLD, 62, HOLD, 64, HOLD, HOLD, HOLD, REST, REST, 67, HOLD] * 2)
    clean = {k: (v if k in ("transpose", "drift_steps") else 0) for k, v in DEFAULT_THETA.items()}
    p, o = simulate_hum(toks, clean, 1.0, rng, lead_pitch=57)
    f = hum_features(p, o)
    ref = hum_features(*_clean(toks, 57))
    check("σ 只剩移調時，特徵和乾淨旋律完全相同（移調被中位數消掉）", np.allclose(f, ref))
    p0, o0 = simulate_hum(toks, DEFAULT_THETA, 0.0, rng, lead_pitch=57)
    check("σ = 0 時，特徵和乾淨旋律相同", np.allclose(hum_features(p0, o0), ref))
    check("開頭延續進來的音沒有起音、但有聲", not o0[0] and np.isfinite(p0[0]))

    errs, drops = [], []
    for _ in range(300):
        p, o = simulate_hum(toks, DEFAULT_THETA, 1.0, rng, lead_pitch=57)
        q = hum_features(p, o)
        sel = (q[:, 1] > 0) & (ref[:, 1] > 0)
        errs.append(np.median(np.abs(q[sel, 0] - ref[sel, 0])) if sel.any() else np.nan)
        drops.append(o.sum() / max(ref[:, 2].sum(), 1))
    check(f"σ = 1 時有誤差（|音高誤差| 中位數 {np.nanmedian(errs):.2f} 半音）", 0.1 < np.nanmedian(errs) < 1.5)
    check(f"起音數量大致保留（比例 {np.mean(drops):.2f}）", 0.6 < np.mean(drops) < 1.3)
    big = [np.nanmedian(np.abs(hum_features(*simulate_hum(toks, DEFAULT_THETA, s, rng, 57))[:, 0]
                               - ref[:, 0])) for s in (0.5, 2.0) for _ in range(200)]
    check("σ 越大誤差越大", np.nanmean(big[:200]) < np.nanmean(big[200:]))

    # 量化：理想的逐 frame 音高應該還原成同樣的格點
    edges = np.arange(len(toks) + 1) * 0.125
    times = np.arange(-0.125, edges[-1], 0.01)      # 前面多一格：延續進來的音 57
    step = np.clip(np.searchsorted(edges, times, side="right") - 1, 0, len(toks) - 1)
    cp, co = _clean(toks, 57)
    fm = np.where(times < 0, 57.0, cp[step])
    q_p, q_o = quantize_f0(np.nan_to_num(fm), np.isfinite(fm), times, edges,
                           onset_times=edges[:-1][co] + 0.01)
    check("理想 f0 量化後音高相同", np.allclose(np.nan_to_num(q_p), np.nan_to_num(cp)))
    check("理想 f0 量化後起音相同（同音重唱靠能量起音）", np.array_equal(q_o, co))
    print("全部通過" if ok else "有項目沒通過")
    return ok


def _clean(tokens, lead):
    pitch = np.full(len(tokens), np.nan)
    onset = np.zeros(len(tokens), bool)
    for a, b, p, has in token_notes(tokens, lead):
        pitch[a:b] = p
        onset[a] = has
    return pitch, onset


if __name__ == "__main__":
    import sys
    sys.exit(0 if _selftest() else 1)
