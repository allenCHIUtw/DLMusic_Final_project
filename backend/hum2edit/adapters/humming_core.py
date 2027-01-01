"""Numerical core adapted from PR #1, commit 20cac7311fbb3d6362c22ff82b494245bc86b71c.
Source: dataloader/hum_degrade_v3.py. Changes: empty-note guard and nonnegative compression.
Parameter validation, sampling policy and provenance live in humming.py.
"""
import numpy as np
HOLD, REST = 128, 129
SCALED = ("tune", "compress", "octave", "note", "drift", "within", "jitter", "drop",
          "split", "unvoiced", "gap", "onset_miss")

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
    """擬哼唱退化函數 g(mel(x_M); θ_g, σ)（對應圖二 式 (6)）。

    Args:
        tokens: `(L,)` 遮罩區乾淨旋律 16 分格 token。
        theta: 退化參數字典 θ_g（14 個參數，σ=1 時的基準強度）。
        sigma: 退化縮放強度 σ（訓練時自 U(0, 2) 抽樣，驗證用 σ*）。
        rng: NumPy 亂數生成器。
        lead_pitch: 遮罩前最後仍在響的旋律音高（開頭為 HOLD 時使用）。

    Returns:
        `(pitch, onset)`：
        - `pitch`: `(L,)` float，每格音高（MIDI，含連續偏差），無聲為 NaN
        - `onset`: `(L,)` bool，起音旗標
    """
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
    center = np.median(pitches) if len(pitches) else 0.0
    pitches = center + max(0.0, 1 - s["compress"]) * (pitches - center)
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


def hum_features(pitch, onset):
    """將 `(pitch, onset)` 轉成模型輸入的 `(L, 3)` 哼唱特徵（對應圖二 式 (7) 前半 `h̃_t = π_t - med π`）。

    將有聲格的音高減掉該段自己的中位數，藉此消除整體移調偏移，
    強迫模型只從哼唱中讀取相對旋律輪廓，調性交由前後文 A、C 決定。
    """
    voiced = np.isfinite(pitch)
    ref = np.median(pitch[voiced]) if voiced.any() else 0.0
    rel = np.where(voiced, pitch - ref, 0.0)
    return np.stack([rel, voiced, onset & voiced], -1).astype(np.float32)


