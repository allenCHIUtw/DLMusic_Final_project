"""F0 抽取、對齊與誤差拆解共用工具（自原版 analysis/hum_f0.py 抽出）。

供 `dataloader/humtrans_v3.py`（CREPE F0 選項與 `best_lag`、`hz_to_midi`）與
`analysis/fit_degrade_v3.py`（`decompose` 誤差拆解）共用。
"""
import sys
import types

import numpy as np

VIB_BAND = (4.0, 8.0)  # 顫音頻帶（Hz）


def load_crepe():
    """載入 torchcrepe；以空 torchaudio 模組佔位，音檔改由 soundfile 讀取。"""
    sys.modules.setdefault("torchaudio", types.ModuleType("torchaudio"))
    import torchcrepe
    return torchcrepe


def extract_f0(path, device, model="full", hop=0.01, fmin=50.0, fmax=1000.0):
    """使用 torchcrepe 抽取連續 F0，回傳 `(f0_Hz, periodicity, hop_sec)`。"""
    import soundfile as sf
    import torch
    torchcrepe = load_crepe()
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    audio = torch.from_numpy(audio.mean(axis=1))[None]
    hop_len = int(round(sr * hop))
    with torch.no_grad():
        f0, per = torchcrepe.predict(
            audio, sr, hop_len, fmin, fmax, model,
            decoder=torchcrepe.decode.viterbi, return_periodicity=True,
            batch_size=1024, device=device, pad=True,
        )
    per = torchcrepe.filter.median(per, 3)
    return f0[0].cpu().numpy(), per[0].cpu().numpy(), hop_len / sr


def hz_to_midi(f):
    """將頻率（Hz）轉為連續 MIDI 音高；非正值回傳 NaN。"""
    f = np.asarray(f, float)
    out = np.full(f.shape, np.nan)
    ok = f > 0
    out[ok] = 69 + 12 * np.log2(f[ok] / 440.0)
    return out


def frame_notes(times, notes, trim):
    """找出每個時間點對應的音符索引（-1 表示不在任何音符內）；頭尾各裁掉 `trim` 秒以避開滑音。"""
    idx = np.full(len(times), -1)
    for i, (on, off, _) in enumerate(notes):
        a, b = on + trim, off - trim
        if b > a:
            idx[(times >= a) & (times < b)] = i
    return idx


def best_lag(times, f0m, voiced, notes, max_lag, hop):
    """在 `[-max_lag, +max_lag]` 內搜尋使 F0 與 MIDI 音符對齊成本最低的整體時間位移（秒）。"""
    if max_lag <= 0:
        return 0.0
    pitch = np.array([p for _, _, p in notes], float)
    best, best_cost = 0.0, np.inf
    for lag in sorted(np.arange(-max_lag, max_lag + hop / 2, hop), key=abs):
        idx = frame_notes(times, [(a + lag, b + lag, p) for a, b, p in notes], 0.0)
        inside = idx >= 0
        sel = inside & voiced
        if sel.sum() < 10:
            continue
        e = f0m[sel] - pitch[idx[sel]]
        cost = (np.minimum(np.abs(e - np.median(e)), 1.0).sum() + (inside & ~voiced).sum()) / inside.sum()
        if cost < best_cost - 1e-9:
            best, best_cost = float(lag), cost
    return best


def rms(x):
    """計算均方根值；空序列回傳 NaN。"""
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else float("nan")


def vibrato_fraction(x, fs):
    """計算音符內起伏在顫音頻帶（4–8 Hz）的能量占比（相對於 1–20 Hz）。"""
    from scipy.signal import welch
    x = x - np.polyval(np.polyfit(np.arange(len(x)), x, 1), np.arange(len(x)))
    f, pxx = welch(x, fs=fs, nperseg=min(len(x), 64))
    band = (f >= 1) & (f <= 20)
    tot = pxx[band].sum()
    return float(pxx[(f >= VIB_BAND[0]) & (f <= VIB_BAND[1])].sum() / tot) if tot > 0 else float("nan")


def decompose(times, f0m, voiced, notes, trim=0.05, drift_sec=1.0, min_frames=5, hop=0.01):
    """將對齊後的 F0 誤差拆解為「整體移調 + 慢速漂移 + 單音誤差 + 音符內起伏」，回傳 `(rows, summary, extra)`。"""
    idx = frame_notes(times, notes, trim)
    kept = []
    for i, (on, off, p) in enumerate(notes):
        sel = (idx == i) & voiced
        if sel.sum() < min_frames:
            continue
        e = f0m[sel] - p
        kept.append({
            "i": i, "on": on, "off": off, "pitch": int(p), "med": float(np.median(e)),
            "frames": np.flatnonzero(sel), "cover": sel.sum() / max((idx == i).sum(), 1),
        })
    if len(kept) < 3:
        return None

    med = np.array([k["med"] for k in kept])
    pitch = np.array([k["pitch"] for k in kept])
    tc = np.array([(k["on"] + k["off"]) / 2 for k in kept])

    o = float(np.median(med))          # 整體移調
    m = med - o                        # 去掉整體移調後的單音偏差
    w = np.exp(-0.5 * ((tc[:, None] - tc[None]) / drift_sec) ** 2)
    np.fill_diagonal(w, 0.0)           # 扣除自身，避免單音誤差滲入漂移估計
    ws = w.sum(1)
    d = np.where(ws > 1e-3, w @ m / np.maximum(ws, 1e-12), 0.0)  # 慢速漂移
    n = m - d                          # 單音誤差

    within, vib = [], []
    for k in kept:
        x = f0m[k["frames"]] - k["pitch"] - k["med"]
        within.append(x)
        if len(x) >= int(0.4 / hop):
            vib.append(vibrato_fraction(x, 1 / hop))
    within = np.concatenate(within)

    # 音程壓縮斜率：只計算原本相鄰且不同音高的音符對
    dt, dh = [], []
    for a, b, ma, mb in zip(kept[:-1], kept[1:], m[:-1], m[1:]):
        if b["i"] == a["i"] + 1 and b["pitch"] != a["pitch"]:
            dt.append(b["pitch"] - a["pitch"])
            dh.append(b["pitch"] + mb - a["pitch"] - ma)
    dt, dh = np.array(dt, float), np.array(dh, float)

    # 規則吸附（已知正確移調 o 與音階）：評估規則法上限
    q = pitch + m
    pcs = sorted({int(p) % 12 for _, _, p in notes})
    scale = np.array([p for p in range(128) if p % 12 in pcs])
    snap_scale = scale[np.abs(scale[None] - q[:, None]).argmin(1)]

    rows = [{
        "note": k["i"], "onset": round(k["on"], 3), "dur": round(k["off"] - k["on"], 3),
        "pitch": k["pitch"], "err": float(mi), "drift": float(di), "note_err": float(ni),
        "cover": round(float(k["cover"]), 3),
        "fail_semitone": int(round(pi + mi) != pi),
        "fail_semitone_dedrift": int(round(pi + ni) != pi),
        "fail_scale": int(si != pi),
    } for k, mi, di, ni, pi, si in zip(kept, m, d, n, pitch, snap_scale)]

    summ = {
        "notes_total": len(notes), "notes_used": len(kept),
        "offset": o, "transpose": int(round(o)), "tuning": o - round(o),
        "drift_range": float(d.max() - d.min()),
        "rms_drift": rms(d), "rms_note": rms(n), "rms_within": rms(within),
        "interval_slope": float(dh @ dt / (dt @ dt)) if len(dt) >= 3 else float("nan"),
        "vibrato_frac": float(np.median(vib)) if vib else float("nan"),
        "fail_semitone": float(np.mean([r["fail_semitone"] for r in rows])),
        "fail_semitone_dedrift": float(np.mean([r["fail_semitone_dedrift"] for r in rows])),
        "fail_scale": float(np.mean([r["fail_scale"] for r in rows])),
    }
    return rows, summ, {"dt": dt, "dh": dh, "d": d, "kept": kept, "o": o}
