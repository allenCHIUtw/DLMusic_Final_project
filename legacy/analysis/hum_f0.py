"""拆解哼唱 f0 曲線的誤差，回答「真實哼唱的誤差主要是哪一種」。

把每段哼唱和它的正確 MIDI 對齊後，音高誤差拆成四個成分（單位：半音）：

    e(t) = f0(t) - 目標音高(t)
         = o              整體移調：整段的中位數偏移（哼的調和樂譜不同、整體偏音準）
         + d_i            慢速漂移：鄰近音符誤差的高斯平滑（標準差 --drift-sec 秒），越唱越高或越低
         + n_i            單音誤差：這個音扣掉漂移後還剩的偏差，也是先驗模型要修的部分
         + w(t)           音符內起伏：顫音、滑音、不穩，不算唱錯

拆解只用簡單濾波：音符中位數 → 鄰近音符高斯平滑（扣除自己，避免把單音誤差吸進漂移）。
另外量兩件事：
    音程壓縮   哼唱音程對樂譜音程的斜率，< 1 代表大跳唱不到位
    規則吸附   在「已知正確移調與音階」下，最近半音／最近音階音會不會吸錯，這是規則法的上限

用法：
    python analysis/hum_f0.py --wav-dir <wav 資料夾> --midi-dir <midi 資料夾> [--limit 200]
    python analysis/hum_f0.py --selftest        # 用合成資料檢查拆解是否正確，不需要資料集

輸出（預設 runs/hum_f0/）：summary.json、recordings.csv、notes.csv、overview.png、examples/*.png
f0 會快取在 ~/.cache/hum_f0/，重跑分析不用再抽一次。
"""
import argparse
import csv
import json
import os
import sys
import tempfile
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dataloader"))
from POPloader import read_notes  # noqa: E402

F0_CACHE = Path.home() / ".cache" / "hum_f0"
VIB_BAND = (4.0, 8.0)  # 顫音頻帶（Hz）


# ---------------------------------------------------------------- f0 抽取

def load_crepe():
    # torchcrepe 只在讀檔時用到 torchaudio，而 torch 2.12 目前沒有相容的 torchaudio，
    # 所以放一個空模組佔位；音檔改用 soundfile 讀。
    sys.modules.setdefault("torchaudio", types.ModuleType("torchaudio"))
    import torchcrepe
    return torchcrepe


def extract_f0(path, device, model="full", hop=0.01, fmin=50.0, fmax=1000.0):
    """回傳 (f0 Hz, periodicity, 每格秒數)；第 i 格的中心在 i * hop 秒。"""
    import soundfile as sf
    import torch
    torchcrepe = load_crepe()
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    audio = torch.from_numpy(audio.mean(axis=1))[None]
    hop_len = int(round(sr * hop))
    with torch.no_grad():
        f0, per = torchcrepe.predict(audio, sr, hop_len, fmin, fmax, model,
                                     decoder=torchcrepe.decode.viterbi, return_periodicity=True,
                                     batch_size=1024, device=device, pad=True)
    per = torchcrepe.filter.median(per, 3)
    return f0[0].cpu().numpy(), per[0].cpu().numpy(), hop_len / sr


def cached_f0(wav, key, device, model, hop, fmin, fmax):
    path = F0_CACHE / f"{model}_{round(hop * 1000)}ms_{fmin:g}-{fmax:g}Hz" / f"{key}.npz"
    if path.exists():
        z = np.load(path)
        return z["f0"], z["per"], float(z["hop"])
    f0, per, hop_s = extract_f0(wav, device, model, hop, fmin, fmax)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".npz")
    os.close(fd)
    np.savez(tmp, f0=f0, per=per, hop=hop_s)
    os.replace(tmp, path)
    return f0, per, hop_s


def hz_to_midi(f):
    f = np.asarray(f, float)
    out = np.full(f.shape, np.nan)
    ok = f > 0
    out[ok] = 69 + 12 * np.log2(f[ok] / 440.0)
    return out


# ---------------------------------------------------------------- 對齊與拆解

def frame_notes(times, notes, trim):
    """每一格對應的音符編號（-1 = 不在任何音符內）；音符頭尾各去掉 trim 秒，避開滑音。"""
    idx = np.full(len(times), -1)
    for i, (on, off, _) in enumerate(notes):
        a, b = on + trim, off - trim
        if b > a:
            idx[(times >= a) & (times < b)] = i
    return idx


def best_lag(times, f0m, voiced, notes, max_lag, hop):
    """在 ±max_lag 內找 MIDI 的整體時間位移。

    用完整音符（不去頭尾），音符邊界才有辨識力；成本是每格 min(|誤差 − 中位數|, 1)，
    音符內卻無聲的格子記 1。成本是連續值，不會因為平手而偏向 0。
    """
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


def decompose(times, f0m, voiced, notes, trim=0.05, drift_sec=1.0, min_frames=5, hop=0.01):
    """回傳 (逐音符資料列, 整段摘要)；可用的音符少於 3 個時回傳 None。"""
    idx = frame_notes(times, notes, trim)
    kept = []
    for i, (on, off, p) in enumerate(notes):
        sel = (idx == i) & voiced
        if sel.sum() < min_frames:
            continue
        e = f0m[sel] - p
        kept.append({"i": i, "on": on, "off": off, "pitch": int(p), "med": float(np.median(e)),
                     "frames": np.flatnonzero(sel), "cover": sel.sum() / max((idx == i).sum(), 1)})
    if len(kept) < 3:
        return None

    med = np.array([k["med"] for k in kept])
    pitch = np.array([k["pitch"] for k in kept])
    tc = np.array([(k["on"] + k["off"]) / 2 for k in kept])

    o = float(np.median(med))          # 整體移調
    m = med - o                        # 去掉整體移調後的單音偏差
    w = np.exp(-0.5 * ((tc[:, None] - tc[None]) / drift_sec) ** 2)
    np.fill_diagonal(w, 0.0)           # 扣除自己：漂移只由鄰居決定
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

    # 音程壓縮：只用原本就相鄰的音符
    dt, dh = [], []
    for a, b, ma, mb in zip(kept[:-1], kept[1:], m[:-1], m[1:]):
        if b["i"] == a["i"] + 1 and b["pitch"] != a["pitch"]:
            dt.append(b["pitch"] - a["pitch"])
            dh.append(b["pitch"] + mb - a["pitch"] - ma)
    dt, dh = np.array(dt, float), np.array(dh, float)

    # 規則吸附（已知正確移調 o 與音階）：吸到的音不是正確音就算失敗
    q = pitch + m
    pcs = sorted({int(p) % 12 for _, _, p in notes})
    scale = np.array([p for p in range(128) if p % 12 in pcs])
    snap_scale = scale[np.abs(scale[None] - q[:, None]).argmin(1)]

    rows = [{"note": k["i"], "onset": round(k["on"], 3), "dur": round(k["off"] - k["on"], 3),
             "pitch": k["pitch"], "err": float(mi), "drift": float(di), "note_err": float(ni),
             "cover": round(float(k["cover"]), 3),
             "fail_semitone": int(round(pi + mi) != pi),
             "fail_semitone_dedrift": int(round(pi + ni) != pi),
             "fail_scale": int(si != pi)}
            for k, mi, di, ni, pi, si in zip(kept, m, d, n, pitch, snap_scale)]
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


def vibrato_fraction(x, fs):
    """音符內起伏在顫音頻帶的能量占比（1–20 Hz 之中）。"""
    from scipy.signal import welch
    x = x - np.polyval(np.polyfit(np.arange(len(x)), x, 1), np.arange(len(x)))
    f, pxx = welch(x, fs=fs, nperseg=min(len(x), 64))
    band = (f >= 1) & (f <= 20)
    tot = pxx[band].sum()
    return float(pxx[(f >= VIB_BAND[0]) & (f <= VIB_BAND[1])].sum() / tot) if tot > 0 else float("nan")


def rms(x):
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else float("nan")


def analyze(f0, per, hop, notes, args):
    times = np.arange(len(f0)) * hop
    f0m = hz_to_midi(f0)
    voiced = (per > args.voicing) & np.isfinite(f0m)
    notes = sorted((float(a), float(b), int(p)) for a, b, p in notes)
    lag = best_lag(times, f0m, voiced, notes, args.max_lag, hop)
    notes = [(a + lag, b + lag, p) for a, b, p in notes]
    out = decompose(times, f0m, voiced, notes, args.trim, args.drift_sec, args.min_frames, hop)
    if out is None:
        return None
    rows, summ, extra = out
    summ["lag"] = lag
    summ["lag_at_edge"] = int(args.max_lag > 0 and abs(abs(lag) - args.max_lag) < hop / 2)
    summ["voiced_frac"] = float(voiced.mean())
    return rows, summ, extra, (times, f0m, voiced, notes)


# ---------------------------------------------------------------- 彙整與輸出

def pair_files(wav_dir, midi_dir, keys=None, split=None, limit=None):
    midis = {p.stem: p for p in Path(midi_dir).rglob("*") if p.suffix.lower() in (".mid", ".midi")}
    wavs = sorted(p for p in Path(wav_dir).rglob("*") if p.suffix.lower() in (".wav", ".flac"))
    allow = None
    if keys:
        table = json.loads(Path(keys).read_text())
        names = table[split] if split else [n for v in table.values() for n in v]
        allow = {Path(str(n)).stem for n in names}
    pairs = [(w, midis[w.stem]) for w in wavs if w.stem in midis and (allow is None or w.stem in allow)]
    print(f"找到 {len(wavs)} 個音檔、{len(midis)} 個 MIDI，配對成功 {len(pairs)} 組")
    return pairs[:limit] if limit else pairs


def summarize(recs, notes, intervals):
    def dist(key):
        v = np.array([r[key] for r in recs], float)
        v = v[np.isfinite(v)]
        if not len(v):
            return None
        q = np.percentile(v, [10, 25, 50, 75, 90])
        return {"p10": q[0], "p25": q[1], "median": q[2], "p75": q[3], "p90": q[4], "n": int(len(v))}

    err = np.abs([n["err"] for n in notes])
    nerr = np.abs([n["note_err"] for n in notes])
    dt = np.concatenate([i[0] for i in intervals]) if intervals else np.array([])
    dh = np.concatenate([i[1] for i in intervals]) if intervals else np.array([])
    ms = {k: float(np.mean([r[k] ** 2 for r in recs])) for k in ("rms_drift", "rms_note", "rms_within")}
    tot = sum(ms.values())
    return {
        "recordings": len(recs), "notes": len(notes),
        "notes_used_frac": float(np.sum([r["notes_used"] for r in recs]) / np.sum([r["notes_total"] for r in recs])),
        "transposed_recordings_frac": float(np.mean([r["transpose"] != 0 for r in recs])),
        "abs_tuning": dist("tuning") and {k: v for k, v in dist("tuning").items()},
        "note_err_abs": {"median": float(np.median(err)), "gt_0.5": float(np.mean(err > 0.5)),
                         "gt_1.0": float(np.mean(err > 1.0))},
        "note_err_abs_dedrift": {"median": float(np.median(nerr)), "gt_0.5": float(np.mean(nerr > 0.5)),
                                 "gt_1.0": float(np.mean(nerr > 1.0))},
        "drift_range": dist("drift_range"),
        "rms": {k: dist(k) for k in ("rms_drift", "rms_note", "rms_within")},
        "mean_square_share": {k: v / tot for k, v in ms.items()} if tot > 0 else None,
        "interval_slope": {"pooled": float(dh @ dt / (dt @ dt)) if len(dt) else None,
                           "per_recording": dist("interval_slope")},
        "vibrato_frac": dist("vibrato_frac"),
        "rule_snap_fail": {k: float(np.mean([n[k] for n in notes]))
                           for k in ("fail_semitone", "fail_semitone_dedrift", "fail_scale")},
        "lag": dist("lag"), "lag_at_edge_frac": float(np.mean([r["lag_at_edge"] for r in recs])),
        # 可用音符不到一半：多半是音高超出 --fmin/--fmax、太小聲或標註沒對齊，這些錄音會拉偏整體統計
        "low_coverage": [r["name"] for r in recs if r["notes_used"] < 0.5 * r["notes_total"]],
    }


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def plot_overview(path, recs, notes, intervals):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    bins = np.linspace(-2, 2, 81)
    ax[0, 0].hist([n["err"] for n in notes], bins, alpha=0.6, label="error (after global offset)")
    ax[0, 0].hist([n["note_err"] for n in notes], bins, alpha=0.6, label="note error (after drift)")
    for x in (-0.5, 0.5):
        ax[0, 0].axvline(x, color="k", ls="--", lw=0.8)
    ax[0, 0].set(title="Per-note pitch error", xlabel="semitones", ylabel="notes")
    ax[0, 0].legend()
    ax[0, 1].hist([r["drift_range"] for r in recs], 40)
    ax[0, 1].set(title="Drift range per recording", xlabel="semitones", ylabel="recordings")
    if intervals:
        dt = np.concatenate([i[0] for i in intervals])
        dh = np.concatenate([i[1] for i in intervals])
        ax[1, 0].scatter(dt + np.random.uniform(-0.2, 0.2, len(dt)), dh, s=3, alpha=0.3)
        lim = max(1, np.abs(dt).max())
        ax[1, 0].plot([-lim, lim], [-lim, lim], "k--", lw=0.8, label="slope 1")
        ax[1, 0].legend()
    ax[1, 0].set(title="Interval: score vs hummed", xlabel="score interval", ylabel="hummed interval")
    ax[1, 1].boxplot([[r[k] for r in recs] for k in ("rms_drift", "rms_note", "rms_within")],
                     tick_labels=["drift", "note", "within-note"])
    ax[1, 1].set(title="RMS of each component per recording", ylabel="semitones")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_example(path, name, curve, extra):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    times, f0m, voiced, notes = curve
    o = extra["o"]
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(times, np.where(voiced, f0m - o, np.nan), lw=0.8, label="hum f0 − global offset")
    for (a, b, p) in notes:
        ax.hlines(p, a, b, color="k", lw=2)
    for k, d in zip(extra["kept"], extra["d"]):
        ax.hlines(k["pitch"] + d, k["on"], k["off"], color="tab:red", lw=1, alpha=0.8)
    ax.plot([], [], color="k", lw=2, label="score")
    ax.plot([], [], color="tab:red", lw=1, label="score + drift")
    ax.set(title=f"{name}  (offset {o:+.2f} st)", xlabel="s", ylabel="MIDI pitch")
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def run(pairs, args):
    import torch
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    (out / "examples").mkdir(parents=True, exist_ok=True)
    recs, notes_all, intervals, skipped = [], [], [], []
    for n, (wav, mid) in enumerate(pairs):
        key = str(wav.relative_to(args.wav_dir).with_suffix("")).replace(os.sep, "__")
        try:
            f0, per, hop = cached_f0(wav, key, device, args.model, args.hop, args.fmin, args.fmax)
            res = analyze(f0, per, hop, read_notes(mid, None), args)
        except Exception as e:  # 單一檔案壞掉不要中斷整批
            skipped.append((wav.name, repr(e)))
            continue
        if res is None:
            skipped.append((wav.name, "可用音符少於 3 個"))
            continue
        rows, summ, extra, curve = res
        recs.append({"name": wav.stem, **summ})
        notes_all += [{"name": wav.stem, **r} for r in rows]
        intervals.append((extra["dt"], extra["dh"]))
        if len(recs) <= args.examples:
            plot_example(out / "examples" / f"{wav.stem}.png", wav.stem, curve, extra)
        if (n + 1) % 50 == 0:
            print(f"  {n + 1}/{len(pairs)}")
    if not recs:
        sys.exit(f"沒有可分析的錄音；略過 {len(skipped)} 個，例如 {skipped[:3]}")

    summary = summarize(recs, notes_all, intervals)
    summary["settings"] = {k: v for k, v in vars(args).items() if k not in ("selftest",)}
    summary["skipped"] = len(skipped)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str))
    write_csv(out / "recordings.csv", recs)
    write_csv(out / "notes.csv", notes_all)
    if skipped:
        (out / "skipped.txt").write_text("\n".join(f"{a}\t{b}" for a, b in skipped))
    plot_overview(out / "overview.png", recs, notes_all, intervals)
    report(summary)
    print(f"\n結果寫在 {out}/")


def report(s):
    f = lambda d, k="median": "—" if not d else f"{d[k]:.2f}"
    print(f"\n錄音 {s['recordings']} 段、音符 {s['notes']} 個（可用音符比例 {s['notes_used_frac']:.0%}）")
    print(f"整體移調不為 0 的錄音：{s['transposed_recordings_frac']:.0%}")
    print(f"音符誤差 |err|（扣整體移調）：中位數 {s['note_err_abs']['median']:.2f}，"
          f">0.5 半音 {s['note_err_abs']['gt_0.5']:.1%}，>1 半音 {s['note_err_abs']['gt_1.0']:.1%}")
    print(f"音符誤差（再扣漂移）：中位數 {s['note_err_abs_dedrift']['median']:.2f}，"
          f">0.5 半音 {s['note_err_abs_dedrift']['gt_0.5']:.1%}，>1 半音 {s['note_err_abs_dedrift']['gt_1.0']:.1%}")
    print(f"漂移範圍中位數 {f(s['drift_range'])} 半音（p90 {f(s['drift_range'], 'p90')}）")
    print("RMS 中位數：漂移 {} / 單音 {} / 音符內 {}".format(*(f(s["rms"][k]) for k in ("rms_drift", "rms_note", "rms_within"))))
    if s["mean_square_share"]:
        print("均方占比：漂移 {:.0%} / 單音 {:.0%} / 音符內 {:.0%}".format(*s["mean_square_share"].values()))
    sl = s["interval_slope"]["pooled"]
    print(f"音程斜率（<1 = 壓縮）：{'—' if sl is None else f'{sl:.2f}'}")
    r = s["rule_snap_fail"]
    print(f"規則吸附失敗率（已知移調與音階，是上限）：最近半音 {r['fail_semitone']:.1%}，"
          f"先扣漂移 {r['fail_semitone_dedrift']:.1%}，最近音階音 {r['fail_scale']:.1%}")
    if s["low_coverage"]:
        names = ", ".join(s["low_coverage"][:5]) + (" …" if len(s["low_coverage"]) > 5 else "")
        print(f"⚠️ {len(s['low_coverage'])} 段錄音可用音符不到一半（{names}），"
              f"請看 recordings.csv 的 voiced_frac，或調整 --fmin/--fmax、--voicing")
    if s["lag_at_edge_frac"] > 0.05:
        print(f"⚠️ {s['lag_at_edge_frac']:.0%} 的錄音時間位移卡在搜尋邊界，標註可能沒對齊，請加大 --max-lag 或檢查資料")
    if s["skipped"]:
        print(f"略過 {s['skipped']} 個檔案，見 skipped.txt")


# ---------------------------------------------------------------- 自我測試

def synth_case(rng, offset=3.3, drift_amp=0.6, note_sd=0.3, vib_amp=0.2, compress=1.0, hop=0.01, n_notes=40,
               drift_period=16.0):
    """合成一段「已知各成分」的哼唱 f0，回傳 (times, f0m, voiced, notes, 真值)。"""
    steps = rng.choice([-4, -2, -1, 0, 1, 2, 3, 5, 7], n_notes)
    pitch = np.clip(60 + np.cumsum(steps), 48, 79)
    dur = rng.choice([0.25, 0.5, 0.75, 1.0], n_notes)
    on = np.concatenate([[0.2], 0.2 + np.cumsum(dur)[:-1]])
    notes = [(float(a), float(a + d - 0.03), int(p)) for a, d, p in zip(on, dur, pitch)]
    times = np.arange(0, on[-1] + dur[-1] + 0.3, hop)
    f0m = np.full(len(times), np.nan)
    errs = rng.normal(0, note_sd, n_notes)
    anchor = pitch.mean()
    for (a, b, p), e in zip(notes, errs):
        sel = (times >= a) & (times < b)
        sung = anchor + compress * (p - anchor)
        drift = drift_amp * np.sin(2 * np.pi * times[sel] / drift_period)
        vib = vib_amp * np.sin(2 * np.pi * 5.5 * times[sel])
        f0m[sel] = sung + offset + drift + e + vib + rng.normal(0, 0.03, sel.sum())
    voiced = np.isfinite(f0m)
    return times, f0m, voiced, notes, {"errs": errs}


def selftest():
    rng = np.random.default_rng(0)
    args = argparse.Namespace(voicing=0.4, trim=0.05, max_lag=0.3, drift_sec=1.0, min_frames=5)
    ok = True

    def check(name, val, lo, hi):
        nonlocal ok
        good = lo <= val <= hi
        ok &= good
        print(f"  {'✓' if good else '✗'} {name} = {val:.3f}（預期 {lo}–{hi}）")

    print("1. 各成分都有：offset 3.3、漂移振幅 0.6（週期 16 秒）、單音 sd 0.3、顫音 0.2（5.5 Hz）")
    t, f, v, notes, truth = synth_case(rng, n_notes=200)
    rows, s, _ = decompose(t, f, v, notes, args.trim, args.drift_sec, args.min_frames)
    check("整體移調 offset", s["offset"], 3.15, 3.45)
    check("漂移 RMS（真值 0.42）", s["rms_drift"], 0.33, 0.50)
    check("單音 RMS（真值 0.30）", s["rms_note"], 0.24, 0.40)
    check("音符內 RMS（真值 0.15）", s["rms_within"], 0.11, 0.20)
    check("顫音占比", s["vibrato_frac"], 0.5, 1.0)
    # 單音誤差會讓斜率在 1 附近有 ±0.06 的抽樣起伏（5 個 seed 實測），不是偏差
    check("音程斜率（真值 1）", s["interval_slope"], 0.9, 1.1)
    est = np.array([r["note_err"] for r in rows])
    true = truth["errs"][[r["note"] for r in rows]]
    check("單音誤差和真值的相關", np.corrcoef(est, true)[0, 1], 0.8, 1.0)

    print("2. 只有音程壓縮 0.8")
    t, f, v, notes, _ = synth_case(rng, offset=0, drift_amp=0, note_sd=0, vib_amp=0, compress=0.8, n_notes=200)
    _, s, _ = decompose(t, f, v, notes)
    check("音程斜率", s["interval_slope"], 0.75, 0.85)

    print("3. 完全準確：吸附不該失敗")
    t, f, v, notes, _ = synth_case(rng, offset=0, drift_amp=0, note_sd=0, vib_amp=0, n_notes=100)
    _, s, _ = decompose(t, f, v, notes)
    check("最近半音失敗率", s["fail_semitone"], 0, 0)
    check("最近音階音失敗率", s["fail_scale"], 0, 0)

    print("4. 時間位移：MIDI 晚了 0.12 秒")
    t, f, v, notes, _ = synth_case(rng, drift_amp=0.2, note_sd=0.15, n_notes=60)
    shifted = [(a + 0.12, b + 0.12, p) for a, b, p in notes]
    lag = best_lag(t, f, v, shifted, args.max_lag, 0.01)
    check("找到的位移（真值 −0.12）", lag, -0.14, -0.10)

    print("5. 端到端：合成音檔 → torchcrepe → 拆解（offset 2.0、單音 sd 0.3）")
    try:
        ok &= selftest_audio(rng, args)
    except ImportError as e:
        print(f"  略過（缺套件：{e}）")
    print("\n全部通過" if ok else "\n有項目沒通過")
    return ok


def selftest_audio(rng, args):
    import mido
    import soundfile as sf
    import torch
    t, f, v, notes, truth = synth_case(rng, offset=2.0, drift_amp=0.0, note_sd=0.3, vib_amp=0.0, n_notes=30)
    sr = 16000
    ts = np.arange(int(t[-1] * sr)) / sr
    fm = np.interp(ts, t, np.where(v, f, 0))
    hz = np.where(np.interp(ts, t, v.astype(float)) > 0.5, 440 * 2 ** ((fm - 69) / 12), 0)
    phase = 2 * np.pi * np.cumsum(hz) / sr
    audio = sum(np.sin(k * phase) / k for k in range(1, 6)) * (hz > 0) * 0.3

    tmp = Path(tempfile.mkdtemp(prefix="hum_f0_test_"))
    sf.write(tmp / "case.wav", audio.astype(np.float32), sr)
    mid = mido.MidiFile(ticks_per_beat=480)
    tr = mido.MidiTrack()
    mid.tracks.append(tr)
    tr.append(mido.MetaMessage("set_tempo", tempo=500_000))  # 120 BPM：1 秒 = 960 tick
    events = sorted([(a, "note_on", p) for a, _, p in notes] + [(b, "note_off", p) for _, b, p in notes])
    now = 0
    for sec, kind, p in events:
        tick = int(round(sec * 960))
        tr.append(mido.Message(kind, note=p, velocity=80 if kind == "note_on" else 0, time=tick - now))
        now = tick
    mid.save(tmp / "case.mid")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    f0, per, hop = extract_f0(tmp / "case.wav", device, model="tiny")
    res = analyze(f0, per, hop, read_notes(tmp / "case.mid", None), args)
    ok = res is not None
    if ok:
        _, s, _, _ = res
        for name, val, lo, hi in [("整體移調 offset", s["offset"], 1.85, 2.15),
                                  ("單音 RMS（真值 0.30）", s["rms_note"], 0.2, 0.42),
                                  ("時間位移", s["lag"], -0.03, 0.03)]:
            good = lo <= val <= hi
            ok &= good
            print(f"  {'✓' if good else '✗'} {name} = {val:.3f}（預期 {lo}–{hi}）")
    for p in tmp.iterdir():
        p.unlink()
    tmp.rmdir()
    return ok


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--wav-dir", type=Path)
    p.add_argument("--midi-dir", type=Path)
    p.add_argument("--keys", type=Path, help="HumTrans 的 train_valid_test_keys.json，可只分析某個 split")
    p.add_argument("--split", help="搭配 --keys，例如 TEST")
    p.add_argument("--limit", type=int, help="只分析前 N 段（先小量試跑）")
    p.add_argument("--model", choices=["tiny", "full"], default="full", help="torchcrepe 模型")
    p.add_argument("--hop", type=float, default=0.01, help="f0 每格秒數")
    p.add_argument("--fmin", type=float, default=50.0, help="音高下限 Hz")
    p.add_argument("--fmax", type=float, default=1000.0, help="音高上限 Hz（約 MIDI 83）")
    p.add_argument("--voicing", type=float, default=0.4, help="periodicity 高於此值才算有聲")
    p.add_argument("--trim", type=float, default=0.05, help="音符頭尾各去掉幾秒，避開滑音")
    p.add_argument("--max-lag", type=float, default=0.3, help="MIDI 整體時間位移的搜尋範圍（秒），0 = 不搜尋")
    p.add_argument("--drift-sec", type=float, default=1.0,
                   help="漂移的時間尺度（高斯平滑的標準差，秒）。合成測試中，σ=1 能抓到週期 ≥16 秒的漂移，"
                        "週期 8 秒約只抓到 3/4；單音誤差會因此略為高估")
    p.add_argument("--min-frames", type=int, default=5, help="音符至少要有幾格有聲才納入")
    p.add_argument("--examples", type=int, default=10, help="畫前 N 段的 f0 對照圖")
    p.add_argument("--device", help="預設有 GPU 就用 GPU")
    p.add_argument("--out", type=Path, default=ROOT / "runs" / "hum_f0")
    p.add_argument("--selftest", action="store_true", help="用合成資料檢查，不需要資料集")
    args = p.parse_args()

    if args.selftest:
        sys.exit(0 if selftest() else 1)
    if not (args.wav_dir and args.midi_dir):
        p.error("需要 --wav-dir 和 --midi-dir（或用 --selftest）")
    run(pair_files(args.wav_dir, args.midi_dir, args.keys, args.split, args.limit), args)


if __name__ == "__main__":
    main()
