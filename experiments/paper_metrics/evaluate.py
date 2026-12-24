"""用十篇論文的指標評估 v35（主幹 A + C）。不訓練、不改模型與主程式，只讀 checkpoint 推論。

配對、格點、吸附和 experiments/align_calib 相同（TEST 769 段、cal5 每人 5 段校正延遲、推論前吸附），
所以 hum_acc 應和 runs/align_calib/TEST.json 的 cal5（a_c 0.335）一致，可當作重現檢查。
用到的前處理已複製進本檔，只依賴 main 上就有的 dataloader／models／src，不需要 experiments/align*、hum_snap。
校正檔：有 runs/align_calib/calib.json 就讀，沒有就從 HumTrans TRAIN（HUMTRANS_FULL）建 runs/paper_metrics/calib.json。

一、前端（哼唱 → 音符，不經模型）：#1 Molina、#2 Dynamic HumTrans
    整段錄音量化到 16 分格 → 扣整段音準偏差 → 音符 → 和 HumTrans 標註比 COn／COnP／COnPOff／只看音高，
    各附容許差八度（論文設定）與容許整段移調（v35 只用相對音高）版本，以及錯誤分類。
    參考答案兩種：raw（原始 MIDI，769 段）、filtered（Dynamic HumTrans 修正過起訖的 440 段，可和論文表直接比）。
    ⚠️ 格點用 MIDI 的速度（和 v35 流程相同），所以這是「速度已知」下的結果。
二、生成端（遮罩區）：
    系統  hum（真人哼唱＋和弦）、nohum（只有和弦）、original（原曲該段，真實音樂的參考值）、
          paste（把另一首歌同長度的原曲片段直接貼進來，不經模型的 A B′ C 基準）
    逐段  hum_acc、和弦音比例、接縫跳進（v35 原有）；#4 H1；#5 dH1、gs_cross；#6 D_P、D_D（和原曲比）
    整組  #3 Yang & Lerch：各特徵的 OA、KLD（對原曲組）與多樣性
    差值與 95% CI 以 HumTrans 曲目為單位 bootstrap（沿用 src/validate.diff_ci）。
三、聽測（選用）：--listening 檔.csv
    成對比較欄位 rater,winner,loser → #7 Bradley-Terry；評分欄位 rater,system,score → #5 MOS。
沒有算：NLL（src/validate_v3.py）、CPI、SI、FAD／FMD（需要另外安裝嵌入模型，metrics.frechet_distance 已備好）。

    HUMTRANS_ROOT=~/data/HumTrans ~/.venvs/humnoise/bin/python experiments/paper_metrics/evaluate.py \\
        --split TEST --out runs/paper_metrics/TEST.json
"""
import argparse
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(HERE)]
import metrics as M  # noqa: E402
from dataloader.hum_degrade_v3 import hum_features, quantize_f0  # noqa: E402
from dataloader.humtrans_v3 import best_segment, extract_f0, hum_grid, list_pairs  # noqa: E402
from dataloader.POPloader_v3 import MEL, STEPS_PER_BAR, POP909HumInfilling  # noqa: E402
from models.hum_chord_transformer_v3 import load_model  # noqa: E402
from src.generate_v3 import infill  # noqa: E402
from src.real_hum_v3 import hum_acc  # noqa: E402
from src.eval_utils import diff_ci, mean, seam_jumps  # noqa: E402
from src.validate_v3 import chord_tone_ratio  # noqa: E402

FILTERED = Path(os.environ.get("HUMTRANS_FILTERED", Path.home() / "data/HumTrans_cnn/filtered_test"))
TRAIN_ROOT = Path(os.environ.get("HUMTRANS_FULL", Path.home() / "data/HumTrans_full"))
CALIB_FILES = (ROOT / "runs/align_calib/calib.json", ROOT / "runs/paper_metrics/calib.json")
LAGFIX = 0.18       # TRAIN 300 段 best_lag 的中位數（同 experiments/align）
LAGS = ("lagfix", "cal5", "oracle")
CAL = {}


# ---------------------------------------------------------------- 哼唱前處理（同 experiments/align_calib 與 dataloader/hum_snap，
# 複製在這裡，讓本程式在沒有那些檔案的 main 上也能執行）

def clip_lag(p):
    try:
        return hum_grid(p[1], p[2])["lag"]
    except Exception:
        return None


def load_calib(n=5):
    """每位歌手 TRAIN 隨機 n 段的 best_lag（校正段相當於請使用者先哼指定旋律）。已有 calib.json 就直接讀。"""
    for f in CALIB_FILES:
        if f.exists():
            return json.loads(f.read_text(encoding="utf-8"))
    rng, by = np.random.default_rng(0), {}
    for p in list_pairs(TRAIN_ROOT, "TRAIN"):
        by.setdefault(p[0].split("_")[0], []).append(p)
    out = {}
    with ProcessPoolExecutor(6) as ex:
        for singer, ps in sorted(by.items()):
            out[singer] = [x for x in ex.map(clip_lag, [ps[i] for i in rng.permutation(len(ps))[:n]]) if x is not None]
    CALIB_FILES[-1].parent.mkdir(parents=True, exist_ok=True)
    CALIB_FILES[-1].write_text(json.dumps(out, indent=1))
    return out


def prep(p):
    """一段錄音 -> (名稱, 格點資料)；失敗時回傳 (名稱, 錯誤訊息)。"""
    name, wav, mid = p
    try:
        g = hum_grid(wav, mid)
    except Exception as e:
        return name, repr(e)
    g["onsets_t"] = np.asarray(extract_f0(wav)["onsets"])
    g["step"] = float(np.median(np.diff(g["edges"])))
    g["cal5"] = float(np.median(CAL[name.split("_")[0]][:5]))
    return name, g


def grid_cal5(g, s, L):
    """速度用標註、延遲用每人 5 段校正：該段 L 格的 (pitch, onset)。前面多算 1 格當前文。"""
    t = np.arange(-1, L + 1) * g["step"] + g["edges"][s] + g["cal5"]
    q, o = quantize_f0(np.nan_to_num(g["f0m"]), g["voiced"], g["times"], t, onset_times=g["onsets_t"])
    return q[1:], o[1:]


def snap_hum(hum, mask):
    """hum (B, T, 3)、mask (B, T)：扣整段音準偏差後吸附到半音，再減掉自己的中位數。"""
    rel, v = hum[..., 0].float(), (hum[..., 1] > 0) & mask.bool()
    ang = 2 * np.pi * rel
    off = torch.atan2((torch.sin(ang) * v).sum(1), (torch.cos(ang) * v).sum(1)) / (2 * np.pi)
    snapped = (rel - off[:, None]).round()
    med = torch.where(v, snapped, torch.nan).nanmedian(1).values.nan_to_num(0.0)
    out = hum.clone()
    out[..., 0] = torch.where(v, snapped - med[:, None], 0.0).to(hum.dtype)
    return out
SAMPLE_KEYS = ("hum_acc", "chord", "jump", "H1_mask", "dH1", "gs_cross", "D_P", "D_D")
LOWER_BETTER = {"jump", "dH1"}


# ---------------------------------------------------------------- 一、前端

def frontend_one(name, g, split):
    """一段錄音 -> {參考答案: {延遲: 分數}}。"""
    refs = {"raw": g["notes"]}
    f = FILTERED / f"{name}_onsets_offsets.txt"
    if split == "TEST" and f.exists():
        oo = np.loadtxt(f, ndmin=2) / 44100
        if len(oo) == len(g["notes"]):
            refs["filtered"] = [(a, b, n[2]) for (a, b), n in zip(oo, g["notes"])]
    out = {}
    for lname in LAGS:
        lag = {"lagfix": LAGFIX, "cal5": g["cal5"], "oracle": g["lag"]}[lname]
        pitch, onset = quantize_f0(np.nan_to_num(g["f0m"]), g["voiced"], g["times"], g["edges"] + lag,
                                   onset_times=g["onsets_t"])
        for rname, ref in refs.items():
            # raw 標註在 MIDI 時間軸（格點已用 lag 對齊，所以用 edges）；filtered 是錄音時間軸（edges + lag）
            est = M.grid_notes(pitch, onset, g["edges"] + (lag if rname == "filtered" else 0.0))
            out.setdefault(rname, {})[lname] = M.frontend_scores(ref, est)
    return out


def frontend(G, split):
    acc = {}
    for name, g in G:
        for rname, by_lag in frontend_one(name, g, split).items():
            for lname, s in by_lag.items():
                acc.setdefault(rname, {}).setdefault(lname, []).append(s)
    res = {}
    for rname, by_lag in acc.items():
        for lname, ss in by_lag.items():
            r = {"n": len(ss)}
            for k, v in ss[0].items():
                r[k] = (np.mean([s[k] for s in ss], 0).round(4).tolist() if isinstance(v, tuple)
                        else round(float(np.mean([s[k] for s in ss])), 4))
            res.setdefault(rname, {})[lname] = r
    return res


# ---------------------------------------------------------------- 二、生成端

def pair_windows(G, split):
    """和 experiments/align/evaluate.py 相同的配對（同一個 rng 與順序）。"""
    ds = POP909HumInfilling({"VALID": "val", "TEST": "test"}[split], sigma=0.0)
    rng = np.random.default_rng(0)
    pool = {m: [i for i in rng.permutation(len(ds)) if ds.items[i][3][1] == m] for m in ds.mask_bars}
    used = dict.fromkeys(pool, 0)
    T, meta = {k: [] for k in ("x", "mask", "chord", "target", "hum")}, []
    for name, g in G:
        for m in sorted(pool, reverse=True):
            L = m * STEPS_PER_BAR
            s = best_segment(g["tokens"], g["pitch"], L)
            if s is None:
                continue
            i = pool[m][used[m] % len(pool[m])]
            used[m] += 1
            it = ds[i]
            msk = it["mask"].numpy()
            q, o = grid_cal5(g, s, L)
            f = np.zeros((len(msk), 3), np.float32)
            f[msk] = hum_features(q, o)
            for k in ("x", "mask", "chord", "target"):
                T[k].append(it[k])
            T["hum"].append(torch.from_numpy(f))
            meta.append({"name": name, "tune": name.split("_")[1], "ref": g["tokens"][s:s + L], "m": m,
                         "song": ds.items[i][0]})
            break
    return T, meta


def paste_baseline(target, mask, meta):
    """每段的遮罩區換成「下一個同遮罩長度、不同 POP909 歌曲」的原曲遮罩區。"""
    out = target.copy()
    B = len(meta)
    for b in range(B):
        for d in range(1, B):
            c = (b + d) % B
            if meta[c]["m"] == meta[b]["m"] and meta[c]["song"] != meta[b]["song"]:
                out[b][mask[b]] = target[c][mask[c]]
                break
    return out


def sample_rows(seq, target, mask, chord, meta, with_hum):
    """逐段指標 -> {指標: (B, 2) 的 (分子, 分母)}；nan 記為 (0, 0)。"""
    rows = {k: [] for k in SAMPLE_KEYS}
    val = lambda v: (0.0, 0.0) if v is None or not np.isfinite(v) else (float(v), 1.0)
    for b in range(len(meta)):
        q, t, msk = seq[b], target[b], mask[b]
        rows["hum_acc"].append(hum_acc(q[msk, MEL], meta[b]["ref"])[0] if with_hum else (0.0, 0.0))
        rows["chord"].append(chord_tone_ratio(q, msk, chord[b]))
        rows["jump"].append(seam_jumps(q[:, MEL], msk))
        c = M.context_scores(q, msk)
        for k in ("H1_mask", "dH1", "gs_cross"):
            rows[k].append(val(c[k]))
        d = M.polyffusion_oa(q, t, msk)
        rows["D_P"].append(val(d["D_P"]))
        rows["D_D"].append(val(d["D_D"]))
    return {k: np.array(v, float) for k, v in rows.items()}


def generate(X, model, hum_on, bs=128):
    dev = X["x"].device
    gen, out = torch.Generator(dev).manual_seed(0), []
    for i in range(0, len(X["x"]), bs):
        z = slice(i, i + bs)
        n = len(X["x"][z])
        out.append(infill(model, X["x"][z], X["mask"][z], X["chord"][z], X["hum"][z],
                          torch.ones(n, dtype=torch.bool, device=dev), torch.full((n,), hum_on, device=dev), 0.8, gen))
    return torch.cat(out).cpu().numpy()


def generation(G, a):
    T, meta = pair_windows(G, a.split)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    X = {k: torch.stack(v).to(dev) for k, v in T.items()}
    X["hum"] = snap_hum(X["hum"], X["mask"])
    target, mask, chord = (X[k].cpu().numpy() for k in ("target", "mask", "chord"))
    tunes = [mt["tune"] for mt in meta]
    print(f"{a.split} {len(meta)} 段、{len(set(tunes))} 首曲目", flush=True)

    R = {"original": sample_rows(target, target, mask, chord, meta, False)}
    paste = paste_baseline(target, mask, meta)
    R["paste"] = sample_rows(paste, target, mask, chord, meta, False)
    feats = {"original": [M.sample_features(target[b], mask[b]) for b in range(len(meta))],
             "paste": [M.sample_features(paste[b], mask[b]) for b in range(len(meta))]}
    for c in a.conds:
        for sd in a.seeds:
            model, _ = load_model(a.models / f"{c}_s{sd}", dev)
            for h in ("hum", "nohum"):
                seq = generate(X, model, h == "hum")
                r = sample_rows(seq, target, mask, chord, meta, True)
                R[f"{c}/{h}"] = {k: R.get(f"{c}/{h}", {}).get(k, 0) + v for k, v in r.items()}
                if sd == a.seeds[0]:
                    feats[f"{c}/{h}"] = [M.sample_features(seq[b], mask[b]) for b in range(len(meta))]
                print(f"  {c} s{sd} {h}: hum_acc {mean(r['hum_acc']):.3f}", flush=True)
            del model

    table = {s: {k: mean(v) for k, v in r.items()} for s, r in R.items()}
    diffs = {}
    for c in a.conds:
        for x, y in ((f"{c}/hum", "original"), (f"{c}/hum", "paste"), (f"{c}/hum", f"{c}/nohum")):
            for k in SAMPLE_KEYS:
                if k == "hum_acc" and y != f"{c}/nohum":
                    continue
                d = diff_ci(R[x][k], tunes, R[y][k], tunes)
                diffs[f"{x} − {y}: {k}"] = {"diff": d["diff"], "ci95": d["ci95"]}
    yl = {s: M.set_oa_kld(f, feats["original"]) for s, f in feats.items() if s != "original"}
    yl["original"] = M.set_oa_kld(feats["original"], feats["original"])
    return {"n": len(meta), "tunes": len(set(tunes)), "table": table, "diff": diffs, "yang_lerch": yl}


# ---------------------------------------------------------------- 三、聽測

def listening(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    if rows and "winner" in rows[0]:
        return {"bradley_terry": M.bradley_terry([(r["winner"], r["loser"]) for r in rows])}
    scores = {}
    for r in rows:
        scores.setdefault(r["system"], []).append(float(r["score"]))
    return {"mos": M.mos(scores)}


# ---------------------------------------------------------------- 輸出

def show(res):
    for rname, by_lag in res.get("frontend", {}).items():
        print(f"\n前端（參考答案 {rname}）  F1：COn  COnP  COnPOff  只看音高 | 容許差八度：COnP  只看音高"
              f" | 容許移調：COnP  只看音高 | ND  PU  split  merged")
        for lname, r in by_lag.items():
            f = lambda k: r[k][2]
            print(f"  {lname:7s} n={r['n']:4d}  {f('COn'):.3f} {f('COnP'):.3f} {f('COnPOff'):.3f} {f('pitch_only'):.3f}"
                  f" | {f('COnP_octinv'):.3f} {f('pitch_only_octinv'):.3f}"
                  f" | {f('COnP_keyinv'):.3f} {f('pitch_only_keyinv'):.3f}"
                  f" | {r['ND']:.3f} {r['PU']:.3f} {r['split']:.3f} {r['merged']:.3f}")
    g = res.get("generation")
    if not g:
        return
    print(f"\n生成端（{g['n']} 段）" + "".join(f"{k:>10s}" for k in SAMPLE_KEYS))
    for s, t in g["table"].items():
        print(f"  {s:16s}" + "".join(f"{t[k]:10.3f}" for k in SAMPLE_KEYS))
    print("\n差值與 95% CI（以曲目為單位 bootstrap）")
    for k, d in g["diff"].items():
        lo, hi = d["ci95"]
        flag = "" if lo <= 0 <= hi else "  *"
        print(f"  {k:40s}{d['diff']:+.3f} [{lo:+.3f}, {hi:+.3f}]{flag}")
    print("\nYang & Lerch（對原曲組）：OA ↑ / KLD ↓，多樣性 = 該組組內距離 ÷ 原曲組內距離")
    feats = list(next(iter(g["yang_lerch"].values())))
    print("  " + " " * 16 + "".join(f"{k:>16s}" for k in feats))
    for s, r in g["yang_lerch"].items():
        print(f"  {s:16s}" + "".join(f"{r[k]['OA']:6.2f}/{r[k]['KLD']:4.2f}/{r[k]['intra_gen'] / max(r[k]['intra_ref'], 1e-9):4.2f}"
                                     for k in feats))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["VALID", "TEST"], default="TEST")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--models", type=Path, default=ROOT / "runs/clean_c/models")
    ap.add_argument("--conds", nargs="+", default=["a_c"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--skip", choices=["frontend", "generation"], nargs="*", default=[])
    ap.add_argument("--listening", type=Path, help="聽測結果 csv")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()

    res = {"split": a.split, "conds": a.conds, "seeds": a.seeds}
    if a.listening:
        res["listening"] = listening(a.listening)
        print(json.dumps(res["listening"], indent=1, ensure_ascii=False))
    if set(a.skip) != {"frontend", "generation"}:
        CAL.update(load_calib())
        with ProcessPoolExecutor(6) as ex:
            G = list(ex.map(prep, list_pairs(split=a.split, limit=a.limit), chunksize=4))
        G = [(n, g) for n, g in G if not isinstance(g, str)]
        if "frontend" not in a.skip:
            res["frontend"] = frontend(G, a.split)
        if "generation" not in a.skip:
            res["generation"] = generation(G, a)
    show(res)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
        print(f"\n寫入 {a.out}")


if __name__ == "__main__":
    main()
