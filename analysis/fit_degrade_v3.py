"""從 HumTrans 擬合擬哼唱退化 g 的參數 θ_g 與真人哼唱的等效強度 σ*（圖 (A) 虛線「擬合 θ_g」、(D) H4）。

每段哼唱：pYIN 抽 f0 → 與 MIDI 對齊（f0_utils.best_lag）→
    (1) analysis/f0_utils.py 的誤差拆解：整體移調、微調、漂移、單音誤差、音符內起伏、音程壓縮
    (2) 量化到 MIDI 的 16 分格後，和 MIDI 逐格比對：八度錯誤、起音偏移、漏音、多音、無聲、音尾換氣
彙整成 θ_fit（可辨識的成分才擬合，其餘沿用預設值並列在 not_fitted）。

等效 σ*：模擬器家族是 g(·; θ_default, σ)，σ* = exp(mean_k log(θ_fit[k] / θ_default[k]))，
也就是「預設形狀下，真人哼唱相當於多強的退化」。各成分的比值另外列出，看真人在哪些地方特別差。

擬合檢查：在同一批 MIDI 旋律上，用 g(·; θ_default, σ*) 與 g(·; θ_fit, 1) 各模擬一次，
和真人哼唱算同一組格點統計，三欄並列。

    python analysis/fit_degrade_v3.py --limit 300               # 輸出 runs/hum_fit_v3/fit.json
    python analysis/fit_degrade_v3.py --limit 20 --jobs 4       # 先小量試跑
"""
import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataloader.hum_degrade_v3 import DEFAULT_THETA, SCALED, simulate_hum  # noqa: E402
from dataloader.humtrans_v3 import HUMTRANS_ROOT, clean_grid, hum_grid, list_pairs  # noqa: E402

FITTED = ("tune", "compress", "octave", "note", "drift", "within", "jitter", "drop", "split", "unvoiced", "gap")


def grid_stats(pitch, onset, tokens):
    """哼唱格點 vs MIDI 格點的計數（全是「分子、分母」，跨錄音可以直接相加）。"""
    cp, co = clean_grid(tokens)
    both = np.isfinite(pitch) & np.isfinite(cp)
    s = {}
    off = np.median(pitch[both] - cp[both]) if both.sum() >= 3 else 0.0
    err = np.abs(pitch[both] - off - cp[both])
    s["err_sum"], s["err_n"] = float(np.minimum(err, 6).sum()), int(both.sum())
    s["err_gt05"], s["err_gt1"] = int((err > 0.5).sum()), int((err > 1.0).sum())

    notes = [(a, b, p) for a, b, p, _ in _notes(tokens)]
    s["oct"] = s["oct_n"] = 0
    for a, b, p in notes:
        seg = pitch[a:b]
        if np.isfinite(seg).sum() >= 2:
            s["oct_n"] += 1
            s["oct"] += int(abs(np.nanmedian(seg) - off - p) > 6)

    mid_on, hum_on = np.flatnonzero(co), set(np.flatnonzero(onset).tolist())
    exact = shift = 0
    for t in mid_on:
        if t in hum_on:
            hum_on.discard(t)
            exact += 1
        else:
            for u in (t - 1, t + 1):
                if u in hum_on:
                    hum_on.discard(u)
                    shift += 1
                    break
    s["on_exact"], s["on_shift"], s["on_midi"] = exact, shift, len(mid_on)
    s["on_extra"] = len(hum_on)

    sounding = np.isfinite(cp)
    last = np.zeros(len(cp), bool)
    gaps = gap_n = 0
    for a, b, _ in notes:
        last[b - 1] = True
        if b - a >= 2 and b < len(cp) and np.isfinite(cp[b]):
            gap_n += 1
            gaps += int(not np.isfinite(pitch[b - 1]))
    body = sounding & ~last
    s["unv"], s["unv_n"] = int((body & ~np.isfinite(pitch)).sum()), int(body.sum())
    s["gap"], s["gap_n"] = gaps, gap_n
    return s


def _notes(tokens):
    from dataloader.hum_degrade_v3 import token_notes
    return token_notes(tokens)


def rates(s):
    """把加總後的計數變成比例（和 θ 的成分對應）。"""
    d = lambda a, b: a / b if b else float("nan")
    matched = s["on_exact"] + s["on_shift"]
    return {"err_mean": d(s["err_sum"], s["err_n"]), "err_gt05": d(s["err_gt05"], s["err_n"]),
            "err_gt1": d(s["err_gt1"], s["err_n"]), "octave": d(s["oct"], s["oct_n"]),
            "jitter": d(s["on_shift"], matched), "drop": d(s["on_midi"] - matched, s["on_midi"]),
            "split": d(s["on_extra"], s["on_midi"]), "unvoiced": d(s["unv"], s["unv_n"]),
            "gap": d(s["gap"], s["gap_n"])}


def one(job):
    """單一錄音：回傳 (名稱, f0_utils 摘要, 真人格點計數, MIDI tokens) 或 (名稱, 錯誤訊息)。"""
    name, wav, mid, method = job
    try:
        from analysis.f0_utils import decompose
        g = hum_grid(wav, mid, method)
        if len(g["tokens"]) == 0:
            return name, "MIDI 沒有音符"
        notes = [(a + g["lag"], b + g["lag"], p) for a, b, p in g["notes"]]
        out = decompose(g["times"], g["f0m"], g["voiced"], notes, trim=0.05, drift_sec=1.0, min_frames=5,
                        hop=float(g["times"][1] - g["times"][0]))
        if out is None:
            return name, "可用音符少於 3 個"
        _, summ, _ = out
        summ["lag"] = float(g["lag"])
        return name, summ, grid_stats(g["pitch"], g["onset"], g["tokens"]), g["tokens"]
    except Exception as e:      # 單一檔案壞掉不要中斷整批
        return name, repr(e)


def add(total, s):
    for k, v in s.items():
        total[k] = total.get(k, 0) + v


def simulate_stats(token_list, theta, sigma, seed=0):
    rng = np.random.default_rng(seed)
    total = {}
    for tokens in token_list:
        pitch, onset = simulate_hum(tokens, theta, sigma, rng)
        add(total, grid_stats(pitch, onset, tokens))
    return rates(total)


FIT_KEYS = ("note", "within", "octave", "jitter", "drop", "split", "unvoiced", "gap")   # 用模擬一起擬合的成分
MATCH = ("err_mean", "err_gt05", "err_gt1", "octave", "jitter", "drop", "split", "unvoiced", "gap")


def stat_cost(sim, real):
    """比較模擬與真人 9 項格點統計的 log 相對距離平方和（目標函數）。"""
    return sum((np.log(0.01 + sim[k]) - np.log(0.01 + real[k])) ** 2 for k in MATCH)


def fit_theta(tokens, real, init, sweeps=4):
    """逐成分格點搜尋（coordinate search）：在 log θ 上最小化「模擬 vs 真人」格點統計的距離。

    各成分會互相影響（例如無聲格會把起音往後推，看起來像節奏抖動；音尾無聲會吃掉多音的起音），
    所以不能把量到的比例直接代入。模擬用固定亂數種子，目標函數是確定的但分段常數，
    梯度型或 Nelder–Mead 會卡住，所以用格點搜尋，每一輪把倍率範圍縮小。
    """
    hi = {"note": 3.0, "within": 3.0}
    theta = dict(init)
    best = stat_cost(simulate_stats(tokens, theta, 1.0), real)
    for sweep in range(sweeps):
        mults = np.exp(np.linspace(-1.4, 1.4, 9) / (sweep + 1))
        for k in FIT_KEYS:
            for m in mults:
                cand = dict(theta)
                cand[k] = float(np.clip(theta[k] * m, 1e-4, hi.get(k, 0.95)))
                c = stat_cost(simulate_stats(tokens, cand, 1.0), real)
                if c < best - 1e-9:
                    best, new_val = c, cand[k]
                    theta[k] = new_val
    return theta, simulate_stats(tokens, theta, 1.0), float(best)


def match_sigma(tokens, real, theta, grid=np.arange(0.0, 4.01, 0.05)):
    """在 g(·; θ, σ) 家族上找最能重現真人格點統計的 σ（log 比值的平方和最小）。"""
    cost = [stat_cost(simulate_stats(tokens, theta, sg), real) for sg in grid]
    return float(grid[int(np.argmin(cost))])


def collect(pairs, method, jobs):
    with ProcessPoolExecutor(jobs) as ex:
        results = list(ex.map(one, [(n, w, m, method) for n, w, m in pairs], chunksize=2))
    return [r for r in results if len(r) == 4], [r for r in results if len(r) == 2]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=HUMTRANS_ROOT)
    p.add_argument("--split", default="TRAIN", help="用哪個官方切分擬合")
    p.add_argument("--check-split", default="VALID", help="在這個切分上重估 σ*（報告用的 σ*）；不要用 TEST，真人哼唱測試會用到它")
    p.add_argument("--limit", type=int, default=300)
    p.add_argument("--per-recording", type=int, default=60, help="逐段估 σ* 的錄音數（看哼唱者之間的差異）")
    p.add_argument("--f0", choices=["pyin", "crepe"], default="pyin")
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--out", type=Path, default=ROOT / "runs" / "hum_fit_v3")
    args = p.parse_args()

    pairs = list_pairs(args.root, args.split, args.limit)
    print(f"{args.split}：{len(pairs)} 段哼唱，f0 = {args.f0}")
    ok, bad = collect(pairs, args.f0, args.jobs)
    if not ok:
        sys.exit(f"沒有可用的錄音，例如 {bad[:3]}")
    summ = [r[1] for r in ok]
    tokens = [r[3] for r in ok]
    total = {}
    for r in ok:
        add(total, r[2])
    real = rates(total)
    med = lambda k: float(np.nanmedian([s[k] for s in summ]))

    # 初值：誤差拆解與格點比例直接代入；再用模擬做動差匹配
    init = dict(DEFAULT_THETA)
    init.update({
        "tune": float(np.std([s["tuning"] for s in summ])),
        "compress": float(np.clip(1 - med("interval_slope"), 0.0, 0.6)),
        "note": med("rms_note"), "drift": med("rms_drift"), "within": med("rms_within"),
        **{k: float(np.clip(real[k], 1e-4, 0.95)) for k in ("octave", "jitter", "drop", "split", "unvoiced", "gap")},
    })
    fit, sim_fit, fit_cost = fit_theta(tokens, real, init)
    print(f"擬合距離：初值 {stat_cost(simulate_stats(tokens, init, 1.0), real):.3f} → {fit_cost:.3f}")
    ratios = {k: fit[k] / DEFAULT_THETA[k] for k in FITTED if DEFAULT_THETA[k] > 0}
    sigma_default = match_sigma(tokens, real, DEFAULT_THETA)
    sim_default = simulate_stats(tokens, DEFAULT_THETA, sigma_default)

    # σ*：在擬合後的家族 g(·; θ_fit, σ) 上。擬合集上依定義接近 1；另一個切分與逐段的估計才有資訊
    per_rec = [match_sigma([r[3]], rates(r[2]), fit, np.arange(0.0, 4.01, 0.1)) for r in ok[:args.per_recording]]
    check = {}
    if args.check_split:
        ok2, _ = collect(list_pairs(args.root, args.check_split, min(args.limit, 200)), args.f0, args.jobs)
        if ok2:
            t2 = {}
            for r in ok2:
                add(t2, r[2])
            real2 = rates(t2)
            check = {"split": args.check_split, "recordings": len(ok2), "real": real2,
                     "sigma_star": match_sigma([r[3] for r in ok2], real2, fit)}
    sigma_fit = match_sigma(tokens, real, fit)

    args.out.mkdir(parents=True, exist_ok=True)
    report = {"theta": fit, "sigma_star": check.get("sigma_star", sigma_fit),
              "sigma_star_fit_split": sigma_fit,
              "sigma_star_per_recording": {"median": float(np.median(per_rec)),
                                           "p25": float(np.percentile(per_rec, 25)),
                                           "p75": float(np.percentile(per_rec, 75)), "n": len(per_rec)},
              "sigma_star_default_theta": sigma_default, "theta_init": init,
              "ratios_to_default": ratios,
              "fit_cost": fit_cost, "fitted_by_simulation": list(FIT_KEYS),
              "fitted_by_decomposition": ["tune", "compress", "drift"],
              "not_fitted": [k for k in SCALED if k not in FITTED] + ["transpose", "drift_steps"],
              "real": real, "sim_fit_at_1": sim_fit, "sim_default_at_sigma": sim_default, "check": check,
              "decomposition_median": {k: med(k) for k in ("offset", "tuning", "rms_drift", "rms_note",
                                                           "rms_within", "interval_slope", "lag")},
              "transposed_frac": float(np.mean([s["transpose"] != 0 for s in summ])),
              "recordings": len(ok), "skipped": len(bad), "split": args.split, "f0": args.f0}
    (args.out / "fit.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    with open(args.out / "recordings.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["name", *summ[0].keys()])
        w.writeheader()
        w.writerows({"name": r[0], **r[1]} for r in ok)
    if bad:
        (args.out / "skipped.txt").write_text("\n".join(f"{a}\t{b}" for a, b in bad), encoding="utf-8")

    print(f"\n{len(ok)} 段可用（略過 {len(bad)}）；整體移調不為 0 的錄音 {report['transposed_frac']:.0%}")
    print(f"{'成分':10s}{'預設 θ':>10s}{'初值':>10s}{'擬合 θ':>10s}{'擬合/預設':>10s}")
    for k in FITTED:
        print(f"{k:10s}{DEFAULT_THETA[k]:10.3f}{init[k]:10.3f}{fit[k]:10.3f}{ratios.get(k, float('nan')):10.2f}")
    print(f"\n{'格點統計':10s}{'真人':>8s}{'g(θfit,1)':>11s}{'g(θ0,σ)':>10s}" + (f"{'真人 ' + check['split']:>12s}" if check else ""))
    for k in real:
        extra = f"{check['real'][k]:12.3f}" if check else ""
        print(f"{k:10s}{real[k]:8.3f}{sim_fit[k]:11.3f}{sim_default[k]:10.3f}{extra}")
    pr = report["sigma_star_per_recording"]
    print(f"\n預設 θ 家族上的等效 σ = {sigma_default:.2f}")
    print(f"擬合 θ 家族上的等效 σ*：擬合集 {sigma_fit:.2f}"
          + (f"，{check['split']} {check['sigma_star']:.2f}（{check['recordings']} 段）" if check else "")
          + f"，逐段中位數 {pr['median']:.2f}（IQR {pr['p25']:.2f}–{pr['p75']:.2f}）")
    print(f"\n結果寫在 {args.out / 'fit.json'}")


if __name__ == "__main__":
    main()
