"""【V5A3】評估：哼唱沒對齊時，模型和規則法各掉多少（文件 10.8 F1、10.9、11.5 的 1a）。

checkpoint 可以混放 V5A1、V5A2、V5A3；每個條件下所有方法看到同一批視窗、同一份音高誤差、同一個時間變形。
每個模型拿到自己訓練時的和弦格式（bar 或 token）；和弦音比例則一律用逐格和弦評分，所以 bar 與 token 可以直接比。

哼唱條件（--conds，定義見 dataloader/hum_warp_v5a3.py）
    aligned（上限）、shift:k、speed:f、free:η（頭尾對齊）、raw:η（不做頭尾對齊）
    後面加 +skipS 表示 n = m + S，例如 free:0.5+skip2；只支援 S ≥ 0（n < m 時右側前後文會包含答案）

方法
    規則法     頭尾對齊後逐格貼上 ＋ 自動對調（K = 1）
    節奏量化   動態規劃把每顆音放到拍子上 ＋ 自動對調（K = 4）；參數是手設值
    <模型>     實際生成（MaskGIT）；<模型>·無哼唱 = 關掉哼唱的對照（加 --nohum）

指標（只算遮罩區；信賴區間以歌為單位 bootstrap）
    pitch 絕對音高正確率    rel 先套最佳整段移調    onF 起音 F1（同一格）    onF1 起音 F1（容忍 ±1 格）
    contour 走向距離，越低越好（式 36，對原旋律）    jump 接縫音程差    chord 和弦音比例（規則法沒有伴奏，不算）
    ctr_<聲部>_<single|multi> 式 33 的和弦音比例，分成整小節只有一個和弦、有多個和弦兩組
    contourH 走向距離，但參考是哼唱本身。節奏量化直接照抄哼唱的音，所以一定是 0，不代表它比較好

    python src/eval_v5a3.py runs/<bar> runs/<token> --max-stretch 1.25 --conds aligned free:0 free:0.5 free:1
    python src/eval_v5a3.py runs/<token> --set humtrans --conds aligned free:0 free:1

給兩個以上的模型時，另外列出「其他模型 − 第一個模型」的差與信賴區間，所以基準請放第一個。

預設只看驗證集；TEST 已經看過多次，最後一次才用 --split test --final-test，
結果會另存在該 run 的 test.json，已經有這個檔就不會再跑。
輸出 <out>/result.json、summary.png、diff.png，以及逐視窗分數 windows_*.npz（之後要比任兩個方法不用重跑）。
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataloader.chord_timeline_v5a3 import multi_chord_bars  # noqa: E402
from dataloader.hum_data_v5a3 import (HumTransFree, ErrorBank, exclude_songs, load_fine, load_records)  # noqa: E402
from dataloader.hum_degrade_v5a3 import load_theta  # noqa: E402
from dataloader.hum_draft_v5a3 import base_draft, paste_tokens, quantize_tokens, sounding  # noqa: E402
from dataloader.hum_warp_v5a3 import WarpParams, parse_cond  # noqa: E402
from dataloader.pop_common import QUALITIES  # noqa: E402
from dataloader.POPloader_v5a3 import (BASS, HARM, HOLD, MEL,  # noqa: E402
                                       DATASETS, PATHS, POP909FreeHum)
from models.hum_chord_transformer_v5a3 import load_model  # noqa: E402
from src.generate_v5a3 import infill, setup_plt  # noqa: E402
from src.runlog_v5a3 import CTR, write_json  # noqa: E402
from src.eval_utils import CHORD_TONES, diff_ci, mean, per_song, seam_jumps  # noqa: E402

METRICS = ("pitch", "rel", "onF", "onF1", "contour", "contourH", "jump", "chord")
ALL = (*METRICS, *CTR)
LABEL = {"pitch": "絕對音高正確率 ↑", "rel": "音高（可整段移調）↑", "onF": "起音 F1（同一格）↑", "onF1": "起音 F1（±1 格）↑",
         "contour": "走向距離（對原旋律）↓", "contourH": "走向距離（對哼唱）↓", "jump": "接縫音程差（半音）", "chord": "和弦音比例"}
F1_CONDS = ["aligned", "shift:1", "shift:2", "shift:4", "speed:0.9", "speed:0.95", "speed:1.05", "speed:1.1",
            "free:0", "free:0.25", "free:0.5", "free:1", "raw:0.5", "raw:1"]
RULE, DP = "規則法", "節奏量化"
K_DP = 4


# ---------------------------------------------------------------- 指標

def edit_distance(a, b):
    """兩個整數序列的編輯距離。"""
    prev = np.arange(len(b) + 1)
    for i, x in enumerate(a, 1):
        cur = np.empty_like(prev)
        cur[0] = i
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return int(prev[-1])


def contour(ref, out):
    """式 (36) 的 (分子, 分母)：兩串音高的相鄰音程編輯距離。兩串都沒有音程時分母是 0（不計入）。"""
    a, b = np.diff(ref).tolist(), np.diff(out).tolist()
    return edit_distance(a, b), max(len(a), len(b))


def match_within(a, b, tol):
    """兩組已排序的起音位置，一對一配對、相差 ≤ tol 格的最大配對數。"""
    i = j = n = 0
    while i < len(a) and j < len(b):
        if abs(a[i] - b[j]) <= tol:
            n, i, j = n + 1, i + 1, j + 1
        elif a[i] < b[j]:
            i += 1
        else:
            j += 1
    return n


def hum_sequence(hum):
    """哼唱特徵 (J, 3) -> 音符音高序列（切音、逐音取整後）。"""
    pitch = np.where(hum[:, 1] > 0, hum[:, 0], np.nan)
    on = hum[:, 2] > 0
    d = base_draft(pitch, on)
    return d[(d >= 0) & (on | (np.r_[-1, d[:-1]] != d))]


def score(gen, tgt, mask, chord, hum_seq):
    """gen、tgt (T, 4) 或只有旋律 (T,) -> {指標: (分子, 分母)}。只有旋律時（規則法沒有伴奏）不算和弦音比例。
    chord (T, ≥2) 要給逐格和弦（chord_ref）。"""
    full = gen.ndim == 2
    g, t = (gen[:, MEL], tgt[:, MEL]) if full else (gen, tgt)
    sg, st = sounding(g)[mask], sounding(t)[mask]
    n = int((st >= 0).sum())
    d = (sg - st)[(sg >= 0) & (st >= 0)]
    go, to = np.flatnonzero(g[mask] < HOLD), np.flatnonzero(t[mask] < HOLD)
    tot = len(go) + len(to)
    hit = cnt = 0
    ctr, multi = {k: [0.0, 0] for k in CTR}, multi_chord_bars(chord)
    for q in np.flatnonzero(mask) if full else ():
        root, quality = chord[q][:2]
        if quality == 0:
            continue
        parts = {"melody": [int(g[q]) % 12] if g[q] < HOLD else [],
                 "bass": [int(gen[q, BASS]) % 12] if gen[q, BASS] < HOLD else [],
                 "harm": [c for c in range(12) if gen[q, HARM] >> c & 1]}
        for part, pcs in parts.items():
            if pcs:
                ok = sum((c - root) % 12 in CHORD_TONES[QUALITIES[quality]] for c in pcs)
                hit, cnt = hit + ok, cnt + len(pcs)
                r = ctr[f"ctr_{part}_{'multi' if multi[q] else 'single'}"]
                r[0], r[1] = r[0] + ok / len(pcs), r[1] + 1             # 式 33：和聲先取該格的平均
    gp = g[mask][go]
    return {"pitch": (int((d == 0).sum()), n), "rel": (int(np.bincount(d - d.min()).max()) if len(d) else 0, n),
            "onF": (2 * len(np.intersect1d(go, to)), tot), "onF1": (2 * match_within(go, to, 1), tot),
            "contour": contour(t[mask][to], gp), "contourH": contour(hum_seq, gp),
            "jump": seam_jumps(g, mask), "chord": (hit, cnt),
            **{k: tuple(v) for k, v in ctr.items()}}


def ci(row, songs, n_boot=1000):
    """一個指標的 95% 信賴區間（以歌為單位）。"""
    v = per_song(row, songs, sorted(set(songs)))
    if not v[:, 1].any():
        return [float("nan")] * 2
    s = v[np.random.default_rng(0).integers(len(v), size=(n_boot, len(v)))].sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return [float(q) for q in np.nanpercentile(s[:, 0] / s[:, 1], [2.5, 97.5])]


# ---------------------------------------------------------------- 主流程

def split_cond(text):
    cond, _, skip = text.partition("+skip")
    parse_cond(cond)
    if "+" in cond or (skip and not skip.isdigit()):
        raise ValueError(f"不認得的條件：{text}（例：free:0.5+skip2）")
    return cond, int(skip or 0)


class Sets:
    """依 (條件, K) 建 DataLoader；所有 K 共用同一批視窗與誤差。"""

    def __init__(self, args, theta):
        self.a, self.warp, self.theta = args, WarpParams.load(args.warp_fit), theta
        train = load_records("TRAIN")
        if args.set == "humtrans":
            self.recs, _ = exclude_songs(load_fine("TEST" if args.split == "test" else "VALID"), train)
        else:
            bank = train if args.split == "val" else load_records("TEST")       # 測試時誤差也要來自沒看過的人
            self.bank = ErrorBank(bank) if args.bank_p > 0 else None

    def __call__(self, text, K, chord_path):
        a = self.a
        cond, skip = split_cond(text)
        if a.set == "humtrans":
            if skip:
                sys.exit("HumTrans 沒有伴奏與長前後文，不支援 +skip")
            ds = HumTransFree(self.recs, K=K, cond=cond, mask_bars=a.mask_bars, warp=self.warp, limit=a.limit, seed=a.seed)
        else:
            ds = POP909FreeHum(a.split, root=a.data_root, mask_bars=a.mask_bars, theta=self.theta, sigma=a.sigma,
                               bank=self.bank, bank_p=a.bank_p, K=K, cond=cond, warp=self.warp, skip=skip, max_stretch=a.max_stretch,
                               limit=a.limit, seed=a.seed, acc_drop=float(a.no_acc), chord_path=chord_path, dataset=a.dataset)
        return torch.utils.data.DataLoader(ds, a.batch_size, num_workers=a.workers)


@torch.no_grad()
def run_model(model, loader, device, args, chord_on, hum_on):
    """-> (生成的 (T,4) list, 旋律 NLL)"""
    gen, out = torch.Generator(device).manual_seed(args.seed), []
    nll = n = 0
    for batch in loader:
        b = {k: v.to(device) for k, v in batch.items()}
        B = len(b["x"])
        on = lambda v: torch.full((B,), v, dtype=torch.bool, device=device)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            lg = model(b["x"], b["mask"], b["chord"], b["hum"], b["draft"], on(chord_on), on(hum_on), select=b["mask"])[MEL]
        tgt = b["target"][..., MEL][b["mask"]]
        nll += torch.nn.functional.cross_entropy(lg.float(), tgt, reduction="sum").item()
        n += len(tgt)
        out += list(infill(model, b, chord_on, hum_on, args.temperature, gen, args.rounds).cpu().numpy())
    return out, nll / max(n, 1)


def plot_summary(report, conds, names, path, title):
    plt = setup_plt()
    show = [m for m in METRICS if any(np.isfinite(report[c]["table"][n][m]["mean"]) for c in conds for n in names)]
    fig, axes = plt.subplots(2, 4, figsize=(max(15, 1.1 * len(conds) + 9), 8))
    colors = {RULE: "#888888", DP: "#c9a227"}
    pal = iter(plt.cm.tab10.colors)
    for ax, m in zip(axes.flat, METRICS):
        if m not in show:
            ax.axis("off")
            continue
        for i, name in enumerate(names):
            c = colors.setdefault(name, next(pal) if name not in colors else None)
            rows = [report[q]["table"][name][m] for q in conds]
            y = np.array([r["mean"] for r in rows])
            err = np.abs(np.array([r["ci95"] for r in rows]).T - y)
            ax.errorbar(np.arange(len(conds)) + 0.06 * (i - len(names) / 2), y, yerr=err, color=c, marker="o", ms=4,
                        lw=1.4, capsize=2, ls="--" if name in (RULE, DP) else "-", label=name)
        if m in ("jump", "chord"):
            ax.plot([report[q]["reference"][m] for q in conds], color="k", lw=1, ls=":", label="原曲")
        ax.set_xticks(range(len(conds)), conds, rotation=45, ha="right", fontsize=8)
        ax.set_title(LABEL[m], fontsize=10)
    axes.flat[0].legend(fontsize=7)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_diff(report, conds, models, path, title):
    plt = setup_plt()
    keys = ("pitch", "onF", "contour")
    fig, axes = plt.subplots(1, 3, figsize=(15, 1.6 + 0.32 * len(conds) * max(1, len(models)) ** 0.7))
    for ax, m in zip(axes, keys):
        for i, name in enumerate(models):
            d = [report[c]["minus_rule"][name][m] for c in conds]
            y = np.arange(len(conds)) + 0.18 * (i - (len(models) - 1) / 2)
            x = np.array([v["diff"] for v in d])
            ax.errorbar(x, y, xerr=np.abs(np.array([v["ci95"] for v in d]).T - x), fmt="o", ms=4, capsize=2, label=name)
        ax.axvline(0, color="k", lw=0.8)
        ax.set_yticks(range(len(conds)), conds, fontsize=8)
        ax.invert_yaxis()
        ax.set_title(f"{LABEL[m][:-1].strip()}：模型 − 規則法（{'< 0' if m == 'contour' else '> 0'} = 模型較好）", fontsize=9)
    axes[0].legend(fontsize=7)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def short_names(paths, cks):
    out = []
    for p, ck in zip(paths, cks):
        base = p.name if p.is_dir() else p.parent.name
        tag = f"{ck['version']} {ck['stage']}" if "stage" in ck else ("V5A1-B" if "_hmidi" in base else "V5A1")
        tag += f" s{ck['train_args']['seed']}" if "seed" in ck.get("train_args", {}) else ""
        while tag in out:
            tag += "'"
        out.append(tag)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoints", type=Path, nargs="*", help="不給模型時只評估規則法與節奏量化")
    p.add_argument("--names", nargs="+", help="圖表上的模型名稱，數量要和 checkpoint 相同")
    p.add_argument("--set", choices=["pop", "humtrans"], default="pop")
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--final-test", action="store_true", help="確認要看 TEST")
    p.add_argument("--conds", nargs="+", default=F1_CONDS)
    p.add_argument("--mask-bars", type=int, nargs="+", default=[2, 4])
    p.add_argument("--dataset", choices=DATASETS, default="pop909")
    p.add_argument("--rule-chord", choices=PATHS, default="token", help="規則法選 k* 時看哪種和弦；bar = 和 V5A2 的舊數字相同")
    p.add_argument("--max-stretch", type=float, default=0.0, help="同訓練的 --max-stretch；只影響 pop")
    p.add_argument("--sigma", type=float, default=1.0, help="參數化音高誤差強度；0 且 --bank-p 0 = 完美音高")
    p.add_argument("--bank-p", type=float, default=1.0, help="真人誤差移植的比例")
    p.add_argument("--theta", type=Path, help="不給就用第一個 checkpoint 存的 θ")
    p.add_argument("--warp-fit", type=Path)
    p.add_argument("--no-acc", action="store_true", help="POP909 也拿掉伴奏與和弦，只留旋律（和 HumTrans 的輸入一致）")
    p.add_argument("--nohum", action="store_true", help="加跑關掉哼唱的對照")
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--temperature", type=float, default=0.2, help="V5A2 在驗證集上選定的值")
    p.add_argument("--limit", type=int, help="最多幾個視窗（先試跑用）")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data-root", type=Path, help="不給就用 --dataset 的預設位置")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.split == "test" and not args.final_test:
        sys.exit("TEST 已經看過多次；確定是最後一次評估才加 --final-test")
    if args.split == "test":
        used = [c for c in args.checkpoints if (c if c.is_dir() else c.parent).joinpath("test.json").exists()]
        if used:
            sys.exit(f"這些 run 已經跑過 TEST，不再重跑：{', '.join(map(str, used))}")
    for c in args.conds:
        try:
            split_cond(c)
        except ValueError as e:
            sys.exit(str(e))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    loaded = [load_model(c, device) for c in args.checkpoints]
    if any(ck.get("front", "id") != "id" for _, ck in loaded):
        sys.exit("只支援 front = id 的 V5A1 checkpoint")
    names = args.names or short_names(args.checkpoints, [ck for _, ck in loaded])
    if len(names) != len(loaded):
        sys.exit("--names 的數量要和 checkpoint 相同")
    models = {n: m for n, (m, _) in zip(names, loaded)}
    path_of = {n: ck.get("chord_path", "bar") for n, (_, ck) in zip(names, loaded)}       # V5A1、V5A2 沒有這個欄位
    theta = load_theta(args.theta) if args.theta or not loaded else loaded[0][1]["theta"]
    sets, chord_on = Sets(args, theta), args.set == "pop" and not args.no_acc
    out = args.out or ROOT / "runs" / "eval_v5a3" / f"{args.set}_{args.split}"
    out.mkdir(parents=True, exist_ok=True)

    report, order = {}, None
    for cond in args.conds:
        need = {(1, args.rule_chord), (K_DP, args.rule_chord)} | {(m.hum_k, path_of[n]) for n, m in models.items()}
        loaders = {q: sets(cond, *q) for q in need}
        songs = loaders[1, args.rule_chord].dataset.songs_of()
        data = {K: [{k: v.numpy() for k, v in loaders[K, args.rule_chord].dataset[i].items()}
                    for i in range(len(songs))] for K in (1, K_DP)}
        gens, nll = {RULE: [], DP: []}, {}
        for s1, s4 in zip(data[1], data[K_DP]):
            L = int(s1["mask"].sum())
            for name, s, K in ((RULE, s1, 1), (DP, s4, K_DP)):
                h = s["hum"][:L * K]
                pitch, on = np.where(h[:, 1] > 0, h[:, 0], np.nan), h[:, 2] > 0
                mel = s["target"][:, MEL].copy()
                mel[s["mask"]] = (paste_tokens(pitch, on, int(s["k"])) if K == 1 else
                                  quantize_tokens(pitch, on, int(s["k"]), L, K))
                gens[name].append(mel)
        for name, m in models.items():
            loader = loaders[m.hum_k, path_of[name]]
            gens[name], on = run_model(m, loader, device, args, chord_on, True)
            nll[name] = {"mel_nll": on}
            if args.nohum:
                gens[f"{name}·無哼唱"], off = run_model(m, loader, device, args, chord_on, False)
                nll[name] |= {"mel_nll_nohum": off, "gain": off - on}
        rows = {}
        for name, gs in gens.items():
            sc = [score(g, s["target"] if g.ndim == 2 else s["target"][:, MEL], s["mask"], s["chord_ref"],
                        hum_sequence(q["hum"][:int(s["mask"].sum()) * K_DP])) for g, s, q in zip(gs, data[1], data[K_DP])]
            rows[name] = {k: np.array([x[k] for x in sc], float) for k in ALL}
        ref = [(seam_jumps(s["target"][:, MEL], s["mask"]),
                score(s["target"], s["target"], s["mask"], s["chord_ref"], np.zeros(0, int))) for s in data[1]]
        order = list(rows)
        report[cond] = {
            "windows": len(songs), "songs": len(set(songs)), "nll": nll,
            "table": {n: {k: {"mean": mean(v), "ci95": ci(v, songs)} for k, v in r.items()} for n, r in rows.items()},
            "reference": {"jump": mean(np.array([r[0] for r in ref], float)), 
                          **{k: mean(np.array([r[1][k] for r in ref], float)) for k in ("chord", *CTR)}},
            "minus_rule": {n: {k: diff_ci(rows[n][k], songs, rows[RULE][k], songs) for k in METRICS if k != "chord"}
                           for n in rows if n != RULE},
            "minus_dp": {n: {k: diff_ci(rows[n][k], songs, rows[DP][k], songs) for k in METRICS if k not in ("chord", "contourH")}
                         for n in rows if n not in (RULE, DP)},
            "minus_first": {n: {k: diff_ci(rows[n][k], songs, rows[names[0]][k], songs) for k in ALL} for n in names[1:]}}
        np.savez_compressed(out / f"windows_{cond.replace(':', '')}.npz", songs=np.array(songs),
                            **{f"{n}|{k}": v for n, r in rows.items() for k, v in r.items()})
        print(f"\n== {cond}：{len(songs)} 視窗、{len(set(songs))} 首")
        print(f"{'':16s}" + "".join(f"{k:>10s}" for k in METRICS) + f"{'mel NLL':>10s}")
        for n in rows:
            print(f"{n:16s}" + "".join(f"{report[cond]['table'][n][k]['mean']:10.3f}" for k in METRICS)
                  + (f"{nll[n]['mel_nll']:10.3f}" if n in nll else ""), flush=True)
        if models and np.isfinite(report[cond]["reference"]["chord"]):
            print("  和弦音比例（單和弦小節 / 多和弦小節）")
            for n, t in (*((n, {k: v["mean"] for k, v in report[cond]["table"][n].items()}) for n in models),
                         ("原曲", report[cond]["reference"])):
                print(f"    {n:24s}" + "   ".join(f"{s} {t[f'ctr_{s}_single']:.3f} / {t[f'ctr_{s}_multi']:.3f}"
                                                 for s in ("melody", "bass", "harm")))
        for n in names[1:]:
            d = report[cond]["minus_first"][n]
            print(f"  {n} − {names[0]}  " + "  ".join(
                f"{k} {d[k]['diff']:+.3f} [{d[k]['ci95'][0]:+.3f}, {d[k]['ci95'][1]:+.3f}]"
                for k in ("pitch", "onF", "ctr_bass_single", "ctr_bass_multi", "ctr_harm_single", "ctr_harm_multi") if d[k]["ci95"][0] == d[k]["ci95"][0]))
        for n in models:
            for key, base in (("minus_rule", RULE), ("minus_dp", DP)):
                d = report[cond][key][n]
                print(f"  {n} − {base}  " + "  ".join(
                    f"{k} {d[k]['diff']:+.3f} [{d[k]['ci95'][0]:+.3f}, {d[k]['ci95'][1]:+.3f}]" for k in ("pitch", "onF", "contour")))
        (out / "result.json").write_text(json.dumps(
            {"args": {k: str(v) for k, v in vars(args).items()}, "warp": sets.warp.dict(), "conds": report},
            indent=1, ensure_ascii=False))
    if args.split == "test":
        for n, c in zip(names, args.checkpoints):
            write_json(c if c.is_dir() else c.parent, "test.json", {"set": args.set, "args": {k: str(v) for k, v in vars(args).items()},
                       "conds": {q: {"table": report[q]["table"][n], "minus_dp": report[q]["minus_dp"][n]} for q in args.conds}})
    title = (f"{'POP909' if args.set == 'pop' else 'HumTrans 真人'} {args.split}，遮罩 {args.mask_bars} 小節，"
             f"{report[args.conds[0]]['windows']} 個視窗" + ("；變形參數為暫定值" if not args.warp_fit else ""))
    plot_summary(report, args.conds, order, out / "summary.png", title)
    if models:
        plot_diff(report, args.conds, list(models), out / "diff.png", title)
    print(f"\n結果寫在 {out}/（result.json、summary.png{'、diff.png' if models else ''}）")


if __name__ == "__main__":
    main()
