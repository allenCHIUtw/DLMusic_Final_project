"""驗證流程圖中的三個假設，需要 Ⓐ/Ⓑ/Ⓒ 三個 checkpoint，Ⓓ 可選。

    python src/validate.py runs/none_s0 runs/abs_s0 runs/rel_s0                 # v1：H1、H3
    python src/validate.py runs/none_s0 runs/v2_{abs,rel,shuffle}_s0             # v2：Ⓐ 就是凍結的底模
    python src/validate.py runs/{none,abs,rel}_s0_hold2-6-11                    # 加上 H2

H1  ΔNLL = NLL_A − NLL_B/C > 0                  和弦有幫助
    ΔNLL = NLL_D − NLL_B/C > 0                  有用的是和弦內容，不只是多出來的參數（需要 Ⓓ）
H2  Δ = NLL(留出的調) − NLL(看過的調)，Ⓒ < Ⓑ     相對編碼較能泛化到新調
H3  前後文不同調的視窗上，比較接縫 NLL、和弦音命中率、接縫跳進

所有信賴區間都是以「歌」為單位重抽的 95% bootstrap，因為同一首歌的視窗並不獨立。
調參階段用 --split val，最後報告的數字用 --split test。
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataloader.POPloader import (DATA_ROOT, HOLD, QUALITIES, STEPS_PER_BAR,
                                  STEPS_PER_BEAT, make_loader)
from Models.adapter import load_model
from Models.simple_transformer import infilling_loss

NAMES = {"none": "A none", "abs": "B abs", "rel": "C rel", "shuffle": "D shuffle"}
CHORD_TONES = {
    "maj": (0, 4, 7), "min": (0, 3, 7), "dim": (0, 3, 6), "aug": (0, 4, 8),
    "sus2": (0, 2, 7), "sus4": (0, 5, 7), "7": (0, 4, 7, 10), "maj7": (0, 4, 7, 11),
    "min7": (0, 3, 7, 10), "sus4(b7)": (0, 5, 7, 10), "maj6": (0, 4, 7, 9),
    "min6": (0, 3, 7, 9), "hdim7": (0, 3, 6, 10), "dim7": (0, 3, 6, 9), "minmaj7": (0, 3, 7, 11)}


@torch.no_grad()
def evaluate_nll(model, loader, device):
    """遮罩區每個 token 的平均 NLL（nats），train.py 每個 epoch 使用。"""
    model.eval()
    total = count = 0
    for batch in loader:
        x, target, mask, chord = (batch[k].to(device) for k in ("x", "target", "mask", "chord"))
        n = mask.sum().item()
        total += infilling_loss(model(x, mask, chord), target, mask).item() * n
        count += n
    return total / count


# ---------------------------------------------------------------- 單一視窗的指標

def chord_hits(seq, mask, chord):
    """遮罩區起音中屬於該小節和弦音的數量，(命中, 總數)。無和弦的小節不計。"""
    hits = n = 0
    for t in np.flatnonzero(mask & (seq < HOLD)):
        root, quality = chord[t // STEPS_PER_BAR][:2]
        if quality != 0:
            hits += (seq[t] - root) % 12 in CHORD_TONES[QUALITIES[quality]]
            n += 1
    return hits, n


def seam_jumps(seq, mask):
    """左右接縫兩側最近起音的音程差（半音），(總和, 接縫數)。"""
    onset = seq < HOLD
    inside = np.flatnonzero(onset & mask)
    start, end = np.flatnonzero(mask)[[0, -1]]
    before, after = np.flatnonzero(onset[:start]), np.flatnonzero(onset[end + 1:]) + end + 1
    pairs = []
    if len(inside):
        if len(before):
            pairs.append((before[-1], inside[0]))
        if len(after):
            pairs.append((inside[-1], after[0]))
    return sum(abs(int(seq[i]) - int(seq[j])) for i, j in pairs), len(pairs)


@torch.no_grad()
def evaluate(model, loader, device, seed=0):
    """每個視窗的 (分子, 分母)，回傳 {指標: (N, 2) array}。

    nll        遮罩區所有 token
    pitch_nll  遮罩區中真值為起音的 token（不被 HOLD/REST 稀釋）
    seam_nll   遮罩區的第一拍與最後一拍
    chord_hit / jump        生成結果的和弦音命中率／接縫跳進；gt_* 為原曲的參考值
    """
    model.eval()
    gen = torch.Generator(device).manual_seed(seed)
    rows = {k: [] for k in ("nll", "pitch_nll", "seam_nll", "chord_hit", "gt_chord_hit", "jump", "gt_jump")}
    for batch in loader:
        x, target, mask, chord = (batch[k].to(device) for k in ("x", "target", "mask", "chord"))
        logits = model(x, mask, chord).float()
        nll = F.cross_entropy(logits.transpose(1, 2), target, reduction="none")

        pos = mask.cumsum(1)
        length = mask.sum(1, keepdim=True)
        seam = mask & ((pos <= STEPS_PER_BEAT) | (pos > length - STEPS_PER_BEAT))
        for key, sel in (("nll", mask), ("pitch_nll", mask & (target < HOLD)), ("seam_nll", seam)):
            rows[key] += torch.stack([(nll * sel).sum(1), sel.sum(1)], 1).tolist()

        # 依 p(x_t | x_C, c_M) 一次抽樣整個遮罩區
        draw = torch.multinomial(logits.softmax(-1).flatten(0, 1), 1, generator=gen).view_as(x)
        filled = torch.where(mask, draw, target).cpu().numpy()
        for seq, gt, m, c in zip(filled, target.cpu().numpy(), mask.cpu().numpy(), chord.cpu().numpy()):
            rows["chord_hit"].append(chord_hits(seq, m, c))
            rows["gt_chord_hit"].append(chord_hits(gt, m, c))
            rows["jump"].append(seam_jumps(seq, m))
            rows["gt_jump"].append(seam_jumps(gt, m))
    return {k: np.array(v, float) for k, v in rows.items()}


# ---------------------------------------------------------------- 統計

def mean(row):
    num, den = row.sum(0)
    return float(num / den) if den else float("nan")


def per_song(row, songs, ids):
    """把視窗加總成 (歌數, 2)；ids 決定歌的順序。"""
    out, index = np.zeros((len(ids), 2)), {s: i for i, s in enumerate(ids)}
    np.add.at(out, [index[s] for s in songs], row)
    return out


def diff_ci(a, songs_a, b, songs_b, extra=None, n_boot=2000):
    """mean(a) − mean(b) 的點估計與 95% CI，以歌為單位重抽。

    extra=(a2, b2) 時計算 [mean(a)−mean(b)] − [mean(a2)−mean(b2)]。
    """
    ids = sorted(set(songs_a) | set(songs_b))
    terms = [(1, per_song(a, songs_a, ids)), (-1, per_song(b, songs_b, ids))]
    if extra:
        terms += [(-1, per_song(extra[0], songs_a, ids)), (1, per_song(extra[1], songs_b, ids))]
    draws = np.random.default_rng(0).integers(len(ids), size=(n_boot, len(ids)))

    def stat(pick):     # pick (..., n_songs) -> (...)
        total = 0.0
        for sign, v in terms:
            s = v[pick].sum(-2)
            total = total + sign * s[..., 0] / s[..., 1]
        return total

    with np.errstate(invalid="ignore", divide="ignore"):
        lo, hi = np.nanpercentile(stat(draws), [2.5, 97.5])
        return {"diff": float(stat(np.arange(len(ids)))), "ci95": [float(lo), float(hi)]}


def show(label, d):
    lo, hi = d["ci95"]
    print(f"  {label:<34s} {d['diff']:+.4f}  [{lo:+.4f}, {hi:+.4f}]")
    return d


# ---------------------------------------------------------------- 主程式

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoints", type=Path, nargs="+", help="none、abs、rel（可再加 shuffle）的 run 資料夾或 .pt，順序不拘")
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--data-root", type=Path, default=DATA_ROOT)
    p.add_argument("--out", type=Path, help="結果 JSON，預設存在第一個 checkpoint 旁邊")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    models, holdouts, kinds, bases = {}, set(), {}, set()
    for path in args.checkpoints:
        model, ck = load_model(path, device)
        cond = ck["model_args"]["cond"]
        if cond in models:
            sys.exit(f"{cond} 給了兩次")
        models[cond] = model
        holdouts.add(tuple(ck["holdout_keys"]))
        kinds[cond] = "v2" if ck["model_args"].get("adapter") else "v1"
        if ck["model_args"].get("adapter"):
            bases.add(ck["model_args"]["base"])
    if not {"none", "abs", "rel"} <= set(models):
        sys.exit(f"需要 none、abs、rel 各一個（shuffle 可選），收到的是 {sorted(models)}")
    if len(set(v for c, v in kinds.items() if c != "none")) > 1:
        print("⚠️ 同時混用 v1 和 v2 的模型，比較時請注意兩者架構不同")
    if len(bases) > 1:
        print(f"⚠️ v2 adapter 用了不同的底模：{sorted(bases)}")
    if len(holdouts) > 1:
        sys.exit(f"三個模型的 --holdout-keys 必須相同，收到的是 {sorted(holdouts)}")
    holdout = list(holdouts.pop())
    conds = [c for c in NAMES if c in models]
    report = {"split": args.split, "holdout_keys": holdout}

    def run(title, **kw):
        """在一組視窗上評估三個模型；沒有視窗時回傳 None。"""
        loader = make_loader(args.split, args.batch_size, args.workers, root=args.data_root,
                             holdout_keys=holdout, **kw)
        songs = [item[0] for item in loader.dataset.items]
        print(f"\n== {title}：{len(songs)} 個視窗，{len(set(songs))} 首歌")
        if not songs:
            print("  沒有符合的視窗，略過")
            return None
        if len(set(songs)) < 10:
            print("  注意：歌曲太少，下面的信賴區間不可信")
        res = {c: evaluate(models[c], loader, device) for c in conds}
        print(f"  {'':10s}{'NLL':>9s}{'pitchNLL':>10s}{'seamNLL':>9s}{'chordHit':>10s}{'jump':>8s}")
        table = {}
        for c in conds:
            table[c] = {k: mean(v) for k, v in res[c].items()}
            r = table[c]
            print(f"  {NAMES[c]:10s}{r['nll']:9.4f}{r['pitch_nll']:10.4f}{r['seam_nll']:9.4f}"
                  f"{r['chord_hit']:10.3f}{r['jump']:8.2f}")
        print(f"  {'原曲':8s}{'':28s}{r['gt_chord_hit']:10.3f}{r['gt_jump']:8.2f}")
        report[title] = {"windows": len(songs), "songs": len(set(songs)), "table": table}
        return res, songs

    print("差值後方的 [ ] 為 95% CI；不含 0 才算有證據")

    base = run("H1 和弦是否有幫助")
    if base:
        res, songs = base
        report["H1"] = {f"A-{c}": show(f"dNLL = A - {NAMES[c]}（>0 支持 H1）",
                                       diff_ci(res["none"]["nll"], songs, res[c]["nll"], songs))
                        for c in ("abs", "rel")}
        if "shuffle" in models:
            for c in ("abs", "rel"):
                report["H1"][f"D-{c}"] = show(f"dNLL = D - {NAMES[c]}（>0：和弦內容有用）",
                                              diff_ci(res["shuffle"]["nll"], songs, res[c]["nll"], songs))

    if holdout:
        unseen = run(f"H2 留出的調 {holdout}", keys="unseen")
        if base and unseen:
            (seen_r, seen_s), (un_r, un_s) = base, unseen
            report["H2"] = {c: show(f"{NAMES[c]} 退化 = 留出 - 看過",
                                    diff_ci(un_r[c]["nll"], un_s, seen_r[c]["nll"], seen_s)) for c in conds}
            report["H2"]["abs-rel"] = show(
                "B 退化 - C 退化（>0 支持 H2）",
                diff_ci(un_r["abs"]["nll"], un_s, seen_r["abs"]["nll"], seen_s,
                        extra=(un_r["rel"]["nll"], seen_r["rel"]["nll"])))
    else:
        print("\n== H2：這組模型沒有留出調，略過（訓練時加 --holdout-keys）")

    cross = run("H3 跨調接縫", cross_key=True)
    if cross:
        res, songs = cross
        report["H3"] = {}
        for c in ("none", "abs"):
            report["H3"][f"seam_nll {c}-rel"] = show(
                f"seamNLL: {NAMES[c]} - C（>0 支持 H3）",
                diff_ci(res[c]["seam_nll"], songs, res["rel"]["seam_nll"], songs))
            report["H3"][f"chord_hit rel-{c}"] = show(
                f"chordHit: C - {NAMES[c]}（>0 支持 H3）",
                diff_ci(res["rel"]["chord_hit"], songs, res[c]["chord_hit"], songs))

    first = args.checkpoints[0]
    out = args.out or (first if first.is_dir() else first.parent) / f"validation_{args.split}.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\n結果存到 {out}")


if __name__ == "__main__":
    main()
