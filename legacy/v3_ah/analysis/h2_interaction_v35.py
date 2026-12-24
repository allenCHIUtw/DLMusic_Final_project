"""v3_AH 圖 (D)、式 (15)：H2 的 2×2（和弦編碼 × 有無 MIDI 增強）交互作用。

    Δ_int = (NLL_abs − NLL_rel)_無增強 − (NLL_abs − NLL_rel)_有增強

四個模型用同一組 --holdout-keys 訓練；有增強的兩個依圖 (D) 用 --aug-into-holdout（留出的調會被移調「生出來」）。
在 POP909 test（或 val）的「留出調」視窗上算，不做增強；四個模型評的是同一批視窗，所以以歌為單位成對 bootstrap。
Δ_int > 0：增強縮小了絕對編碼相對於相對編碼的劣勢（增強補平了兩種編碼的差距）。
另外也列出「看過的調」上的同一個量當對照，以及每格的 NLL。

    python analysis/h2_interaction_v35.py \\
        --rel     runs/v35_rel_lam0.5_bank0.5_real0.5_s0_thfit_hold2-6-11 \\
        --abs     runs/v35_abs_lam0.5_bank0.5_real0.5_s0_thfit_hold2-6-11 \\
        --rel-aug runs/v35_rel_lam0.5_bank0.5_real0.5_s0_aug_thfit_hold2-6-11_into \\
        --abs-aug runs/v35_abs_lam0.5_bank0.5_real0.5_s0_aug_thfit_hold2-6-11_into \\
        --fit runs/hum_fit_v3/fit.json --split test
"""
import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataloader.POPloader_v3 import DATA_ROOT, make_loader  # noqa: E402
from models.hum_chord_transformer_v3 import load_model  # noqa: E402
from src.eval_utils import diff_ci, mean  # noqa: E402
from src.validate_v3 import nll_rows, show, songs_of  # noqa: E402

CELLS = ("abs", "rel", "abs_aug", "rel_aug")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in CELLS:
        p.add_argument("--" + k.replace("_", "-"), type=Path, required=True)
    p.add_argument("--fit", type=Path, help="fit.json（哼唱 σ 用 σ*；沒給用 1）")
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--conds", nargs="+", default=["chord", "both"])
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--data-root", type=Path, default=DATA_ROOT)
    p.add_argument("--out", type=Path, help="預設存在 --rel-aug 旁邊")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    models, cks = {}, {}
    for k in CELLS:
        models[k], cks[k] = load_model(getattr(args, k), device)
    holds = {k: sorted(ck["holdout_keys"]) for k, ck in cks.items()}
    hold = holds["rel"]
    if not hold or any(h != hold for h in holds.values()):
        sys.exit(f"四個模型的 --holdout-keys 要相同且非空：{holds}")
    for k in CELLS:
        has_aug = bool(cks[k].get("aug"))
        if has_aug != k.endswith("_aug"):
            sys.exit(f"--{k.replace('_', '-')} 的 checkpoint {'有' if has_aug else '沒有'}增強，放錯格了")
    into = {k: cks[k]["aug"]["into_holdout"] for k in ("abs_aug", "rel_aug")}
    if len(set(into.values())) > 1:
        sys.exit(f"兩個增強模型的 --aug-into-holdout 不一致：{into}")
    sigma = json.loads(args.fit.read_text(encoding="utf-8"))["sigma_star"] if args.fit else 1.0
    theta = cks["rel"]["theta"]

    def loader(**kw):
        return make_loader(args.split, batch_size=args.batch_size, num_workers=args.workers, root=args.data_root,
                           theta=theta, sigma=sigma, holdout_keys=hold, **kw)

    sets = {"unseen": loader(keys="unseen"), "seen": loader()}
    songs = {s: songs_of(ld) for s, ld in sets.items()}
    print(f"split {args.split}，留出調 {hold}，哼唱 σ = {sigma:.2f}；增強進留出調：{next(iter(into.values()))}")
    for s in sets:
        print(f"  {s:6s}：{len(songs[s])} 個視窗，{len(set(songs[s]))} 首歌")
    if len(set(songs["unseen"])) < 10:
        print("  注意：留出調的歌曲太少，信賴區間不可信")

    report = {"split": args.split, "holdout_keys": hold, "sigma": sigma, "into_holdout": into["rel_aug"],
              "models": {k: str(getattr(args, k)) for k in CELLS}, "cells": {}, "delta_int": {}}
    for cond in args.conds:
        print(f"\n== 條件 {cond}")
        for s, ld in sets.items():
            r = {k: nll_rows(models[k], ld, device, cond)["nll"] for k in CELLS}
            sg = songs[s]
            cells = {k: mean(v) for k, v in r.items()}
            report["cells"][f"{cond}:{s}"] = cells
            print(f"  [{s}] NLL  " + "  ".join(f"{k} {v:.4f}" for k, v in cells.items()))
            report["delta_int"][f"{cond}:{s}:gap_noaug"] = show(
                f"[{s}] abs − rel（無增強）", diff_ci(r["abs"], sg, r["rel"], sg))
            report["delta_int"][f"{cond}:{s}:gap_aug"] = show(
                f"[{s}] abs − rel（有增強）", diff_ci(r["abs_aug"], sg, r["rel_aug"], sg))
            # 式 (15)：交互作用 Δ_int = (NLL_abs - NLL_rel)_無增強 - (NLL_abs - NLL_rel)_有增強
            report["delta_int"][f"{cond}:{s}"] = show(
                f"[{s}] Δ_int（>0：增強縮小 abs 的劣勢）",
                diff_ci(r["abs"], sg, r["rel"], sg, extra=(r["abs_aug"], r["rel_aug"])))

    out = args.out or Path(args.rel_aug) / f"h2_interaction_{args.split}.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n寫入 {out}")


if __name__ == "__main__":
    main()
