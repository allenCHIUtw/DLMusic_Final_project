"""【V5A3】評估時給和弦 vs 不給和弦（POP909，不重新訓練）。

不給和弦 = 模型的和弦條件關掉（chord_on = False），而且自動移調 k* 也看不到和弦；前後文的伴奏照常保留。
兩種情況用同一批視窗、同一份哼唱誤差、同一個抽樣種子；和弦音比例一律用原曲的逐格和弦評分。
指標定義同 src/eval_v5a3.py 與 src/eval_notef1_v5a3.py，哼唱誤差設定同 eval_v5a3 的預設（σ = 1、全部用真人誤差移植）。
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import dataloader.POPloader_v5a3 as P  # noqa: E402
from models.hum_chord_transformer_v5a3 import load_model  # noqa: E402
from src.eval_notef1_v5a3 import KEYS as F1_KEYS, notes  # noqa: E402
from src.eval_v5a3 import Sets, ci, hum_sequence, run_model, score  # noqa: E402
from src.eval_utils import diff_ci, mean  # noqa: E402

METRICS = ("pitch", "onF", "contour", "ctr_bass_single", "ctr_bass_multi", "ctr_harm_single", "ctr_harm_multi", *F1_KEYS)
_PACK = P.pack_hum


def pack_without_chord(*a):
    return _PACK(*a[:7], np.zeros_like(a[7]), *a[8:])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoints", type=Path, nargs="+")
    p.add_argument("--names", nargs="+", required=True)
    p.add_argument("--conds", nargs="+", default=["aligned", "free:0.5"])
    p.add_argument("--max-stretch", type=float, default=0.0)
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--limit", type=int)
    p.add_argument("--out", type=Path, default=ROOT / "runs" / "eval_v5a3" / "nochord_pop_val")
    a = p.parse_args()
    if len(a.names) != len(a.checkpoints):
        sys.exit("--names 的數量要和 checkpoint 相同")
    for k, v in dict(set="pop", split="val", data_root=None, dataset="pop909", mask_bars=[2, 4], sigma=1.0, bank_p=1.0,
                     no_acc=False, warp_fit=None, seed=0, batch_size=64, workers=2, rounds=10).items():
        setattr(a, k, v)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    loaded = {n: load_model(c, device) for n, c in zip(a.names, a.checkpoints)}
    sets = Sets(a, next(iter(loaded.values()))[1]["theta"])
    a.out.mkdir(parents=True, exist_ok=True)
    report = {}
    for cond in a.conds:
        for name, (m, ck) in loaded.items():
            rows = {}
            for tag, chord_on in (("chord", True), ("nochord", False)):
                P.pack_hum = _PACK if chord_on else pack_without_chord          # DataLoader 的 worker 由 fork 繼承
                loader = sets(cond, m.hum_k, ck.get("chord_path", "bar"))
                gens, _ = run_model(m, loader, device, a, chord_on, True)
                ds, songs = loader.dataset, loader.dataset.songs_of()
                sc = []
                for i, g in enumerate(gens):
                    s = {k: v.numpy() for k, v in ds[i].items()}
                    r = score(g, s["target"], s["mask"], s["chord_ref"], hum_sequence(s["hum"][:int(s["mask"].sum()) * m.hum_k]))
                    gen, ref = notes(g, s["mask"]), notes(s["target"], s["mask"])
                    r.update({k: (2 * len(gen[k] & ref[k]), len(gen[k]) + len(ref[k])) for k in F1_KEYS})
                    sc.append(r)
                rows[tag] = {k: np.array([r[k] for r in sc], float) for k in METRICS}
                np.savez_compressed(a.out / f"{name}_{cond.replace(':', '')}_{tag}.npz", songs=np.array(songs), **rows[tag])
            report.setdefault(cond, {})[name] = {
                **{t: {k: {"mean": mean(v), "ci95": ci(v, songs)} for k, v in r.items()} for t, r in rows.items()},
                "nochord_minus_chord": {k: diff_ci(rows["nochord"][k], songs, rows["chord"][k], songs) for k in METRICS}}
            print(f"{cond:9s} {name:9s} " + "  ".join(
                f"{k} {report[cond][name]['chord'][k]['mean']:.3f}→{report[cond][name]['nochord'][k]['mean']:.3f}" for k in METRICS),
                  f"({len(songs)} 視窗)", flush=True)
            (a.out / "result.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(a).items()}, "conds": report}, indent=1))


if __name__ == "__main__":
    main()
