"""【V5A3】Note F1／Melody note F1／Accompaniment note F1，在哼唱走音強度 σ = 0 與 0.5 下各生成一次。

比較範圍（只算遮罩區）
    note           所有聲部的音合併，不分音軌
    melody         只看 MELODY
    accompaniment  MELODY 以外（低音＋和聲）合併

怎樣算同一個音（不看音長、不看力度）
    melody                起音在同一個 16 分格，音高完全相同（含八度）
    accompaniment、note   起音在同一格、音級相同（和聲 token 沒有八度，只能比音級）；同一格同音級只算一次

F1 = 2·TP / (生成音數 + 原曲音數)，全部視窗加總後再相除；95% 信賴區間以歌為單位 bootstrap。
哼唱音高只用參數化誤差（--bank-p 0），σ 才是唯一的誤差來源。

    python src/eval_notef1_v5a3.py runs/<a> runs/<b> --names a b --max-stretch 1.25
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataloader.POPloader_v5a3 import BASS, HARM, HOLD, MEL  # noqa: E402
from models.hum_chord_transformer_v5a3 import load_model  # noqa: E402
from src.eval_v5a3 import Sets, ci, run_model  # noqa: E402
from src.eval_utils import mean  # noqa: E402

KEYS = ("note", "melody", "accompaniment")


def notes(tok, mask):
    """(T, 4) -> {範圍: 音的集合}。"""
    mel, low, harm = set(), set(), set()
    for t in np.flatnonzero(mask):
        if tok[t, MEL] < HOLD:
            mel.add((t, int(tok[t, MEL])))
        if tok[t, BASS] < HOLD:
            low.add((t, int(tok[t, BASS]) % 12))
        harm |= {(t, c) for c in range(12) if tok[t, HARM] >> c & 1}
    acc = low | harm
    return {"note": acc | {(t, p % 12) for t, p in mel}, "melody": mel, "accompaniment": acc}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoints", type=Path, nargs="+")
    p.add_argument("--names", nargs="+", required=True)
    p.add_argument("--sigmas", type=float, nargs="+", default=[0.0, 0.5])
    p.add_argument("--conds", nargs="+", default=["aligned", "free:0.5"])
    p.add_argument("--max-stretch", type=float, default=0.0)
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--limit", type=int)
    p.add_argument("--out", type=Path, default=ROOT / "runs" / "eval_v5a3" / "notef1_pop_val")
    a = p.parse_args()
    if len(a.names) != len(a.checkpoints):
        sys.exit("--names 的數量要和 checkpoint 相同")
    for k, v in dict(set="pop", split="val", data_root=None, dataset="pop909", mask_bars=[2, 4], bank_p=0.0, no_acc=False,
                     warp_fit=None, seed=0, batch_size=64, workers=2, rounds=10).items():
        setattr(a, k, v)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    loaded = {n: load_model(c, device) for n, c in zip(a.names, a.checkpoints)}
    theta = next(iter(loaded.values()))[1]["theta"]
    a.out.mkdir(parents=True, exist_ok=True)
    report = {}
    for sigma in a.sigmas:
        a.sigma = sigma
        sets = Sets(a, theta)
        for cond in a.conds:
            for name, (m, ck) in loaded.items():
                loader = sets(cond, m.hum_k, ck.get("chord_path", "bar"))
                gens, _ = run_model(m, loader, device, a, True, True)
                ds, songs = loader.dataset, loader.dataset.songs_of()
                rows = {k: [] for k in KEYS}
                for i, g in enumerate(gens):
                    s = ds[i]
                    mask = s["mask"].numpy()
                    gen, ref = notes(g, mask), notes(s["target"].numpy(), mask)
                    for k in KEYS:
                        rows[k].append((2 * len(gen[k] & ref[k]), len(gen[k]) + len(ref[k])))
                rows = {k: np.array(v, float) for k, v in rows.items()}
                r = {k: {"mean": mean(v), "ci95": ci(v, songs)} for k, v in rows.items()}
                report.setdefault(cond, {}).setdefault(name, {})[f"{sigma:g}"] = r
                np.savez_compressed(a.out / f"{name}_{cond.replace(':', '')}_s{sigma:g}.npz", songs=np.array(songs), **rows)
                print(f"σ={sigma:g} {cond:9s} {name:10s}" + "".join(f"  {k} {r[k]['mean']:.4f}" for k in KEYS)
                      + f"  ({len(songs)} 視窗)", flush=True)
                (a.out / "result.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(a).items()}, "conds": report}, indent=1))


if __name__ == "__main__":
    main()
