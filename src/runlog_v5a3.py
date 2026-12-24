"""【V5A3】Run 紀錄（規格第 4 節，式 34）。每個 run 的資料夾裡：

    config.json     解析後的全部參數、arch、哪些子開關是明寫覆蓋的、資料集、切分雜湊、和弦性質表
    env.json        git commit、工作目錄是否乾淨、程式檔雜湊、torch／CUDA／GPU、開始時間（續跑時另存 env_resume*.json）
    diff.patch      工作目錄不乾淨時才有
    metrics.csv     每個 epoch 一列；沒有量的欄位留空
    val_final.json  訓練結束後，最佳權重在整個驗證集的指標

metrics.csv 每個 epoch 都由 history 重寫整份，所以中斷續跑不會出現重複列。
"""
import csv
import hashlib
import json
import math
import subprocess
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
STREAMS = {"mel": "melody", "bass": "bass", "harm": "harm", "vel": "vel"}
CTR = [f"ctr_{s}_{b}" for s in ("melody", "bass", "harm") for b in ("single", "multi")]
GEN = {"val_pitch_acc": "pitch", "val_onset_f1": "onF", "val_onset_f1_tol1": "onF1", "val_d_contour": "contour",
       "val_seam_jump": "jump", **{f"val_{c}": c for c in CTR}}
COLUMNS = ["epoch", "step", "wall_sec", "lr", "lambda_style",
           "train_ce", *(f"train_ce_{s}" for s in STREAMS.values()), "train_style",
           "val_nll", *(f"val_nll_{s}" for s in STREAMS.values()), *(f"val_nll_m{m}" for m in range(1, 9)),
           *GEN, "val_gain_hum", "tanh_alpha_mean", "w_timebias", "g_t_mean",
           "val_nll_free", "val_nll_aligned", "real_gain_hum"]          # 這一列是規格之外多記的


def _git(*a):
    try:
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, timeout=30, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None


def _dump(path, obj):
    path.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=str), encoding="utf-8")


def start(run, config, resume=False):
    """訓練開始時寫 config.json 與 env.json。"""
    commit, diff = _git("rev-parse", "HEAD"), _git("diff", "HEAD")
    code = sorted(p for d in ("dataloader", "models", "src") for p in (ROOT / d).glob("*_v5a3.py"))
    env = {"start": time.strftime("%Y-%m-%d %H:%M:%S"), "git_commit": commit and commit.strip(),
           "git_clean": None if diff is None else not _git("status", "--porcelain").strip(),
           "seed": config["args"]["seed"], "torch": torch.__version__, "cuda": torch.version.cuda,
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           # 還沒 commit 的新檔不會出現在 git diff，所以另外記雜湊
           "code_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in code}}
    if resume and (run / "env.json").exists():
        _dump(run / f"env_resume{len(list(run.glob('env_resume*.json'))) + 1}.json", env)
        return
    _dump(run / "config.json", config)
    _dump(run / "env.json", env)
    if diff:
        (run / "diff.patch").write_text(diff, encoding="utf-8")


def row(h):
    """history 的一筆 -> metrics.csv 的一列。"""
    val, gen = h["val"], h.get("gen") or {}
    r = {"epoch": h["epoch"], "step": h["step"], "wall_sec": h["sec"], "lr": h["lr"], "lambda_style": h["lambda_style"],
         "train_ce": h["train_ce"], "train_style": h["train_style"], "val_nll": val["ce"],
         **{f"train_ce_{n}": v for n, v in zip(STREAMS.values(), h["train_parts"])},
         **{f"val_nll_{n}": val[s] for s, n in STREAMS.items()},
         **{f"val_nll_m{m}": v for m, v in val["by_m"].items()},
         **{c: gen.get(k) for c, k in GEN.items()},
         "val_gain_hum": h["gain"], "tanh_alpha_mean": h["tanh_alpha"], "g_t_mean": val.get("g"),
         "w_timebias": sum(h["w"]) / len(h["w"]) if h["w"] else None,
         "val_nll_free": h["val_free"]["ce"], "val_nll_aligned": h["val_aligned"]["ce"],
         "real_gain_hum": h["real"]["gain"] if h["real"] else None}
    return {k: (f"{v:.6g}" if math.isfinite(v) else None) if isinstance(v, float) else v for k, v in r.items()}


def write_metrics(run, history):
    tmp = run / "metrics.csv.tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, COLUMNS)
        w.writeheader()
        w.writerows(row(h) for h in history)
    tmp.replace(run / "metrics.csv")


def write_json(run, name, obj):
    _dump(run / name, obj)
