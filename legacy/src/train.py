"""訓練一個條件（Ⓐ none / Ⓑ abs / Ⓒ rel / Ⓓ shuffle）。

v1：和弦嵌入直接加在輸入層，整個模型一起訓練
    python src/train.py --cond none
    python src/train.py --cond abs
    python src/train.py --cond rel

v2：凍結 Ⓐ，只訓練和弦 cross-attention adapter（Models/adapter.py），輸出在 runs/v2_<cond>_s<seed>/
    python src/train.py --cond abs     --base runs/none_s0
    python src/train.py --cond rel     --base runs/none_s0
    python src/train.py --cond shuffle --base runs/none_s0      # Ⓓ 對照組，只有 v2 有

H2 另外訓練一組，留出部分調號（0=C, 1=Db, ..., 11=B；小調算關係大調）：
    python src/train.py --cond abs --holdout-keys 2 6 11

輸出在 runs/<名稱>/：best.pt（val NLL 最低）、last.pt（供 --resume 續跑）、TensorBoard log。
"""
import argparse
import math
import sys
import time
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataloader.POPloader import DATA_ROOT, make_loader, save_atomic
from Models.adapter import ADAPTER_CONDS, ChordAdapterModel, base_ref, load_adapter_state, load_base
from Models.simple_transformer import SimpleTransformer, infilling_loss
from src.validate import evaluate_nll


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cond", choices=["none", "abs", "rel", "shuffle"], required=True)
    p.add_argument("--base", type=Path, help="v2：凍結的 Ⓐ（run 資料夾或 .pt）；給了就只訓練 adapter")
    p.add_argument("--holdout-keys", type=int, nargs="*", default=[], help="H2：訓練時留出的調號 0–11")
    p.add_argument("--seed", type=int, default=0, help="模型初始化與訓練順序（不影響資料切分）")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--patience", type=int, default=8, help="val NLL 連續幾個 epoch 沒進步就停")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup", type=int, default=500, help="線性 warmup 的 step 數")
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--dim", type=int, default=384)
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--heads", type=int, default=6)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--data-root", type=Path, default=DATA_ROOT)
    p.add_argument("--out", type=Path, default=ROOT / "runs")
    p.add_argument("--resume", action="store_true", help="從 last.pt 續跑")
    return p.parse_args()


def main():
    args = parse_args()
    args.holdout_keys = sorted(set(args.holdout_keys))
    if args.base is not None and args.cond not in ADAPTER_CONDS:
        sys.exit(f"--base 只能搭配 {ADAPTER_CONDS}")
    if args.base is None and args.cond == "shuffle":
        sys.exit("Ⓓ shuffle 只有 v2，請加 --base")
    name = f"{'v2_' if args.base else ''}{args.cond}_s{args.seed}"
    if args.holdout_keys:
        name += "_hold" + "-".join(map(str, args.holdout_keys))
    run = args.out / name
    if run.exists() and not args.resume:
        sys.exit(f"{run} 已存在；續跑請加 --resume，重訓請先移走它")
    run.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    kw = dict(batch_size=args.batch_size, num_workers=args.workers,
              root=args.data_root, holdout_keys=args.holdout_keys)
    train_loader, val_loader = make_loader("train", **kw), make_loader("val", **kw)
    print(f"{name} on {device}: train {len(train_loader.dataset)}, val {len(val_loader.dataset)} windows")

    if args.base:
        base, base_ck = load_base(args.base, device)
        if sorted(base_ck["holdout_keys"]) != args.holdout_keys:
            sys.exit(f"底模的 --holdout-keys {base_ck['holdout_keys']} 和這次 {args.holdout_keys} 不同")
        model = ChordAdapterModel(base, args.cond, args.dropout).to(device)
        model_args = {"adapter": True, "cond": args.cond, "dropout": args.dropout,
                      "base": base_ref(args.base), "base_epoch": base_ck["epoch"]}
        print(f"底模 {model_args['base']}（epoch {base_ck['epoch']}，val NLL {base_ck['val_nll']:.4f}）凍結")
        state_dict = model.adapter_state_dict
        load_state = lambda sd: load_adapter_state(model, sd)
    else:
        model_args = {k: getattr(args, k) for k in ("cond", "dim", "layers", "heads", "dropout")}
        model = SimpleTransformer(**model_args).to(device)
        state_dict, load_state = model.state_dict, model.load_state_dict
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"可訓練參數 {sum(p.numel() for p in params) / 1e6:.2f}M")
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    total = args.epochs * len(train_loader)
    warmup = min(args.warmup, total // 10 + 1)

    def lr_scale(step):     # 線性 warmup 後 cosine 降到 0
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_scale)
    state = {"epoch": 0, "best": float("inf"), "bad": 0}
    if args.resume and (run / "last.pt").exists():
        ck = torch.load(run / "last.pt", map_location=device, weights_only=True)
        load_state(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        state = ck["state"]
        print(f"從 epoch {state['epoch']} 續跑，目前最佳 val NLL {state['best']:.4f}")

    writer = SummaryWriter(run)
    while state["epoch"] < args.epochs and state["bad"] < args.patience:
        model.train()
        t0, running = time.time(), 0.0
        for batch in train_loader:
            x, target, mask, chord = (batch[k].to(device, non_blocking=True)
                                      for k in ("x", "target", "mask", "chord"))
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                loss = infilling_loss(model(x, mask, chord), target, mask)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            running += loss.item()

        train_nll, val_nll = running / len(train_loader), evaluate_nll(model, val_loader, device)
        state["epoch"] += 1
        epoch = state["epoch"]
        better = val_nll < state["best"]
        state["best"], state["bad"] = (val_nll, 0) if better else (state["best"], state["bad"] + 1)
        if better:
            save_atomic({"model": state_dict(), "model_args": model_args, "epoch": epoch,
                  "val_nll": val_nll, "holdout_keys": args.holdout_keys}, run / "best.pt")
        save_atomic({"model": state_dict(), "opt": opt.state_dict(),
              "sched": sched.state_dict(), "state": state}, run / "last.pt")

        writer.add_scalars("nll", {"train": train_nll, "val": val_nll}, epoch)
        writer.add_scalar("lr", sched.get_last_lr()[0], epoch)
        print(f"epoch {epoch:3d}  train {train_nll:.4f}  val {val_nll:.4f}"
              f"{' *' if better else '  '} {time.time() - t0:.0f}s", flush=True)
    writer.close()
    print(f"完成，最佳 val NLL {state['best']:.4f} -> {run / 'best.pt'}")


if __name__ == "__main__":
    main()
