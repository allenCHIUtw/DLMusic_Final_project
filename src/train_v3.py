"""v3 訓練：哼唱＋和弦條件式 MIDI 補全 + 時頻風格 loss（圖 hum_chord_infilling_v3.png）。

    L = L_CE + λ(τ) · L_style
    L_CE     只算遮罩區 t ∈ M，四個 stream 的 −log p 相加後對格數平均
    λ(τ)     前 --lam-start 比例的 step 為 0，之後線性升到 --lam-max（在 --lam-end 比例時到頂）
    條件 dropout：每筆資料獨立地以 --cond-drop 機率關掉和弦、關掉哼唱 → 同一個模型可做 無／和弦／哼唱／兩者
    哼唱：h̃ = g(mel(x_M); θ_g, σ)，σ ~ U(0, --sigma-max)；驗證時 σ = 1、亂數固定

    python analysis/fit_degrade_v3.py                        # 先從 HumTrans 擬合 θ_g → runs/hum_fit_v3/fit.json
    python src/train_v3.py --chord rel --theta runs/hum_fit_v3/fit.json     # 主模型（φ_rel）
    以下各行同樣加上 --theta runs/hum_fit_v3/fit.json：
    python src/train_v3.py --chord abs                       # H2/H3 的對照（φ_abs）
    python src/train_v3.py --chord rel --lam-max 0           # ablation：λ = 0
    python src/train_v3.py --chord rel --holdout-keys 2 6 11 # H2：留出部分調號（0=C … 11=B，小調算關係大調）

輸出在 runs/v3_<chord>_lam<λ>_s<seed>[_thfit][_hold…]/（給了 --theta 才有 _thfit）：best.pt（val L_CE 最低，條件＝兩者）、last.pt（--resume 用）、TensorBoard。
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
from dataloader.hum_degrade_v3 import load_theta  # noqa: E402
from dataloader.pop_common import save_atomic  # noqa: E402
from dataloader.POPloader_v3 import DATA_ROOT, STREAMS, make_loader  # noqa: E402
from models.hum_chord_transformer_v3 import HumChordTransformer, ce_loss  # noqa: E402
from models.style_loss_v3 import StyleFeatures, style_loss  # noqa: E402


def parse_args():
    """解析 v3 訓練指令列參數（和弦編碼、style loss 排程、條件 dropout、哼唱退化等）。"""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--chord", choices=["abs", "rel", "none"], default="rel", help="φ：和弦編碼（∅ 由條件 dropout 涵蓋）")
    p.add_argument("--lam-max", type=float, default=0.5, help="λ_max；0 = 不加風格 loss（ablation）")
    p.add_argument("--lam-start", type=float, default=0.15, help="λ 從第幾成的 step 開始上升")
    p.add_argument("--lam-end", type=float, default=0.4, help="λ 在第幾成的 step 升到 λ_max")
    p.add_argument("--beta", type=float, default=1.0, help="調變譜項的權重 β")
    p.add_argument("--style-w", type=int, default=16, help="分析窗在遮罩前後各延伸幾格（含接縫）")
    p.add_argument("--cond-drop", type=float, default=0.15, help="和弦、哼唱各自被關掉的機率")
    p.add_argument("--sigma-max", type=float, default=2.0, help="訓練時哼唱退化強度 σ ~ U(0, sigma_max)")
    p.add_argument("--theta", type=Path, help="θ_g 的 JSON（預設用 hum_degrade_v3.DEFAULT_THETA）")
    p.add_argument("--holdout-keys", type=int, nargs="*", default=[], help="H2：訓練時留出的調號 0–11")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--patience", type=int, default=10, help="val L_CE 連續幾個 epoch 沒進步就停")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--dim", type=int, default=256)
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--no-gate", action="store_true", help="tanh(α) 固定為 1（從零訓練時 gate 只是穩定技巧）")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--data-root", type=Path, default=DATA_ROOT)
    p.add_argument("--out", type=Path, default=ROOT / "runs")
    p.add_argument("--name", help="覆寫輸出資料夾名稱")
    p.add_argument("--max-steps", type=int, help="只跑這麼多 step（煙霧測試用）")
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


@torch.no_grad()
def evaluate(model, feat, loader, device, style_w, beta, chord_on=True, hum_on=True):
    """val 上的 L_CE（遮罩格平均，四個 stream 相加）、各 stream NLL、L_style。"""
    model.eval()
    tot = {"ce": 0.0, "style": 0.0, **{s: 0.0 for s in STREAMS}}
    n_tok = n_win = 0
    for batch in loader:
        x, target, mask, chord, hum = (batch[k].to(device) for k in ("x", "target", "mask", "chord", "hum"))
        B = x.size(0)
        flags = dict(chord_on=torch.full((B,), chord_on, device=device), hum_on=torch.full((B,), hum_on, device=device))
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            logits = model(x, mask, chord, hum, select=mask, **flags)
        ce, parts = ce_loss(logits, target, mask)
        st, _, _ = style_loss(feat, logits, target, mask, style_w, beta)
        n = int(mask.sum())
        tot["ce"] += ce.item() * n
        for s, v in zip(STREAMS, parts.tolist()):
            tot[s] += v * n
        tot["style"] += st.sum().item()
        n_tok += n
        n_win += B
    out = {k: v / n_tok for k, v in tot.items() if k != "style"}
    out["style"] = tot["style"] / n_win
    return out


def main():
    args = parse_args()
    args.holdout_keys = sorted(set(args.holdout_keys))
    name = args.name or f"v3_{args.chord}_lam{args.lam_max:g}_s{args.seed}"
    if args.theta and not args.name:
        name += "_thfit"
    if args.holdout_keys and not args.name:
        name += "_hold" + "-".join(map(str, args.holdout_keys))
    if args.theta and not args.theta.exists():
        sys.exit(f"找不到 {args.theta}：先跑 python analysis/fit_degrade_v3.py")
    theta = load_theta(args.theta)
    run = args.out / name
    if run.exists() and not args.resume and args.max_steps is None:
        sys.exit(f"{run} 已存在；續跑請加 --resume，重訓請先移走它")
    run.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    kw = dict(batch_size=args.batch_size, num_workers=args.workers, root=args.data_root,
              holdout_keys=args.holdout_keys, theta=theta)
    train_loader = make_loader("train", sigma=(0.0, args.sigma_max), **kw)
    val_loader = make_loader("val", sigma=1.0, **kw)
    print(f"{name} on {device}: train {len(train_loader.dataset)}, val {len(val_loader.dataset)} windows")

    model_args = {"chord": args.chord, "dim": args.dim, "layers": args.layers, "heads": args.heads,
                  "dropout": args.dropout, "gate": not args.no_gate}
    model = HumChordTransformer(**model_args).to(device)
    feat = StyleFeatures().to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"參數 {sum(p.numel() for p in params) / 1e6:.2f}M")
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    total = args.max_steps or args.epochs * len(train_loader)
    warmup = min(args.warmup, total // 10 + 1)

    def lr_scale(step):
        """線性 Warmup 後接 Cosine Annealing 學習率排程。"""
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))

    def lam(step):
        """時頻風格損失權重 λ(τ) 排程（對應圖二 式 (14)）：前 lam_start 為 0，線性升至 lam_max。"""
        a, b = args.lam_start * total, args.lam_end * total
        return args.lam_max * min(1.0, max(0.0, (step - a) / max(1.0, b - a)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_scale)
    state = {"epoch": 0, "step": 0, "best": float("inf"), "bad": 0}
    if args.resume and (run / "last.pt").exists():
        ck = torch.load(run / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        state = ck["state"]
        print(f"從 epoch {state['epoch']} 續跑，目前最佳 val L_CE {state['best']:.4f}")

    meta = {"model_args": model_args, "theta": theta, "sigma_max": args.sigma_max,
            "holdout_keys": args.holdout_keys, "train_args": {k: str(v) for k, v in vars(args).items()}}
    writer = SummaryWriter(run)
    while state["epoch"] < args.epochs and state["bad"] < args.patience:
        model.train()
        t0, run_ce, run_st, nb = time.time(), 0.0, 0.0, 0
        for batch in train_loader:
            x, target, mask, chord, hum = (batch[k].to(device, non_blocking=True)
                                           for k in ("x", "target", "mask", "chord", "hum"))
            B = x.size(0)
            # 條件 dropout（p=0.15）：各自獨立決定是否關掉和弦與哼唱，讓單一模型同時學會 4 種條件組合
            chord_on = torch.rand(B, device=device) >= args.cond_drop
            hum_on = torch.rand(B, device=device) >= args.cond_drop
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                # 只在 mask=True 處計算輸出頭 logits，大幅節省顯存
                logits = model(x, mask, chord, hum, chord_on, hum_on, select=mask)
            # 式 (11)：POP909 四聲部交叉熵 L_CE^POP
            ce, _ = ce_loss(logits, target, mask)
            lam_now = lam(state["step"])
            # style_loss 需做 FFT / 平方和高階動差，刻意關閉 autocast 以 fp32 計算避免溢位
            with torch.autocast(device, enabled=False), torch.set_grad_enabled(lam_now > 0):
                st = style_loss(feat, logits, target, mask, args.style_w, args.beta)[0].mean()
            loss = ce + lam_now * st if lam_now > 0 else ce
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            state["step"] += 1
            run_ce += ce.item()
            run_st += st.item()
            nb += 1
            if state["step"] % 100 == 0:
                writer.add_scalar("train/ce_step", ce.item(), state["step"])
                writer.add_scalar("train/style_step", st.item(), state["step"])
                writer.add_scalar("lambda", lam_now, state["step"])
            if args.max_steps and state["step"] >= args.max_steps:
                break

        val = evaluate(model, feat, val_loader, device, args.style_w, args.beta)
        state["epoch"] += 1
        epoch = state["epoch"]
        better = val["ce"] < state["best"]
        state["best"], state["bad"] = (val["ce"], 0) if better else (state["best"], state["bad"] + 1)
        if better:
            save_atomic({"model": model.state_dict(), **meta, "epoch": epoch, "val": val}, run / "best.pt")
        save_atomic({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                     "state": state, **meta}, run / "last.pt")
        writer.add_scalars("ce", {"train": run_ce / nb, "val": val["ce"]}, epoch)
        writer.add_scalars("style", {"train": run_st / nb, "val": val["style"]}, epoch)
        writer.add_scalars("val_nll", {s: val[s] for s in STREAMS}, epoch)
        writer.add_scalar("lr", sched.get_last_lr()[0], epoch)
        gates = [round(math.tanh(b.alpha.item()), 3) for b in model.blocks if b.alpha is not None]
        print(f"epoch {epoch:3d}  train CE {run_ce / nb:.4f} style {run_st / nb:.4f}  "
              f"val CE {val['ce']:.4f} (" + " ".join(f"{s} {val[s]:.3f}" for s in STREAMS) +
              f") style {val['style']:.4f}{' *' if better else '  '} λ {lam(state['step']):.3f} "
              f"{time.time() - t0:.0f}s  gate {gates}", flush=True)
        if args.max_steps and state["step"] >= args.max_steps:
            break
    writer.close()
    print(f"完成，最佳 val L_CE {state['best']:.4f} -> {run / 'best.pt'}")


if __name__ == "__main__":
    main()
