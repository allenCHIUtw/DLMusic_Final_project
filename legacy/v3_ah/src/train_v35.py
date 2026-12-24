"""v3.5 訓練：v3 的模型與 loss 不變，真人哼唱（HumTrans TRAIN）進入訓練（見 dataloader/humtrans_v35.py）。

    L = L_CE^POP + λ(τ) · L_style^POP + μ · L_CE^mel(HumTrans 真人哼唱)

    POP909 批次   哼唱以機率 --bank-p 用真實誤差移植 (A)，其餘用 v3 的 g(·; θ_g, σ)，σ ~ U(0, --sigma-max)
    HumTrans 批次 真人哼唱 → 遮罩旋律 (C)；只算旋律 stream，和弦關掉、伴奏全為 MASK、哼唱永遠開著；權重 --real-w (μ)

驗證（每個 epoch）
    POP909 val，g(θ, σ=1) 哼唱     → val L_CE（和 v3 完全相同的設定，選 best.pt 用這個，v3 與 v3.5 才可比）
    POP909 val，誤差移植哼唱        → 只記錄
    HumTrans VALID 真人哼唱         → 旋律 NLL（有／無哼唱）與差值 ΔNLL_mel^real：真人哼唱帶來多少旋律資訊

    python dataloader/humtrans_v35.py --build --jobs 16       # 先建 HumTrans 快取（TRAIN、VALID）
    T=runs/hum_fit_v3/fit.json
    python src/train_v35.py --chord rel --theta $T                          # 主模型：A + C
    python src/train_v35.py --chord rel --theta $T --real-w 0               # 只有 A（誤差移植）
    python src/train_v35.py --chord rel --theta $T --bank-p 0               # 只有 C（真人哼唱樣本）
    v3 的 runs/v3_rel_lam0.5_s0_thfit 就是「A、C 都沒有」的對照。

v3_AH：再加 POP909 MIDI augmentation（只在訓練批次；見 dataloader/augment_v35.py）
    python dataloader/augment_v35.py --build                                # 先建 12 種移調的快取
    python src/train_v35.py --chord rel --theta $T --aug                     # 移調 −5..+6、力度 ×U(0.8,1.2)
    python src/train_v35.py --chord abs --theta $T --aug --holdout-keys 1 6  # H2：移調不會移進留出調

輸出在 runs/v35_<chord>_lam<λ>_bank<p>_real<μ>_s<seed>[_thfit]/：best.pt、last.pt、TensorBoard。
checkpoint 格式和 v3 相同，可直接給 src/validate_v3.py、src/real_hum_v3.py、src/demo_v3.py 用。
"""
import argparse
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataloader.hum_degrade_v3 import load_theta  # noqa: E402
from dataloader.humtrans_v35 import ErrorBank, load_records, make_humtrans_loader, make_pop_loader  # noqa: E402
from dataloader.pop_common import save_atomic  # noqa: E402
from dataloader.POPloader_v3 import DATA_ROOT, MEL, STREAMS  # noqa: E402
from models.hum_chord_transformer_v3 import HumChordTransformer, ce_loss  # noqa: E402
from models.style_loss_v3 import StyleFeatures, style_loss  # noqa: E402
from src.train_v3 import evaluate  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--chord", choices=["abs", "rel", "none"], default="rel")
    p.add_argument("--bank-p", type=float, default=0.5, help="(A) POP909 哼唱改用真實誤差移植的機率；0 = 關")
    p.add_argument("--real-w", type=float, default=0.5, help="(C) HumTrans 真人哼唱旋律 CE 的權重 μ；0 = 關")
    p.add_argument("--real-batch", type=int, default=32, help="(C) 每步的 HumTrans 批次大小")
    p.add_argument("--real-bars", type=int, default=8, help="(C) HumTrans 視窗小節數")
    p.add_argument("--humtrans-train", type=Path, help="HumTrans TRAIN 快取（預設取最大的）")
    p.add_argument("--humtrans-valid", type=Path, help="HumTrans VALID 快取（預設取最大的）")
    p.add_argument("--aug", action="store_true", help="v3_AH：等於 --transpose -5 6 --vel-scale 0.8 1.2")
    p.add_argument("--transpose", type=int, nargs=2, metavar=("LO", "HI"), help="移調範圍（半音，含兩端）")
    p.add_argument("--vel-scale", type=float, nargs=2, metavar=("LO", "HI"), help="力度縮放 s ~ U(LO, HI)")
    p.add_argument("--aug-mode", choices=["token", "retok"], default="token",
                   help="token：聲部在 k=0 切好後整體移調（預設）；retok：移調後依 BASS_MAX 重新切聲部")
    p.add_argument("--aug-range", type=int, nargs=2, default=[0, 127], metavar=("LO", "HI"),
                   help="式 (2) 的 K(x)：移調後 mel、bass 起音要落在這個 MIDI 音高範圍內")
    p.add_argument("--aug-into-holdout", action="store_true",
                   help="圖 v3_AH (D)：允許移調進 --holdout-keys，H2 改看 Δ_int；預設不允許")
    p.add_argument("--lam-max", type=float, default=0.5)
    p.add_argument("--lam-start", type=float, default=0.15)
    p.add_argument("--lam-end", type=float, default=0.4)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--style-w", type=int, default=16)
    p.add_argument("--cond-drop", type=float, default=0.15)
    p.add_argument("--sigma-max", type=float, default=2.0)
    p.add_argument("--theta", type=Path)
    p.add_argument("--holdout-keys", type=int, nargs="*", default=[])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--dim", type=int, default=256)
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--no-gate", action="store_true")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--data-root", type=Path, default=DATA_ROOT)
    p.add_argument("--out", type=Path, default=ROOT / "runs")
    p.add_argument("--name")
    p.add_argument("--max-steps", type=int, help="煙霧測試用")
    p.add_argument("--resume", action="store_true")
    return p.parse_args()


def mel_ce(model, batch, device, hum_on=True):
    """HumTrans 批次計算（對應圖二 式 (13)）：只算遮罩區旋律 stream 的平均交叉熵 `L_real`。

    因 HumTrans 無伴奏與和弦，此處 `chord_on` 強制為 False，伴奏 3 個 stream 在輸入即為 MASK。
    回傳 `(loss, 遮罩格數)`。
    """
    x, target, mask, chord, hum = (batch[k].to(device, non_blocking=True)
                                   for k in ("x", "target", "mask", "chord", "hum"))
    B = x.size(0)
    with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
        logits = model(x, mask, chord, hum, torch.zeros(B, dtype=torch.bool, device=device),
                       torch.full((B,), hum_on, device=device), select=mask)
    return F.cross_entropy(logits[MEL].float(), target[..., MEL][mask]), int(mask.sum())


@torch.no_grad()
def evaluate_real(model, loader, device):
    """在 HumTrans VALID 上監看式 (15) 資訊量：`ΔNLL_mel^real = NLL_nohum - NLL_hum`。"""
    model.eval()
    out = {}
    for hum_on in (True, False):
        tot = n = 0
        for batch in loader:
            l, k = mel_ce(model, batch, device, hum_on)
            tot += l.item() * k
            n += k
        out["hum" if hum_on else "nohum"] = tot / max(n, 1)
    out["gain"] = out["nohum"] - out["hum"]
    return out


def main():
    args = parse_args()
    args.holdout_keys = sorted(set(args.holdout_keys))
    if args.aug:
        args.transpose = args.transpose or [-5, 6]
        args.vel_scale = args.vel_scale or [0.8, 1.2]
    args.transpose = args.transpose or [0, 0]
    args.vel_scale = args.vel_scale or [1.0, 1.0]
    use_aug = args.transpose != [0, 0] or args.vel_scale != [1.0, 1.0]
    name = args.name or f"v35_{args.chord}_lam{args.lam_max:g}_bank{args.bank_p:g}_real{args.real_w:g}_s{args.seed}"
    if use_aug and not args.name:
        name += ("" if args.aug_mode == "token" else "_retok")
        name += "_aug" if (args.transpose, args.vel_scale) == ([-5, 6], [0.8, 1.2]) else (
            f"_tr{args.transpose[0]}..{args.transpose[1]}_vs{args.vel_scale[0]:g}-{args.vel_scale[1]:g}")
    if args.theta and not args.name:
        name += "_thfit"
    if args.holdout_keys and not args.name:
        name += "_hold" + "-".join(map(str, args.holdout_keys))
        if use_aug and args.aug_into_holdout:
            name += "_into"
    if args.theta and not args.theta.exists():
        sys.exit(f"找不到 {args.theta}：先跑 python analysis/fit_degrade_v3.py")
    theta = load_theta(args.theta)
    run = args.out / name
    if run.exists() and not args.resume and args.max_steps is None:
        sys.exit(f"{run} 已存在；續跑請加 --resume，重訓請先移走它")
    run.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ht_train = load_records("TRAIN", path=args.humtrans_train)
    ht_valid = load_records("VALID", path=args.humtrans_valid)
    bank = ErrorBank(ht_train) if args.bank_p > 0 else None
    kw = dict(batch_size=args.batch_size, num_workers=args.workers, root=args.data_root,
              holdout_keys=args.holdout_keys, theta=theta)
    aug = None
    if use_aug:
        from dataloader.augment_v35 import MidiAugment, load_cache
        aug = MidiAugment(load_cache(args.data_root), args.transpose, args.vel_scale, args.holdout_keys,
                          args.aug_mode, args.aug_range, args.aug_into_holdout)
    train_loader = make_pop_loader("train", bank=bank, bank_p=args.bank_p, aug=aug,
                                   sigma=(0.0, args.sigma_max), **kw)                # val／test 不增強
    val_loader = make_pop_loader("val", sigma=1.0, **kw)                       # 和 v3 相同：選模型用
    val_bank = make_pop_loader("val", bank=ErrorBank(ht_train), bank_p=1.0, sigma=1.0, **kw)
    real_train = (make_humtrans_loader(ht_train, True, args.real_batch, 2, n_bars=args.real_bars, seed=args.seed)
                  if args.real_w > 0 else None)
    real_val = make_humtrans_loader(ht_valid, False, 64, 2, n_bars=args.real_bars, seed=args.seed)
    print(f"{name} on {device}: POP train {len(train_loader.dataset)} / val {len(val_loader.dataset)} windows；"
          f"HumTrans TRAIN {len(ht_train)} 段（誤差庫 {len(bank) if bank else 0} 段"
          f"{f'，真人樣本 {len(real_train.dataset)} 個視窗' if real_train else ''}），VALID {len(real_val.dataset)} 個視窗"
          f"{f'；MIDI aug 移調 {args.transpose} 力度 ×U{tuple(args.vel_scale)}' if aug else ''}")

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
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))

    def lam(step):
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
            "holdout_keys": args.holdout_keys, "version": "v3_AH" if aug else "v3.5",
            "aug": {"transpose": args.transpose, "vel_scale": args.vel_scale, "mode": args.aug_mode,
                    "range": args.aug_range, "into_holdout": args.aug_into_holdout} if aug else None,
            "train_args": {k: str(v) for k, v in vars(args).items()}}

    def real_batches():
        """無限循環產出 HumTrans (C) 批次的產生器，配合每個 POP909 訓練步抽樣一次。"""
        while True:
            yield from real_train

    real_iter = real_batches() if real_train else None
    writer = SummaryWriter(run)
    while state["epoch"] < args.epochs and state["bad"] < args.patience:
        model.train()
        t0, run_ce, run_st, run_real, nb = time.time(), 0.0, 0.0, 0.0, 0
        for batch in train_loader:
            x, target, mask, chord, hum = (batch[k].to(device, non_blocking=True)
                                           for k in ("x", "target", "mask", "chord", "hum"))
            B = x.size(0)
            # 條件 dropout（p=0.15）：讓模型在推論時也能應對無和弦或無哼唱情境
            chord_on = torch.rand(B, device=device) >= args.cond_drop
            hum_on = torch.rand(B, device=device) >= args.cond_drop
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                logits = model(x, mask, chord, hum, chord_on, hum_on, select=mask)
            # 式 (11)：POP909 四聲部交叉熵 L_CE^POP
            ce, _ = ce_loss(logits, target, mask)
            lam_now = lam(state["step"])
            # 式 (12)：風格損失在 fp32 下計算以維持複數 DFT 與高階動差精度
            with torch.autocast(device, enabled=False), torch.set_grad_enabled(lam_now > 0):
                st = style_loss(feat, logits, target, mask, args.style_w, args.beta)[0].mean()
            loss = ce + lam_now * st if lam_now > 0 else ce
            if real_iter is not None:
                # 式 (13) + 式 (14)：加上 HumTrans 真人哼唱旋律交叉熵 μ · L_real
                real, _ = mel_ce(model, next(real_iter), device)
                loss = loss + args.real_w * real
                run_real += real.item()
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
                if real_iter is not None:
                    writer.add_scalar("train/real_mel_step", real.item(), state["step"])
                writer.add_scalar("lambda", lam_now, state["step"])
            if args.max_steps and state["step"] >= args.max_steps:
                break

        # 刻意只用與 v3 相同的 POP909 val (g(θ, σ=1)) 挑選 best.pt，確保 v3 與 v3.5/v3_AH 可公平比較
        val = evaluate(model, feat, val_loader, device, args.style_w, args.beta)
        vb = evaluate(model, feat, val_bank, device, args.style_w, args.beta)
        vr = evaluate_real(model, real_val, device)
        state["epoch"] += 1
        epoch = state["epoch"]
        better = val["ce"] < state["best"]
        state["best"], state["bad"] = (val["ce"], 0) if better else (state["best"], state["bad"] + 1)
        extra = {"val_bank": vb, "val_real": vr}
        if better:
            save_atomic({"model": model.state_dict(), **meta, "epoch": epoch, "val": val, **extra}, run / "best.pt")
        save_atomic({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                     "state": state, **meta}, run / "last.pt")
        writer.add_scalars("ce", {"train": run_ce / nb, "val": val["ce"], "val_bank": vb["ce"]}, epoch)
        writer.add_scalars("style", {"train": run_st / nb, "val": val["style"]}, epoch)
        writer.add_scalars("val_nll", {s: val[s] for s in STREAMS}, epoch)
        writer.add_scalars("real_mel", {"val_hum": vr["hum"], "val_nohum": vr["nohum"],
                                        **({"train": run_real / nb} if real_iter else {})}, epoch)
        writer.add_scalar("real_mel/gain", vr["gain"], epoch)
        writer.add_scalar("lr", sched.get_last_lr()[0], epoch)
        print(f"epoch {epoch:3d}  train CE {run_ce / nb:.4f} real {run_real / nb:.4f}  "
              f"val CE {val['ce']:.4f} (mel {val['mel']:.3f}) bank {vb['ce']:.4f} (mel {vb['mel']:.3f})  "
              f"real mel {vr['hum']:.3f}/{vr['nohum']:.3f} gain {vr['gain']:+.3f}"
              f"{' *' if better else '  '} λ {lam(state['step']):.3f} {time.time() - t0:.0f}s", flush=True)
        if args.max_steps and state["step"] >= args.max_steps:
            break
    writer.close()
    print(f"完成，最佳 val L_CE {state['best']:.4f} -> {run / 'best.pt'}")


if __name__ == "__main__":
    main()
