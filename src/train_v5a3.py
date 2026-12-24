"""【V5A3】訓練：逐格和弦，並用 --arch 一次涵蓋 V5A1 與 V5A2 的設定（規格 1.5、2、4、5 節）。

    --arch   哼唱（--hum-timing）   --hum-res  --time-bias  --pitch-copy  --mask-bars  --kstar-wrong-p  --max-stretch
    v5a1     aligned 逐格對齊        1          關           關            2, 4         0                0
    v5a2     free 自由變形＋頭尾對齊  4          開           開            2, 4         0.1              1.25

v5a2 的預設是 V5A2 實測最好的 F4（不是 full）。單獨寫的子開關會覆蓋 --arch，並記在 run 名稱與 config.json。

和弦（兩種 arch 相同，各自設定）
    --chord-path token   每格一個當下和弦（預設）；bar = V5A2 的每小節一個
    --chord-scope mask   只加在遮罩格（預設）；all = 前後文也加
    --chord-bass、--chord-onset   加轉位低音、加「這格換和弦」旗標（預設關，一次只動一個變因）

    T=runs/hum_fit_v3/fit.json
    python src/train_v5a3.py --arch v5a2 --theta $T --aug                        # 逐格和弦
    python src/train_v5a3.py --arch v5a2 --theta $T --aug --chord-path bar        # 對照：等同重訓 V5A2 F4
    python src/train_v5a3.py --arch v5a1 --theta $T --aug --time-bias             # V5A1 只加時間偏好
    python src/train_v5a3.py --arch v5a2 --max-steps 20 --limit-val 64 --name _smoke_v5a3   # 煙霧測試
    背景排隊：bash run_v5a3.sh

選模型（best.pt）看 POP909 val 的總 CE，哼唱條件和訓練相同：v5a1 看逐格對齊、v5a2 看自由哼唱。另一種條件與 HumTrans VALID 只記錄。
輸出 runs/<名稱>/：best.pt、last.pt、history.json、curves.png、TensorBoard，以及 runlog_v5a3.py 說明的紀錄檔。
⚠ 變形參數目前是暫定的掃描值（hum_warp_v5a3.WarpParams）；有 F5 錄音後改用 --warp-fit。
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataloader.hum_data_v5a3 import (FINE_CACHE, R_FINE, ErrorBank, exclude_songs, load_fine, load_records,  # noqa: E402
                                      make_humtrans_loader)
from dataloader.hum_degrade_v5a3 import load_theta  # noqa: E402
from dataloader.hum_draft_v5a3 import W_ALIGNED  # noqa: E402
from dataloader.hum_warp_v5a3 import WarpParams  # noqa: E402
from dataloader.pop909cl_v5a3 import QUALITY_MERGE  # noqa: E402
from dataloader.pop_common import QUALITIES, save_atomic  # noqa: E402
from dataloader.POPloader_v5a3 import DATASETS, default_root, MEL, PATHS, STEPS_PER_BAR, STREAMS, make_pop_loader  # noqa: E402
from models.hum_chord_transformer_v5a3 import HumChordTransformer, ce_loss, load_model  # noqa: E402
from models.style_loss_v5a3 import StyleFeatures, style_loss  # noqa: E402
from src import runlog_v5a3 as runlog  # noqa: E402
from src.eval_v5a3 import ALL, hum_sequence, run_model, score  # noqa: E402
from src.generate_v5a3 import setup_plt  # noqa: E402
from src.eval_utils import mean  # noqa: E402

SIZES = {"S": (256, 6, 8), "M": (256, 8, 8), "L": (512, 12, 8), "XL": (768, 12, 12)}   # (dim, layers, heads)
ARCHS = {"v5a1": dict(hum_timing="aligned", hum_res=1, time_bias=False, pitch_copy=False, mask_bars=[2, 4], ctx_drop=0.0,
                      loss_norm="cell", kstar_wrong_p=0.0, max_stretch=0.0),
         "v5a2": dict(hum_timing="free", hum_res=4, time_bias=True, pitch_copy=True, mask_bars=[2, 4], ctx_drop=0.0,
                      loss_norm="cell", kstar_wrong_p=0.1, max_stretch=1.25)}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    B = argparse.BooleanOptionalAction
    p.add_argument("--arch", choices=list(ARCHS), required=True)
    g = p.add_argument_group("子開關（不給 = 照 --arch）")
    g.add_argument("--hum-timing", choices=["free", "aligned"], help="free：自由變形＋頭尾對齊；aligned：逐格放入")
    g.add_argument("--hum-res", type=int, help="每格切幾小段")
    g.add_argument("--time-bias", action=B, default=None, help="時間偏好 cross-attention")
    g.add_argument("--pitch-copy", action=B, default=None, help="音高照抄")
    g.add_argument("--kstar-wrong-p", type=float, help="故意給錯 k* 的機率（只在音高照抄開啟時有意義）")
    g.add_argument("--mask-bars", type=int, nargs="+")
    g.add_argument("--max-stretch", type=float, help="頭尾對齊會把旋律拉長超過這個倍數的遮罩不用；0 = 不過濾")
    g.add_argument("--ctx-drop", type=float, help="把遠處前後文換成 MASK 的機率")
    g.add_argument("--loss-norm", choices=["cell", "window"], help="window：長短遮罩權重相同")
    g = p.add_argument_group("和弦與資料")
    g.add_argument("--chord-path", choices=PATHS, default="token", help="token：每格一個和弦；bar：每小節一個")
    g.add_argument("--chord-scope", choices=["mask", "all"], default="mask")
    g.add_argument("--chord-bass", action=B, default=False, help="加和弦低音（轉位）嵌入")
    g.add_argument("--chord-onset", action=B, default=False, help="加「這格換和弦」旗標")
    g.add_argument("--chord", choices=["abs", "rel", "none"], default="rel")
    g.add_argument("--dataset", choices=DATASETS, default="pop909")
    g = p.add_argument_group("哼唱")
    g.add_argument("--cond", help="free 時固定的哼唱條件，例如 free:0（只有頭尾對齊）；不給 = 每筆抽 η ~ U(0, eta-max)")
    g.add_argument("--eta-max", type=float, default=1.0, help="變形強度上限")
    g.add_argument("--acc-drop", type=float, default=0.0, help="拿掉前後文伴奏與和弦、只留旋律的機率")
    g.add_argument("--p-aligned", type=float, default=0.0, help="free 訓練時改給逐格對齊哼唱的機率")
    g.add_argument("--warp-fit", type=Path, help="WarpParams 的 JSON；不給就用暫定值")
    g.add_argument("--sigma-max", type=float, default=2.0, help="音高退化強度上限")
    g.add_argument("--theta", type=Path, help="參數化退化的 fit.json")
    g.add_argument("--bank-p", type=float, default=0.5, help="改用真人誤差移植的機率")
    g = p.add_argument_group("模型與最佳化（預設同 V5A1、V5A2）")
    g.add_argument("--size", choices=list(SIZES), default="M")
    g.add_argument("--hum-layers", type=int, default=2)
    g.add_argument("--bar-pos", action="store_true")
    g.add_argument("--dropout", type=float, default=0.1)
    g.add_argument("--aug", action="store_true", help="MIDI 增強：移調 −5..+6、力度 ×U(0.8, 1.2)")
    g.add_argument("--reveal", choices=["none", "cos"], default="none", help="cos：MaskGIT 式訓練")
    g.add_argument("--r-s", type=float, default=0.1, help="風格 loss 相對 CE 的比例")
    g.add_argument("--beta", type=float, default=1.0)
    g.add_argument("--style-w", type=int, default=16)
    g.add_argument("--ema", type=float, default=0.99)
    g.add_argument("--cond-drop", type=float, default=0.15)
    g.add_argument("--epochs", type=int, default=80)
    g.add_argument("--patience", type=int, default=10)
    g.add_argument("--batch-size", type=int, default=64)
    g.add_argument("--lr", type=float, default=3e-4)
    g.add_argument("--warmup", type=int, default=500)
    g.add_argument("--weight-decay", type=float, default=0.01)
    g.add_argument("--init", type=Path, help="從既有 checkpoint 的權重開始（V5A1、V5A2、V5A3；新模組維持初始值）")
    g = p.add_argument_group("執行與紀錄")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--workers", type=int, default=6)
    g.add_argument("--data-root", type=Path, help="不給就用 --dataset 的預設位置")
    g.add_argument("--out", type=Path, default=ROOT / "runs")
    g.add_argument("--name")
    g.add_argument("--resume", action="store_true")
    g.add_argument("--gen-every", type=int, default=10, help="每幾個 epoch 實際生成一次、量音高等指標；0 = 只在最後")
    g.add_argument("--gen-limit", type=int, default=256, help="訓練途中生成用幾個驗證視窗（最後一次用全部）")
    g.add_argument("--wandb", action="store_true", help="另外同步到 Weights & Biases（會上傳到外部服務）")
    g.add_argument("--max-steps", type=int, help="煙霧測試用")
    g.add_argument("--limit-val", type=int, help="每個驗證集最多幾個視窗（煙霧測試用）")
    a = p.parse_args(argv)
    a.override = [k for k, v in ARCHS[a.arch].items() if getattr(a, k) is not None and getattr(a, k) != v]
    explicit_wrong = a.kstar_wrong_p
    for k, v in ARCHS[a.arch].items():
        if getattr(a, k) is None:
            setattr(a, k, v)
    if not a.pitch_copy and explicit_wrong is None:
        a.kstar_wrong_p = 0.0                               # 關掉照抄時，arch 給的預設值跟著失效
    a.data_root = a.data_root or default_root(a.dataset)
    for msg in problems(a):
        p.error(msg)
    return a


def problems(a):
    """不合法的組合：直接報錯，不默默修正。"""
    if not a.pitch_copy and a.kstar_wrong_p > 0:
        yield "--pitch-copy 關閉時不能設 --kstar-wrong-p > 0"
    if a.hum_timing == "aligned" and (a.cond or a.p_aligned or a.warp_fit):
        yield "--hum-timing aligned 不做速度變形，不能配 --cond、--p-aligned、--warp-fit"
    if a.cond and a.cond.split(":")[0] == "aligned":
        yield "要逐格對齊請用 --hum-timing aligned，不要用 --cond aligned"
    if a.chord_path == "bar" and (a.chord_bass or a.chord_onset):
        yield "--chord-bass、--chord-onset 只能配 --chord-path token（每小節和弦沒有這些資訊）"
    if a.chord == "none" and (a.chord_bass or a.chord_onset or a.chord_scope == "all"):
        yield "--chord none 時不能開其他和弦開關"
    if a.hum_res < 1 or min(a.mask_bars) < 1 or max(a.mask_bars) > 14:
        yield "--hum-res 要 ≥ 1，--mask-bars 要在 1–14"


def run_name(a):
    """v5a3-a1+timebias_pop_token_s0：arch＋被覆蓋的子開關、資料集、和弦；其他只寫和預設不同的地方。"""
    short = {"hum_timing": a.hum_timing, "hum_res": f"k{a.hum_res}", "time_bias": ("" if a.time_bias else "no") + "timebias",
             "pitch_copy": ("" if a.pitch_copy else "no") + "copy", "mask_bars": "m" + "-".join(map(str, a.mask_bars)),
             "ctx_drop": f"cd{a.ctx_drop:g}", "loss_norm": f"ln{a.loss_norm}", "kstar_wrong_p": f"kw{a.kstar_wrong_p:g}",
             "max_stretch": f"ms{a.max_stretch:g}"}
    s = "-".join(["v5a3", "a" + a.arch[-1]]) + "".join("+" + short[k] for k in a.override)
    s += {"pop909": "_pop", "pop909_cl": "_cl"}[a.dataset] + f"_{a.chord_path}"
    s += "_all" * (a.chord_scope == "all") + "_bass" * a.chord_bass + "_onset" * a.chord_onset
    s += f"_{a.chord}" * (a.chord != "rel") + f"_{a.size}" * (a.size != "M") + f"_{a.cond}".replace(":", "") * bool(a.cond)
    for key, dflt, tag in (("eta_max", 1.0, "eta"), ("p_aligned", 0.0, "pa"), ("acc_drop", 0.0, "ad"), ("sigma_max", 2.0, "sig"),
                           ("bank_p", 0.5, "bank"), ("r_s", 0.1, "rs"), ("hum_layers", 2, "h")):
        if getattr(a, key) != dflt:
            s += f"_{tag}{getattr(a, key):g}"
    s += "_bp" * a.bar_pos + "_rv" * (a.reveal != "none") + "_wfit" * bool(a.warp_fit) + "_init" * bool(a.init)
    return s + "_noaug" * (not a.aug) + "_nothfit" * (not a.theta) + f"_s{a.seed}"


def reveal_cells(x, target, mask, mode):
    """cos：每格以 γ = cos(πu/2) 的機率保持遮住，其餘換回原 token。回傳 (x', 仍遮住的格)；每筆至少留一格。"""
    if mode == "none":
        return x, mask
    gamma = torch.cos(math.pi / 2 * torch.rand(len(x), 1, device=x.device))
    still = mask & (torch.rand(mask.shape, device=x.device) < gamma)
    still |= mask & (mask.cumsum(1) == 1) & ~still.any(1, keepdim=True)
    return torch.where((mask & ~still)[..., None], target, x), still


def to_dev(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


@torch.no_grad()
def evaluate(model, loader, device, chord_on=True, hum_on=True, mel_only=False):
    """遮罩格平均的 NLL：ce（四聲部和）、各聲部、by_m（各遮罩小節數的 ce）、g（照抄閘門平均，有照抄時）。
    mel_only：HumTrans 的伴奏沒有答案，只算旋律。"""
    model.eval()
    tot, by_m, gate, n = torch.zeros(4), {}, 0.0, 0
    for batch in loader:
        b = to_dev(batch, device)
        B = len(b["x"])
        on = lambda v: torch.full((B,), v, dtype=torch.bool, device=device)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            logits, info = model(b["x"], b["mask"], b["chord"], b["hum"], b["draft"], on(chord_on), on(hum_on),
                                 select=b["mask"], aux=True)
        tgt, who = b["target"][b["mask"]], b["mask"].nonzero()[:, 0]
        each = torch.zeros(B, 4, device=device)
        for k in ((MEL,) if mel_only else range(4)):
            each[:, k].index_add_(0, who, torch.nn.functional.cross_entropy(logits[k].float(), tgt[:, k], reduction="none"))
        tot += each.sum(0).cpu()
        for m, v in zip((b["mask"].sum(1) // STEPS_PER_BAR).tolist(), each.sum(1).tolist()):
            q = by_m.setdefault(m, [0.0, 0])
            q[0], q[1] = q[0] + v, q[1] + m * STEPS_PER_BAR
        if "g" in info:
            gate += info["g"][b["mask"]].float().sum().item()
        n += len(tgt)
    out = dict(zip(STREAMS, (tot / max(n, 1)).tolist()))
    out["ce"] = sum(out.values())
    return {**out, "by_m": {m: v / c for m, (v, c) in sorted(by_m.items())},
            "g": gate / max(n, 1) if model.copy is not None else None}


def gen_metrics(model, loader, device, seed=0):
    """實際生成（T = 0.2、10 輪）後的指標，算法和 src/eval_v5a3.py 相同。"""
    model.eval()
    outs, _ = run_model(model, loader, device, SimpleNamespace(seed=seed, temperature=0.2, rounds=10), True, True)
    K, sc = model.hum_k, []
    for g, i in zip(outs, range(len(loader.dataset))):
        s = {k: v.numpy() for k, v in loader.dataset[i].items()}
        sc.append(score(g, s["target"], s["mask"], s["chord_ref"], hum_sequence(s["hum"][:int(s["mask"].sum()) * K])))
    return {k: mean(np.array([x[k] for x in sc], float)) for k in ALL} | {"windows": len(sc)}


def plot_curves(hist, path, title):
    plt = setup_plt()
    ep = [h["epoch"] for h in hist]
    fig, ax = plt.subplots(1, 4, figsize=(17, 3.8))
    ax[0].plot(ep, [h["train_ce"] for h in hist], color="#888", label="訓練")
    ax[0].plot(ep, [h["val"]["ce"] for h in hist], color="#1f6fb4", label="驗證（選模型用）")
    ax[0].plot(ep, [h["val_aligned"]["ce"] for h in hist], color="#1f6fb4", ls="--", label="驗證：逐格對齊")
    best = min(hist, key=lambda h: h["val"]["ce"])
    ax[0].axvline(best["epoch"], color="#c0392b", lw=1, ls=":")
    ax[0].set_title(f"總 CE（最佳 epoch {best['epoch']}：{best['val']['ce']:.3f}）")
    for s, c in zip(STREAMS, ("#c0392b", "#1f6fb4", "#2e8b57", "#888")):
        ax[1].plot(ep, [h["val"][s] for h in hist], color=c, label={"mel": "旋律", "bass": "低音", "harm": "和聲", "vel": "力度"}[s])
    ax[1].set_title("各聲部 NLL（驗證）")
    ax[2].plot(ep, [h["gain"] for h in hist], color="#1f6fb4", label="POP909 val")
    if hist[-1].get("real"):
        ax[2].plot(ep, [h["real"]["gain"] for h in hist], color="#d98200", label="HumTrans VALID（真人）")
    ax[2].axhline(0, color="k", lw=0.8)
    ax[2].set_title("哼唱帶來的旋律 gain（> 0 = 有用）")
    if hist[-1]["w"]:
        for i in range(len(hist[-1]["w"])):
            ax[3].plot(ep, [h["w"][i] for h in hist], color=plt.cm.viridis(i / max(1, len(hist[-1]["w"]) - 1)), lw=1)
        ax[3].set_title("時間容忍寬度 w（格；淺色 = 深層）")
    else:
        ax[3].plot(ep, [h["lr"] for h in hist], color="#888")
        ax[3].set_title("學習率")
    for a in ax:
        a.set_xlabel("epoch")
        if a.get_legend_handles_labels()[0]:
            a.legend(fontsize=7)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    args = parse_args()
    free = args.hum_timing == "free"
    cond = args.cond if free else "aligned"
    name = args.name or run_name(args)
    run = args.out / name
    if run.exists() and not args.resume and args.max_steps is None:
        sys.exit(f"{run} 已存在；續跑請加 --resume，重訓請先移走它")
    for path in (args.theta, args.warp_fit, args.init):
        if path and not path.exists():
            sys.exit(f"找不到 {path}")
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    theta, warp = load_theta(args.theta), WarpParams.load(args.warp_fit)
    if free and not args.warp_fit and args.cond is None:
        print(f"⚠ 變形參數用暫定值 {warp.dict()}，不是從真人量到的（見 F5）")

    bank_recs = load_records("TRAIN")
    bank = ErrorBank(bank_recs)
    aug = None
    if args.aug:
        from dataloader.augment_v5a3 import MidiAugment, load_cache
        aug = MidiAugment(load_cache(args.data_root, args.dataset), (-5, 6), (0.8, 1.2), (), "retok")
    kw = dict(batch_size=args.batch_size, num_workers=args.workers, root=args.data_root, theta=theta, K=args.hum_res,
              mask_bars=args.mask_bars, warp=warp, max_stretch=args.max_stretch, chord_path=args.chord_path, dataset=args.dataset)
    train_loader = make_pop_loader("train", sigma=(0.0, args.sigma_max), bank=bank, bank_p=args.bank_p, aug=aug,
                                   cond=cond, eta_max=args.eta_max, k_wrong=args.kstar_wrong_p, ctx_drop=args.ctx_drop,
                                   p_aligned=args.p_aligned, acc_drop=args.acc_drop, **kw)
    # 驗證集的設定固定（σ = 1、一半真人誤差、η ~ U(0,1)），不隨 --sigma-max、--eta-max 改變，各 run 才能比較
    vkw = {**kw, "num_workers": min(2, args.workers), "limit": args.limit_val}
    val_loader = make_pop_loader("val", sigma=1.0, bank=bank, bank_p=0.5, **vkw)
    val_aligned = make_pop_loader("val", sigma=1.0, bank=bank, bank_p=0.5, cond="aligned", **vkw)
    gen_kw = {**vkw, "limit": min(args.gen_limit, args.limit_val or args.gen_limit)}
    val_gen = make_pop_loader("val", sigma=1.0, bank=bank, bank_p=0.5, cond=None if free else "aligned", **gen_kw)
    real_loader = None
    if (FINE_CACHE / f"VALID_pyin_r{R_FINE}.pkl").exists():
        recs, _ = exclude_songs(load_fine("VALID"), bank_recs)
        real_loader = make_humtrans_loader(recs, K=args.hum_res, cond="free:0" if free else "aligned", limit=args.limit_val)
    else:
        print("注意：沒有 HumTrans VALID 快取，略過真人監看（python dataloader/hum_data_v5a3.py --build）")

    dim, layers, heads = SIZES[args.size]
    model_args = {"chord": args.chord, "dim": dim, "layers": layers, "heads": heads, "dropout": args.dropout,
                  "hum_layers": args.hum_layers, "bar_pos": args.bar_pos, "hum_k": args.hum_res,
                  "time_bias": args.time_bias, "copy": args.pitch_copy, "mute_unvoiced": True,
                  "chord_scope": args.chord_scope, "chord_bass": args.chord_bass, "chord_onset": args.chord_onset}
    model = HumChordTransformer(**model_args).to(device)
    if args.init:
        miss, extra = model.load_state_dict(load_model(args.init, device)[0].state_dict(), strict=False)
        print(f"從 {args.init} 載入權重；保持初始值的參數：{miss or '無'}；沒用到的：{extra or '無'}")
    feat = StyleFeatures().to(device)
    params = list(model.parameters())
    print(f"{name} on {device}：{sum(p.numel() for p in params) / 1e6:.2f}M 參數；train {len(train_loader.dataset)}、"
          f"val {len(val_loader.dataset)} 個視窗；K={args.hum_res} 時間偏好={args.time_bias} 照抄={args.pitch_copy} "
          f"遮罩 {args.mask_bars} 小節；哼唱 {cond or f'free:U(0,{args.eta_max:g})'}；"
          f"和弦 {args.chord_path}/{args.chord_scope}{'＋低音' * args.chord_bass}{'＋換和弦旗標' * args.chord_onset}")

    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    total = args.max_steps or args.epochs * len(train_loader)
    warmup = min(args.warmup, total // 10 + 1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warmup if s < warmup else
                                              0.5 * (1 + math.cos(math.pi * min(1.0, (s - warmup) / max(1, total - warmup)))))
    state = {"epoch": 0, "step": 0, "best": float("inf"), "bad": 0, "ema": {}, "history": []}
    if args.resume and (run / "last.pt").exists():
        ck = torch.load(run / "last.pt", map_location=device, weights_only=False)
        if ck["model_args"] != model_args:
            sys.exit("--resume 的模型設定和 last.pt 不同")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        state = ck["state"]
        print(f"從 epoch {state['epoch']} 續跑，目前最佳 {state['best']:.4f}")
    run.mkdir(parents=True, exist_ok=True)
    label = f"{args.arch}" + "".join("+" + k for k in args.override) + f" {args.chord_path}" \
        + "/all" * (args.chord_scope == "all") + "+bass" * args.chord_bass + "+onset" * args.chord_onset
    config = {"name": name, "arch": args.arch, "override": args.override, "args": vars(args), "model_args": model_args,
              "theta": theta, "warp": warp.dict(), "split_hash": train_loader.dataset.split_hash,
              "windows": {"train": len(train_loader.dataset), "val": len(val_loader.dataset)},
              "qualities": QUALITIES, "quality_merge": QUALITY_MERGE if args.dataset == "pop909_cl" else {}}
    runlog.start(run, config, args.resume)
    wb = None
    if args.wandb:
        import wandb
        wb = wandb.init(project="hum2edit", name=name, config=json.loads(json.dumps(config, default=str)), resume="allow")
    meta = {"model_args": model_args, "version": "V5A3", "arch": args.arch, "stage": label, "hum_timing": args.hum_timing,
            "chord_path": args.chord_path, "dataset": args.dataset, "split_hash": train_loader.dataset.split_hash, "theta": theta, "warp": warp.dict(),
            "weights": list(W_ALIGNED), "mask_bars": list(args.mask_bars),
            "train_args": {k: str(v) for k, v in vars(args).items()}}

    writer, per_window = SummaryWriter(run), args.loss_norm == "window"
    while state["epoch"] < args.epochs and state["bad"] < args.patience:
        model.train()
        t0, sum_ce, sum_st, nb, sum_parts = time.time(), 0.0, 0.0, 0, torch.zeros(4, device=device)
        for batch in train_loader:
            b = to_dev(batch, device)
            x, target, mask, B = b["x"], b["target"], b["mask"], len(b["x"])
            chord_on = (torch.rand(B, device=device) >= args.cond_drop) & ~b["no_acc"]
            hum_on = torch.rand(B, device=device) >= args.cond_drop
            xin, still = reveal_cells(x, target, mask, args.reveal)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                logits = model(xin, mask, b["chord"], b["hum"], b["draft"], chord_on, hum_on, select=mask)
            sub = still[mask]
            ce, parts = ce_loss([lg[sub] for lg in logits], target, still, per_window)
            ramp = min(1.0, max(0.0, (state["step"] / total - 0.15) / 0.25))            # 式 15 的 λ(τ)
            with torch.autocast(device, enabled=False), torch.set_grad_enabled(ramp > 0):
                st = style_loss(feat, logits, target, mask, args.style_w, args.beta)[0].mean()
            bar = state["ema"]
            for key, v in (("ce", ce.item()), ("style", st.item())):
                bar[key] = v if key not in bar else args.ema * bar[key] + (1 - args.ema) * v
            w_s = args.r_s * ramp * bar["ce"] / max(bar["style"], 1e-8)
            loss = ce + w_s * st if w_s > 0 else ce
            if not torch.isfinite(loss):
                sys.exit(f"loss 不是有限值（step {state['step']}，ce {ce.item()}，style {st.item()}），停止訓練")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            state["step"] += 1
            sum_parts += parts
            sum_ce, sum_st, nb = sum_ce + ce.item(), sum_st + st.item(), nb + 1
            if state["step"] % 100 == 0:
                writer.add_scalar("train/ce_step", ce.item(), state["step"])
                writer.add_scalar("weight/style", w_s, state["step"])
            if args.max_steps and state["step"] >= args.max_steps:
                break

        vf, va = evaluate(model, val_loader, device), evaluate(model, val_aligned, device)
        val = vf if free else va                                    # 選模型看和訓練相同的哼唱條件
        vn = evaluate(model, val_loader if free else val_aligned, device, hum_on=False)
        real = None
        if real_loader:
            r1, r0 = (evaluate(model, real_loader, device, False, h, True)["mel"] for h in (True, False))
            real = {"hum": r1, "nohum": r0, "gain": r0 - r1}
        state["epoch"] += 1
        better = val["ce"] < state["best"]
        state["best"], state["bad"] = (val["ce"], 0) if better else (state["best"], state["bad"] + 1)
        gen = None
        if args.gen_every and state["epoch"] % args.gen_every == 0:
            gen = gen_metrics(model, val_gen, device)
        ws = [math.exp(bk.log_w.item()) for bk in model.blocks] if args.time_bias else []
        h = {"epoch": state["epoch"], "train_ce": sum_ce / nb, "train_style": sum_st / nb, "train_parts": (sum_parts / nb).tolist(),
             "step": state["step"], "lambda_style": ramp, "val": val, "val_free": vf, "val_aligned": va, "gain": vn["mel"] - val["mel"],
             "tanh_alpha": float(np.mean([math.tanh(bk.alpha.item()) for bk in model.blocks])), "gen": gen,
             "val_nohum": vn, "real": real, "w": ws, "w_copy": math.exp(model.copy.log_w.item()) if args.pitch_copy else None,
             "lr": sched.get_last_lr()[0], "sec": time.time() - t0}
        state["history"].append(h)
        if better:
            save_atomic({"model": model.state_dict(), **meta, "epoch": h["epoch"], "val": val, "val_aligned": va,
                         "real": real}, run / "best.pt")
        save_atomic({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "state": state,
                     **meta}, run / "last.pt")
        (run / "history.json").write_text(json.dumps(state["history"], indent=1))
        runlog.write_metrics(run, state["history"])
        if wb:
            wb.log({k: v for k, v in runlog.row(h).items() if v is not None}, step=h["epoch"])
        plot_curves(state["history"], run / "curves.png", name)
        for k, v in (("val/ce_free", vf["ce"]), ("val/ce_aligned", va["ce"]), ("val/mel", val["mel"]),
                     ("val/mel_gain", h["gain"]), ("train/ce", h["train_ce"]), ("train/style", h["train_style"])):
            writer.add_scalar(k, v, h["epoch"])
        if real:
            writer.add_scalar("real/mel_gain", real["gain"], h["epoch"])
        print(f"epoch {h['epoch']:3d}  train {h['train_ce']:.4f}  val 自由 {vf['ce']:.4f}（mel {vf['mel']:.3f}） "
              f"gain {h['gain']:+.3f} 對齊 {va['ce']:.4f}（mel {va['mel']:.3f}）"
              + (f"  真人 gain {real['gain']:+.3f}" if real else "") + f"{' *' if better else '  '} {h['sec']:.0f}s"
              + (f"  生成：音高 {gen['pitch']:.3f} 起音 F1 {gen['onF']:.3f}" if gen else ""), flush=True)
        if args.max_steps and state["step"] >= args.max_steps:
            break
    writer.close()
    if state["history"] and not (args.resume and (run / "val_final.json").exists()):
        model, ck = load_model(run / "best.pt", device)
        final = {"epoch": ck["epoch"], "temperature": 0.2}
        for key, ld in (("free", val_loader), ("aligned", val_aligned)):
            final[key] = {"nll": evaluate(model, ld, device), "nll_nohum": evaluate(model, ld, device, hum_on=False),
                          "nll_nochord": evaluate(model, ld, device, chord_on=False), "gen": gen_metrics(model, ld, device)}
        runlog.write_json(run, "val_final.json", final)
    print(f"完成，最佳 val CE {state['best']:.4f} → {run / 'best.pt'}；紀錄 {run / 'metrics.csv'}、{run / 'val_final.json'}")


if __name__ == "__main__":
    main()
