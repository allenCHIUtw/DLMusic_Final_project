"""v3 評估：H1–H4、λ ablation 與評估指標（圖 hum_chord_infilling_v3.png (A) 紫色框、(D)）。

    python src/validate_v3.py --rel runs/v3_rel_lam0.5_s0_thfit --abs runs/v3_abs_lam0.5_s0_thfit \\
        --rel-lam0 runs/v3_rel_lam0_s0_thfit \\
        --rel-hold runs/v3_rel_lam0.5_s0_thfit_hold2-6-11 --abs-hold runs/v3_abs_lam0.5_s0_thfit_hold2-6-11 \\
        --fit runs/hum_fit_v3/fit.json --split test

H1  ΔNLL_c = NLL(·|∅) − NLL(·|c) > 0，≈ I(x_M; c_M | x_C)；無哼唱、有哼唱各算一次，φ_abs 與 φ_rel 各一
H2  留出調：退化 = NLL(留出的調) − NLL(看過的調)；φ_rel 的退化 < φ_abs（需要 --rel-hold、--abs-hold）
H3  前後文不同調的視窗：φ_rel 的接縫 NLL 較低、和弦音比例較高
H4  ΔNLL_h^acc = NLL^acc(·|∅) − NLL^acc(·|h̃) > 0，且隨退化強度 σ 單調下降；標出 HumTrans 估計的 σ*
    （acc = 伴奏 = bass + harm 兩個 stream）
Ablation  λ = 0 vs λ > 0：取樣結果的風格距離（Gram、調變譜、CQT）是否下降，L_CE 是否不變差

評估指標（不進 loss）
    遮罩區 NLL：依條件拆（無／和弦／哼唱／兩者）、依 stream 拆（mel、acc、vel）
    旋律吻合率 vs mel(x_M)：逐格的發聲音高相同的比例（mel_acc；mel_acc_pc 只比音級）、旋律起音的 precision／recall
    力度 MAE：生成與原曲在同一格都有起音時，力度（MIDI velocity）的平均絕對差
    和弦音比例：遮罩區所有起音（旋律、低音、和聲）中屬於該小節和弦音的比例
    接縫平滑度：遮罩前後接縫兩側最近旋律起音的音程（半音）
    取樣結果的風格距離：‖G(x̂) − G(x)‖² 與 log 調變譜均方差（models/style_loss_v3.style_distance）
    CQT 距離：渲染成音訊後的 log-CQT 平均絕對差（--cqt N 只取前 N 個視窗，較慢，不可微，只當評估）
所有信賴區間都是以「歌」為單位重抽的 95% bootstrap（沿用 src/eval_utils.py）。調參用 --split val，報告用 test。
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
from dataloader.POPloader_v3 import (BASS, DATA_ROOT, HARM, HOLD, MEL, NO_HARM, NO_VEL,  # noqa: E402
                                     QUALITIES, REST, STEPS_PER_BAR, STEPS_PER_BEAT, VEL, has_onset,
                                     make_loader, vel_center)
from models.hum_chord_transformer_v3 import load_model  # noqa: E402
from models.style_loss_v3 import StyleFeatures, style_distance  # noqa: E402
from src.generate_v3 import CONDS, infill, parts_of, render  # noqa: E402
from src.eval_utils import CHORD_TONES, diff_ci, mean, seam_jumps  # noqa: E402

NLL_KEYS = ("nll", "mel", "acc", "vel", "seam")
SAMPLE_KEYS = ("mel_acc", "mel_acc_pc", "on_prec", "on_rec", "vel_mae", "chord", "gt_chord", "jump", "gt_jump",
               "gram", "spec", "cqt")


def flags(B, cond, device):
    """將條件名稱 (`none`/`chord`/`hum`/`both`) 轉為批次布林張量 `(chord_on, hum_on)`。"""
    c, h = CONDS[cond]
    return torch.full((B,), c, device=device), torch.full((B,), h, device=device)


def unpack(batch, device):
    """將 dataloader batch 的五個核心張量搬移到目標運算裝置。"""
    return [batch[k].to(device) for k in ("x", "target", "mask", "chord", "hum")]


@torch.no_grad()
def nll_rows(model, loader, device, cond):
    """每個視窗的 (−log p 總和, 格數)：nll（四個 stream 相加）、mel、acc（bass + harm）、vel、seam（遮罩頭尾各一拍）。"""
    model.eval()
    rows = {k: [] for k in NLL_KEYS}
    for batch in loader:
        x, target, mask, chord, hum = unpack(batch, device)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            logits = model(x, mask, chord, hum, *flags(x.size(0), cond, device))
        per = torch.stack([F.cross_entropy(lg.float().transpose(1, 2), target[..., k], reduction="none")
                           for k, lg in enumerate(logits)], -1)
        pos = mask.cumsum(1)
        length = mask.sum(1, keepdim=True)
        seam = mask & ((pos <= STEPS_PER_BEAT) | (pos > length - STEPS_PER_BEAT))
        vals = {"nll": per.sum(-1), "mel": per[..., MEL], "acc": per[..., BASS] + per[..., HARM],
                "vel": per[..., VEL], "seam": per.sum(-1)}
        for k, v in vals.items():
            sel = seam if k == "seam" else mask
            rows[k] += torch.stack([(v * sel).sum(1), sel.sum(1)], 1).tolist()
    return {k: np.array(v, float) for k, v in rows.items()}


# ---------------------------------------------------------------- 取樣後的指標

def sounding(col):
    """將單音格點序列 `(T,)` 展開成逐格發聲中的 MIDI pitch（延音 HOLD 繼承前音，休止 REST 記為 -1）。"""
    out, cur = np.full(len(col), -1), -1
    for t, tok in enumerate(col):
        if tok < HOLD:
            cur = int(tok)
        elif tok == REST:
            cur = -1
        out[t] = cur
    return out


def onset_pcs(row):
    """收集單格 `(mel, bass, harm, vel)` 中所有起音的音級 (0–11) 列表。"""
    pcs = [int(row[MEL]) % 12] if row[MEL] < HOLD else []
    pcs += [int(row[BASS]) % 12] if row[BASS] < HOLD else []
    pcs += [pc for pc in range(12) if row[HARM] >> pc & 1]
    return pcs


def chord_tone_ratio(seq, mask, chord):
    """計算遮罩區所有起音中屬於該小節和弦組成音的比例 `(命中數, 總起音數)`。"""
    hits = n = 0
    for t in np.flatnonzero(mask):
        root, quality = chord[t // STEPS_PER_BAR][:2]
        if quality == 0:
            continue
        tones = CHORD_TONES[QUALITIES[quality]]
        for pc in onset_pcs(seq[t]):
            hits += (pc - root) % 12 in tones
            n += 1
    return hits, n


def window_metrics(gen, tgt, mask, chord):
    """一個視窗的 {指標: (分子, 分母)}（不含風格距離與 CQT）。"""
    m = mask
    sg, st = sounding(gen[:, MEL])[m], sounding(tgt[:, MEL])[m]
    same_pc = (sg == st) | ((sg >= 0) & (st >= 0) & (sg % 12 == st % 12))
    on_g, on_t = gen[m, MEL] < HOLD, tgt[m, MEL] < HOLD
    tp = (on_g & on_t & (gen[m, MEL] == tgt[m, MEL])).sum()
    both = has_onset(gen[m]) & has_onset(tgt[m])
    vd = np.abs(vel_center(gen[m, VEL][both]) - vel_center(tgt[m, VEL][both]))
    return {"mel_acc": ((sg == st).sum(), m.sum()), "mel_acc_pc": (same_pc.sum(), m.sum()),
            "on_prec": (tp, on_g.sum()), "on_rec": (tp, on_t.sum()), "vel_mae": (vd.sum(), both.sum()),
            "chord": chord_tone_ratio(gen, m, chord), "gt_chord": chord_tone_ratio(tgt, m, chord),
            "jump": seam_jumps(gen[:, MEL], m), "gt_jump": seam_jumps(tgt[:, MEL], m)}


def cqt_distance(gen, tgt, mask, bpm=90.0):
    """遮罩區（前後各加一拍）渲染成音訊後的 log-CQT 平均絕對差。"""
    import librosa
    from src.generate_v3 import SR
    idx = np.flatnonzero(mask)
    lo, hi = max(0, idx[0] - STEPS_PER_BAR), min(len(mask), idx[-1] + 1 + STEPS_PER_BAR)
    feats = []
    for seq in (gen, tgt):
        audio = render(parts_of(seq[lo:hi]), bpm, hi - lo)
        C = np.abs(librosa.cqt(audio, sr=SR, hop_length=512, n_bins=84, fmin=librosa.note_to_hz("C1")))
        feats.append(np.log1p(100 * C / max(C.max(), 1e-9)))
    step = 60 / bpm / STEPS_PER_BEAT * SR / 512
    a, b = int((idx[0] - lo - STEPS_PER_BEAT) * step), int((idx[-1] + 1 - lo + STEPS_PER_BEAT) * step)
    n = min(feats[0].shape[1], feats[1].shape[1], b)
    return float(np.abs(feats[0][:, a:n] - feats[1][:, a:n]).mean())


@torch.no_grad()
def sample_rows(model, loader, device, cond, feat, seed=0, temperature=0.8, n_cqt=0, style_w=16):
    """由左到右取樣整個遮罩區，回傳每個視窗的 {指標: (分子, 分母)}。"""
    gen_rng = torch.Generator(device).manual_seed(seed)
    rows = {k: [] for k in SAMPLE_KEYS}
    done = 0
    for batch in loader:
        x, target, mask, chord, hum = unpack(batch, device)
        out = infill(model, x, mask, chord, hum, *flags(x.size(0), cond, device), temperature, gen_rng)
        gram, spec = style_distance(feat, out, target, mask, style_w)
        for b, (g, t, m, c) in enumerate(zip(out.cpu().numpy(), target.cpu().numpy(), mask.cpu().numpy(),
                                              chord.cpu().numpy())):
            for k, v in window_metrics(g, t, m, c).items():
                rows[k].append(v)
            rows["gram"].append((gram[b].item(), 1))
            rows["spec"].append((spec[b].item(), 1))
            rows["cqt"].append((cqt_distance(g, t, m), 1) if done < n_cqt else (0.0, 0))
            done += 1
    return {k: np.array(v, float) for k, v in rows.items()}


# ---------------------------------------------------------------- 主程式

def songs_of(loader):
    return [item[0] for item in loader.dataset.items]


def show(label, d):
    lo, hi = d["ci95"]
    print(f"  {label:<46s} {d['diff']:+.4f}  [{lo:+.4f}, {hi:+.4f}]")
    return d


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rel", type=Path, required=True, help="主模型（φ_rel，λ > 0）")
    p.add_argument("--abs", type=Path, help="φ_abs 模型（H1、H3）")
    p.add_argument("--rel-lam0", type=Path, help="λ = 0 的 φ_rel 模型（ablation）")
    p.add_argument("--rel-hold", type=Path, help="H2：留出調訓練的 φ_rel")
    p.add_argument("--abs-hold", type=Path, help="H2：留出調訓練的 φ_abs")
    p.add_argument("--fit", type=Path, help="fit_degrade_v3.py 的 fit.json（取 σ*）")
    p.add_argument("--sigma", type=float, help="主表的退化強度；預設為 σ*，沒有 --fit 時為 1")
    p.add_argument("--sigmas", type=float, nargs="+", default=[0.0, 0.5, 1.0, 1.5, 2.0, 3.0], help="H4 掃描的 σ")
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--cqt", type=int, default=100, help="每個模型、條件算 CQT 距離的視窗數（0 = 不算）")
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--data-root", type=Path, default=DATA_ROOT)
    p.add_argument("--out", type=Path, help="結果 JSON，預設存在 --rel 旁邊")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    feat = StyleFeatures().to(device)
    models, cks = {}, {}
    for key in ("rel", "abs", "rel_lam0", "rel_hold", "abs_hold"):
        path = getattr(args, key)
        if path:
            models[key], cks[key] = load_model(path, device)
    theta = cks["rel"]["theta"]
    fit = json.loads(args.fit.read_text(encoding="utf-8")) if args.fit else None
    sigma_star = fit["sigma_star"] if fit else None
    sigma = args.sigma if args.sigma is not None else (sigma_star if sigma_star is not None else 1.0)
    report = {"split": args.split, "sigma": sigma, "sigma_star": sigma_star, "theta": theta,
              "models": {k: str(getattr(args, k)) for k in models}}

    def loader(**kw):
        base = dict(batch_size=args.batch_size, num_workers=args.workers, root=args.data_root, theta=theta)
        base.update(kw)
        base.setdefault("sigma", sigma)
        return make_loader(args.split, **base)

    print(f"split {args.split}，主表 σ = {sigma:.2f}" + (f"（σ* = {sigma_star:.2f}）" if sigma_star else ""))
    print("差值後方的 [ ] 為 95% CI（以歌為單位 bootstrap）；不含 0 才算有證據")

    # ---------------- 主表：每個模型 × 四種條件
    main_loader = loader()
    songs = songs_of(main_loader)
    print(f"\n== 主表：{len(songs)} 個視窗，{len(set(songs))} 首歌")
    nll, samp = {}, {}
    for key in ("rel", "abs", "rel_lam0"):
        if key not in models:
            continue
        for cond in CONDS:
            nll[key, cond] = nll_rows(models[key], main_loader, device, cond)
            samp[key, cond] = sample_rows(models[key], main_loader, device, cond, feat,
                                          temperature=args.temperature, n_cqt=args.cqt)
    head = ["NLL", "mel", "acc", "vel", "seam", "melAcc", "melPC", "onRec", "velMAE", "chord", "jump", "gram",
            "spec", "cqt"]
    print(f"  {'模型 / 條件':18s}" + "".join(f"{h:>8s}" for h in head))
    table = {}
    for (key, cond), rows in nll.items():
        s = samp[key, cond]
        r = {**{k: mean(v) for k, v in rows.items()}, **{k: mean(v) for k, v in s.items()}}
        table[f"{key}/{cond}"] = r
        vals = [r[k] for k in ("nll", "mel", "acc", "vel", "seam", "mel_acc", "mel_acc_pc", "on_rec", "vel_mae",
                               "chord", "jump", "gram", "spec", "cqt")]
        print(f"  {key + ' / ' + cond:18s}" + "".join(f"{v:8.3f}" for v in vals))
    any_s = next(iter(samp.values()))
    print(f"  {'原曲':16s}" + " " * 8 * 9 + f"{mean(any_s['gt_chord']):8.3f}{mean(any_s['gt_jump']):8.3f}")
    report["table"] = table

    # ---------------- H1
    print("\n== H1 和弦有資訊量：ΔNLL_c = NLL(·|∅) − NLL(·|c)")
    report["H1"] = {}
    for key in ("rel", "abs"):
        if key in models:
            for base, cond in (("none", "chord"), ("hum", "both")):
                report["H1"][f"{key}:{base}-{cond}"] = show(
                    f"φ_{key}：NLL({base}) − NLL({cond})（>0 支持）",
                    diff_ci(nll[key, base]["nll"], songs, nll[key, cond]["nll"], songs))

    # ---------------- H4：σ 掃描
    print("\n== H4 哼唱降低伴奏不確定性：ΔNLL_h^acc = NLL^acc(·|∅) − NLL^acc(·|h̃)，σ 越大越小")
    sigmas = sorted(set(args.sigmas) | ({round(sigma_star, 2)} if sigma_star is not None else set()))
    report["H4"] = {}
    model = models["rel"]
    for base, cond in (("none", "hum"), ("chord", "both")):
        ref = nll["rel", base]
        curve = []
        for sg in sigmas:
            ld = main_loader if abs(sg - sigma) < 1e-9 else loader(sigma=sg)
            rows = nll["rel", cond] if ld is main_loader else nll_rows(model, ld, device, cond)
            d = show(f"σ = {sg:4.2f}：NLL^acc({base}) − NLL^acc({cond})" + (" ← σ*" if sigma_star is not None
                                                                           and abs(sg - sigma_star) < 0.006 else ""),
                     diff_ci(ref["acc"], songs, rows["acc"], songs))
            dm = diff_ci(ref["mel"], songs, rows["mel"], songs)
            curve.append({"sigma": sg, "acc": d, "mel": dm})
        diffs = [c["acc"]["diff"] for c in curve]
        mono = all(b <= a + 1e-9 for a, b in zip(diffs, diffs[1:]))
        print(f"  單調下降：{'是' if mono else '否'}；旋律 ΔNLL^mel：" + ", ".join(f"{c['mel']['diff']:.3f}" for c in curve))
        report["H4"][f"{base}-{cond}"] = {"curve": curve, "monotone": mono}

    # ---------------- H2
    if "rel_hold" in models and "abs_hold" in models:
        hold = cks["rel_hold"]["holdout_keys"]
        if sorted(hold) != sorted(cks["abs_hold"]["holdout_keys"]):
            sys.exit("--rel-hold 與 --abs-hold 的留出調不同")
        print(f"\n== H2 相對編碼泛化：留出調 {hold}（0=C…11=B）")
        seen_l, unseen_l = loader(holdout_keys=hold), loader(holdout_keys=hold, keys="unseen")
        s_seen, s_un = songs_of(seen_l), songs_of(unseen_l)
        print(f"  看過的調 {len(s_seen)} 視窗／{len(set(s_seen))} 首；留出的調 {len(s_un)} 視窗／{len(set(s_un))} 首")
        report["H2"] = {}
        if len(set(s_un)) < 10:
            print("  注意：留出調的歌曲太少，信賴區間不可信")
        for cond in ("chord", "both"):
            r = {k: (nll_rows(models[k], seen_l, device, cond), nll_rows(models[k], unseen_l, device, cond))
                 for k in ("rel_hold", "abs_hold")} if s_un else {}
            if not r:
                print("  沒有留出調的視窗，略過")
                break
            for k in ("abs_hold", "rel_hold"):
                report["H2"][f"{k}:{cond}"] = show(f"{k} 退化 NLL(留出) − NLL(看過)，條件 {cond}",
                                                   diff_ci(r[k][1]["nll"], s_un, r[k][0]["nll"], s_seen))
            report["H2"][f"abs-rel:{cond}"] = show(
                f"φ_abs 退化 − φ_rel 退化，條件 {cond}（>0 支持 H2）",
                diff_ci(r["abs_hold"][1]["nll"], s_un, r["abs_hold"][0]["nll"], s_seen,
                        extra=(r["rel_hold"][1]["nll"], r["rel_hold"][0]["nll"])))
    else:
        print("\n== H2：需要 --rel-hold 與 --abs-hold，略過")

    # ---------------- H3
    if "abs" in models:
        cross = loader(cross_key=True)
        s_x = songs_of(cross)
        print(f"\n== H3 跨調接縫：{len(s_x)} 個視窗，{len(set(s_x))} 首歌")
        report["H3"] = {}
        if s_x:
            if len(set(s_x)) < 10:
                print("  注意：歌曲太少，信賴區間不可信")
            for cond in ("chord", "both"):
                rr = {k: nll_rows(models[k], cross, device, cond) for k in ("rel", "abs")}
                ss = {k: sample_rows(models[k], cross, device, cond, feat, temperature=args.temperature)
                      for k in ("rel", "abs")}
                report["H3"][f"seam:{cond}"] = show(f"接縫 NLL：φ_abs − φ_rel，條件 {cond}（>0 支持）",
                                                    diff_ci(rr["abs"]["seam"], s_x, rr["rel"]["seam"], s_x))
                report["H3"][f"chord:{cond}"] = show(f"和弦音比例：φ_rel − φ_abs，條件 {cond}（>0 支持）",
                                                     diff_ci(ss["rel"]["chord"], s_x, ss["abs"]["chord"], s_x))

    # ---------------- Ablation λ
    if "rel_lam0" in models:
        print("\n== Ablation：λ = 0 vs λ > 0（φ_rel，條件 both）")
        a, b = samp["rel_lam0", "both"], samp["rel", "both"]
        report["ablation"] = {k: show(f"{k}：λ=0 − λ>0（>0 表示風格 loss 讓取樣更接近原曲）",
                                      diff_ci(a[k], songs, b[k], songs)) for k in ("gram", "spec", "cqt")
                              if a[k][:, 1].sum() > 0}
        report["ablation"]["ce"] = show("L_CE：λ>0 − λ=0（≈0 或 <0 表示 L_CE 沒變差）",
                                        diff_ci(nll["rel", "both"]["nll"], songs, nll["rel_lam0", "both"]["nll"], songs))

    out = args.out or (args.rel if args.rel.is_dir() else args.rel.parent) / f"validation_v3_{args.split}.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"\n結果存到 {out}")


if __name__ == "__main__":
    main()
