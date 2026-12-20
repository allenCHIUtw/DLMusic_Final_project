"""v3 真人哼唱測試（圖 (A) 虛線框「測試：真人哼唱 RMVPE / pYIN → 量化到 16 分格點 → 取代 h̃」）。

HumTrans TEST 切分的真人哼唱 → pYIN → 量化到 16 分格 → h̃，接到 POP909 test 視窗的遮罩區（2 或 4 小節）。
哼唱和歌曲不同曲，沒有標準答案（(E)①），所以只用：
    哼唱吻合率   生成的旋律 vs 這段哼唱的 HumTrans MIDI 標註，取最佳整數移調後逐格發聲音高相同的比例
                 （hum_acc；hum_acc_pc 只比音級）。只評旋律有沒有跟著哼唱，不評伴奏
    無參考指標   和弦音比例、接縫跳進
    風格距離     遮罩區與「原曲該段」的 Gram／調變譜距離：原曲該段不是標準答案，只當伴奏風格的參考
    聽測         --listen N 輸出試聽網頁（原曲、真人哼唱錄音、生成結果）
同一批視窗再用擬哼唱 g(HumTrans MIDI; θ_g, σ*) 跑一次，看真人與模擬的落差（sim-to-real）。
「無哼唱」（條件 chord）的 hum_acc 是碰巧吻合的水準。

    python src/real_hum_v3.py runs/v3_rel_lam0.5_s0_thfit --fit runs/hum_fit_v3/fit.json --n 100 --listen 6
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataloader.hum_degrade_v3 import hum_features, simulate_hum  # noqa: E402
from dataloader.humtrans_v3 import HUMTRANS_ROOT, best_segment, hum_grid, list_pairs, load_audio  # noqa: E402
from dataloader.POPloader_v3 import DATA_ROOT, HOLD, MEL, STEPS_PER_BAR, POP909HumInfilling  # noqa: E402
from models.hum_chord_transformer_v3 import load_model  # noqa: E402
from models.style_loss_v3 import StyleFeatures, style_distance  # noqa: E402
from src.generate_v3 import (CONDS, infill, line_notes, parts_of, render, write_midi, write_page,  # noqa: E402
                             write_wav)
from src.eval_utils import diff_ci, mean, seam_jumps  # noqa: E402
from src.validate_v3 import chord_tone_ratio, sounding  # noqa: E402

RUNS = (("real", "hum"), ("real", "both"), ("sim", "hum"), ("sim", "both"), ("none", "chord"))
LABEL = {"real": "真人哼唱", "sim": "擬哼唱", "none": "無哼唱"}


def hum_acc(gen_mel, ref_tokens):
    """計算真人哼唱測試的核心指標 `hum_acc`（最佳整數移調下的逐格旋律發聲音高吻合率）與 `hum_acc_pc`（僅比對音級）。

    因為模型只接收去中位數後的相對音高輪廓，且 HumTrans 哼唱與 POP909 調性無關，
    故搜尋 `[-36, +36]` 半音移調中的最高吻合比例（分母為哼唱標註有聲格數）。
    """
    g, r = sounding(gen_mel), sounding(ref_tokens)
    both = (g >= 0) & (r >= 0)
    n = int((r >= 0).sum())
    if n == 0:
        return (0, 0), (0, 0)
    d = (g - r)[both]
    best = max((int((d == k).sum()) for k in range(-36, 37)), default=0)
    best_pc = max((int((d % 12 == k).sum()) for k in range(12)), default=0)
    return (best, n), (best_pc, n)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--fit", type=Path, help="fit.json：擬哼唱用 σ*（沒給時 σ = 1）")
    p.add_argument("--n", type=int, default=100, help="真人哼唱段數")
    p.add_argument("--f0", choices=["pyin", "crepe"], default="pyin")
    p.add_argument("--humtrans", type=Path, default=HUMTRANS_ROOT)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--listen", type=int, default=6, help="輸出幾組試聽")
    p.add_argument("--bpm", type=float, default=90)
    p.add_argument("--data-root", type=Path, default=DATA_ROOT)
    p.add_argument("--out", type=Path, help="預設 runs/real_hum_v3/<模型名稱>")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ck = load_model(args.checkpoint, device)
    theta = ck["theta"]
    sigma = json.loads(args.fit.read_text(encoding="utf-8"))["sigma_star"] if args.fit else 1.0
    out_dir = args.out or ROOT / "runs" / "real_hum_v3" / Path(args.checkpoint).name
    out_dir.mkdir(parents=True, exist_ok=True)

    # POP909 test 視窗，依遮罩長度分組
    ds = POP909HumInfilling("test", root=args.data_root, theta=theta, sigma=1.0, seed=args.seed)
    rng = np.random.default_rng(args.seed)
    pools = {m: [i for i in rng.permutation(len(ds)) if ds.items[i][3][1] == m] for m in ds.mask_bars}

    # 真人哼唱：量化到 16 分格，取 4 小節（太短就 2 小節）、MIDI 起音最多的區段
    pairs = []
    for name, wav, mid in list_pairs(args.humtrans, "TEST", max(200, 2 * args.n), args.seed):
        if len(pairs) >= args.n:
            break
        g = hum_grid(wav, mid, args.f0)
        for m in sorted(ds.mask_bars, reverse=True):
            s = best_segment(g["tokens"], g["pitch"], m * STEPS_PER_BAR)
            if s is not None and pools[m]:
                pairs.append((name, wav, g, s, m, int(pools[m].pop())))
                break
    print(f"{len(pairs)} 段真人哼唱配上 POP909 test 視窗（σ* = {sigma:.2f}，f0 = {args.f0}）")

    batch = {k: [] for k in ("x", "target", "mask", "chord", "real", "sim")}
    meta = []
    for name, wav, g, s, m, i in pairs:
        item = ds[i]
        L = m * STEPS_PER_BAR
        seg = g["tokens"][s:s + L]
        lead = next((int(t) for t in g["tokens"][:s][::-1] if t != HOLD), None) if s else None
        real = np.zeros((len(item["mask"]), 3), np.float32)
        real[item["mask"].numpy()] = hum_features(g["pitch"][s:s + L], g["onset"][s:s + L])
        sim = np.zeros_like(real)
        sim[item["mask"].numpy()] = hum_features(*simulate_hum(seg, theta, sigma, rng, lead_pitch=lead))
        for k in ("x", "target", "mask", "chord"):
            batch[k].append(item[k])
        batch["real"].append(torch.from_numpy(real))
        batch["sim"].append(torch.from_numpy(sim))
        meta.append({"name": name, "wav": wav, "seg": seg, "start": s, "m": m, "edges": g["edges"], "lag": g["lag"],
                     "song": ds.items[i][0], "bar": ds.items[i][2], "span": ds.items[i][3]})
    B = len(meta)
    tens = {k: torch.stack(v).to(device) for k, v in batch.items()}
    feat = StyleFeatures().to(device)
    gen = torch.Generator(device).manual_seed(args.seed)
    rows, outputs = {}, {}
    music = [mt["name"].split("_")[1] for mt in meta]       # 以曲目為重抽單位
    for src, cond in RUNS:
        hum = tens["sim" if src == "sim" else "real"]
        c, h = CONDS[cond]
        res = []
        for a in range(0, B, 64):
            sl = slice(a, a + 64)
            n = len(meta[sl])
            res.append(infill(model, tens["x"][sl], tens["mask"][sl], tens["chord"][sl], hum[sl],
                              torch.full((n,), c, device=device), torch.full((n,), h, device=device),
                              args.temperature, gen))
        seq = torch.cat(res)
        gram, spec = style_distance(feat, seq, tens["target"], tens["mask"])
        r = {k: [] for k in ("hum_acc", "hum_acc_pc", "chord", "jump", "gram", "spec", "gt_chord", "gt_jump")}
        for b, mt in enumerate(meta):
            q, msk = seq[b].cpu().numpy(), tens["mask"][b].cpu().numpy()
            tgt, chord = tens["target"][b].cpu().numpy(), tens["chord"][b].cpu().numpy()
            acc, acc_pc = hum_acc(q[msk, MEL], mt["seg"])
            r["hum_acc"].append(acc)
            r["hum_acc_pc"].append(acc_pc)
            r["chord"].append(chord_tone_ratio(q, msk, chord))
            r["gt_chord"].append(chord_tone_ratio(tgt, msk, chord))
            r["jump"].append(seam_jumps(q[:, MEL], msk))
            r["gt_jump"].append(seam_jumps(tgt[:, MEL], msk))
            r["gram"].append((gram[b].item(), 1))
            r["spec"].append((spec[b].item(), 1))
        rows[src, cond] = {k: np.array(v, float) for k, v in r.items()}
        outputs[src, cond] = seq.cpu().numpy()

    print(f"\n  {'哼唱 / 條件':16s}{'humAcc':>8s}{'humPC':>8s}{'chord':>8s}{'jump':>8s}{'gram':>8s}{'spec':>8s}")
    table = {}
    for (src, cond), r in rows.items():
        t = {k: mean(v) for k, v in r.items()}
        table[f"{src}/{cond}"] = t
        print(f"  {LABEL[src] + ' / ' + cond:14s}" + "".join(f"{t[k]:8.3f}" for k in
                                                          ("hum_acc", "hum_acc_pc", "chord", "jump", "gram", "spec")))
    r0 = rows["real", "both"]
    print(f"  {'原曲該段':12s}{'':16s}{mean(r0['gt_chord']):8.3f}{mean(r0['gt_jump']):8.3f}")
    print("\n差值與 95% CI（以 HumTrans 曲目為單位 bootstrap）")
    comp = {}
    for (a, b), label in (((("real", "both"), ("none", "chord")), "humAcc：真人哼唱 − 無哼唱（>0：有跟著哼唱）"),
                          ((("sim", "both"), ("real", "both")), "humAcc：擬哼唱 − 真人哼唱（sim-to-real 落差）")):
        d = diff_ci(rows[a]["hum_acc"], music, rows[b]["hum_acc"], music)
        comp[label] = d
        print(f"  {label:44s} {d['diff']:+.4f}  [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]")
    (out_dir / "real_hum.json").write_text(json.dumps(
        {"sigma_star": sigma, "f0": args.f0, "n": B, "table": table, "comparisons": comp,
         "pairs": [{k: v for k, v in mt.items() if k in ("name", "start", "m", "song", "bar", "lag")} for mt in meta]},
        indent=2, ensure_ascii=False, default=float), encoding="utf-8")

    # 試聽
    clips = []
    for b, mt in enumerate(meta[:args.listen]):
        a, m = mt["span"]
        lo, hi = max(0, a - 2), min(ds.n_bars, a + m + 2)
        span = slice(lo * STEPS_PER_BAR, hi * STEPS_PER_BAR)
        n_steps = (hi - lo) * STEPS_PER_BAR
        base = f"{b:02d}_{mt['name']}_song{mt['song']}"
        files = []
        y = load_audio(mt["wav"])
        t0, t1 = mt["edges"][mt["start"]] + mt["lag"], mt["edges"][mt["start"] + m * STEPS_PER_BAR] + mt["lag"]
        from src.generate_v3 import SR
        import librosa
        clip = librosa.resample(y[int(max(t0, 0) * 16000):int(t1 * 16000)], orig_sr=16000, target_sr=SR)
        write_wav(out_dir / f"{base}_hum_audio.wav", clip)
        files.append(("真人哼唱錄音（原速）", f"{base}_hum_audio"))
        ref = [("HUM_MIDI", line_notes(mt["seg"], np.full(len(mt["seg"]), 5)), 1.0)]
        write_midi(out_dir / f"{base}_hum_midi.mid", ref, args.bpm)
        write_wav(out_dir / f"{base}_hum_midi.wav", render(ref, args.bpm, len(mt["seg"])))
        files.append(("哼唱的 HumTrans 標註（參考）", f"{base}_hum_midi"))
        versions = [("原曲", "original", tens["target"][b].cpu().numpy())]
        versions += [(f"{LABEL[src]}／{cond}", f"{src}_{cond}", outputs[src, cond][b]) for src, cond in RUNS]
        for label, key, seq in versions:
            parts = parts_of(seq[span])
            write_midi(out_dir / f"{base}_{key}.mid", parts, args.bpm)
            write_wav(out_dir / f"{base}_{key}.wav", render(parts, args.bpm, n_steps))
            files.append((label, f"{base}_{key}"))
        clips.append((f"{mt['name']} → POP909 歌曲 {mt['song']} 第 {mt['bar'] + a} 小節起，遮罩 {m} 小節", files))
    if clips:
        write_page(out_dir / "index.html", clips, title="v3 真人哼唱測試",
                   note="哼唱和歌曲不同曲，沒有標準答案。生成結果的遮罩區應跟著哼唱的旋律走向，調性與伴奏跟著原曲前後文。")
    print(f"\n結果寫在 {out_dir}（real_hum.json、index.html）")


if __name__ == "__main__":
    main()
