"""v3 Demo：原曲 → 切除中段 → 用多種哼唱補回（試聽網頁）。

每個片段輸出：
    1. 原曲（POP909 test）
    2. 切除後（遮罩區靜音）
    3. 補全（條件：和弦＋哼唱），哼唱有多種風格：
         乾淨哼唱   σ = 0：原曲旋律本身，只拿掉絕對音高
         一般哼唱   σ = σ*（HumTrans 估計的真人等效強度）
         走音哼唱   σ = 2.5：大量走音、漏音、節奏抖動
         真人哼唱   HumTrans TEST 的一段錄音（不同曲，等於「哼一段新旋律」）
         不哼       只給和弦（對照）
       每種哼唱也附上哼唱本身（擬哼唱以合成音播放；真人哼唱附原始錄音）。

    python src/demo_v3.py runs/v3_rel_lam0.5_s0_thfit --fit runs/hum_fit_v3/fit.json --n 4
    → 用瀏覽器打開 runs/demo_v3/index.html
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataloader.hum_degrade_v3 import hum_features  # noqa: E402
from dataloader.humtrans_v3 import best_segment, hum_grid, list_pairs, load_audio  # noqa: E402
from dataloader.POPloader_v3 import (DATA_ROOT, HOLD, MEL, NO_HARM, NO_VEL, REST, STEPS_PER_BAR,  # noqa: E402
                                     POP909HumInfilling)
from models.hum_chord_transformer_v3 import load_model  # noqa: E402
from src.generate_v3 import SR, hum_notes, infill, parts_of, render, write_midi, write_page, write_wav  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--fit", type=Path, help="fit.json（取 σ*；沒給用 1）")
    p.add_argument("--n", type=int, default=4)
    p.add_argument("--heavy", type=float, default=2.5, help="走音哼唱的 σ")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--context", type=int, default=2, help="遮罩前後各播幾小節")
    p.add_argument("--bpm", type=float, default=90)
    p.add_argument("--data-root", type=Path, default=DATA_ROOT)
    p.add_argument("--out", type=Path, default=ROOT / "runs" / "demo_v3")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ck = load_model(args.checkpoint, device)
    sigma_star = json.loads(args.fit.read_text(encoding="utf-8"))["sigma_star"] if args.fit else 1.0
    # 預設比較三種擬哼唱強度：乾淨 (0)、一般真人等效 (σ*)、重度走音 (2.5)
    styles = [("乾淨哼唱（σ = 0）", "clean", 0.0), (f"一般哼唱（σ* = {sigma_star:.2f}）", "typical", sigma_star),
              (f"走音哼唱（σ = {args.heavy:g}）", "heavy", args.heavy)]
    # 同一個 seed → 同一批視窗與遮罩，只有哼唱的退化強度不同
    sets = {key: POP909HumInfilling("test", root=args.data_root, theta=ck["theta"], sigma=s, seed=args.seed)
            for _, key, s in styles}
    ds = sets["clean"]
    picks = [int(i) for i in np.random.default_rng(args.seed).choice(len(ds), args.n, replace=False)]

    # 真人哼唱：每個片段配一段遮罩長度相同的 HumTrans TEST 錄音
    humtrans = iter(list_pairs(split="TEST", limit=200, seed=args.seed + 7))

    def real_hum(n_steps):
        for name, wav, mid in humtrans:
            g = hum_grid(wav, mid)
            s = best_segment(g["tokens"], g["pitch"], n_steps)
            if s is not None:
                return name, wav, g, s
        return None

    args.out.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator(device).manual_seed(args.seed)
    off = torch.zeros(1, dtype=torch.bool, device=device)
    on = torch.ones(1, dtype=torch.bool, device=device)
    clips = []
    for i in picks:
        sid, _, bar, (a, m) = ds.items[i]
        L = m * STEPS_PER_BAR
        lo, hi = max(0, a - args.context), min(ds.n_bars, a + m + args.context)
        span = slice(lo * STEPS_PER_BAR, hi * STEPS_PER_BAR)
        n_steps = (hi - lo) * STEPS_PER_BAR
        shift = (a - lo) * STEPS_PER_BAR
        base = f"song{sid}_bar{bar}"
        files = []

        def emit(label, key, parts):
            write_midi(args.out / f"{base}_{key}.mid", parts, args.bpm)
            write_wav(args.out / f"{base}_{key}.wav", render(parts, args.bpm, n_steps))
            files.append((label, f"{base}_{key}"))

        item = {k: v.to(device) for k, v in ds[i].items()}
        x, target, mask, chord = (item[k][None] for k in ("x", "target", "mask", "chord"))
        msk = mask[0].cpu().numpy()
        tgt = target[0].cpu().numpy()
        cut = tgt.copy()
        cut[msk] = [REST, REST, NO_HARM, NO_VEL]
        emit("① 原曲", "original", parts_of(tgt[span]))
        emit("② 切除後（中段靜音）", "cut", parts_of(cut[span]))

        mel = tgt[msk, MEL]
        ref = float(np.median(mel[mel < HOLD])) if (mel < HOLD).any() else 67.0
        hums = []
        for label, key, _ in styles:
            feat = sets[key][i]["hum"]
            hums.append((label, key, feat))
            notes = [(s + shift, n, pch, v) for s, n, pch, v in hum_notes(feat[msk].numpy(), ref)]
            emit(f"   {label}：哼唱本身", f"hum_{key}", [("HUM", notes, 1.0)])
        rh = real_hum(L)
        if rh:
            name, wav, g, s = rh
            feat = torch.zeros_like(item["hum"].cpu())
            feat[mask[0].cpu()] = torch.from_numpy(hum_features(g["pitch"][s:s + L], g["onset"][s:s + L]))
            hums.append((f"真人哼唱（HumTrans {name}，不同曲）", "real", feat))
            y = load_audio(wav)
            t0, t1 = g["edges"][s] + g["lag"], g["edges"][s + L] + g["lag"]
            import librosa
            clip = librosa.resample(y[int(max(t0, 0) * 16000):int(t1 * 16000)], orig_sr=16000, target_sr=SR)
            write_wav(args.out / f"{base}_hum_real_audio.wav", clip)
            files.append((f"   真人哼唱：原始錄音（原速）", f"{base}_hum_real_audio"))

        for label, key, feat in hums:
            out = infill(model, x, mask, chord, feat[None].to(device), on, on, args.temperature, gen)[0].cpu().numpy()
            emit(f"③ 補全：{label}", f"fill_{key}", parts_of(out[span]))
        out = infill(model, x, mask, chord, item["hum"][None], on, off, args.temperature, gen)[0].cpu().numpy()
        emit("③ 補全：不哼（只給和弦，對照）", "fill_nohum", parts_of(out[span]))

        sec = 60 / args.bpm * 4
        head = f"歌曲 {sid}：切除 {(a - lo) * sec:.1f}–{(a + m - lo) * sec:.1f} 秒（{m} 小節）後補回"
        clips.append((head, files))
        print(head)
    write_page(args.out / "index.html", clips, title="Hum-to-Inpaint v3 Demo",
               note="先聽原曲與切除後的版本，再比較不同哼唱補回的結果。哼唱只決定旋律走向；"
                    "調性、和聲與伴奏由前後文和和弦決定。真人哼唱來自不同歌曲，等於用哼唱寫一段新旋律。")
    print(f"用瀏覽器打開 {args.out / 'index.html'}")


if __name__ == "__main__":
    main()
