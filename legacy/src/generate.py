"""把補全結果變成可以聽的 WAV / MIDI，並產生網頁播放器。

    python src/generate.py runs/none_s0                                   # 單一模型
    python src/generate.py runs/none_s0 runs/abs_s0 runs/rel_s0 --n 5     # 並排比較
    python src/generate.py runs/none_s0 runs/v2_abs_s0 --guidance 2       # v2：CFG，λ 越大越貼和弦

隨機抽 n 個片段，用瀏覽器打開 runs/listen/index.html 即可播放。
伴奏是依 POP909 和弦標註彈的柱式和弦，每個版本都一樣，只有遮罩區的旋律不同。
"""
import argparse
import html
import sys
from pathlib import Path

import mido
import numpy as np
import torch
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataloader.POPloader import (DATA_ROOT, HOLD, QUALITIES, REST, STEPS_PER_BAR,
                                  STEPS_PER_BEAT, POP909Infilling)
from Models.adapter import ChordAdapterModel
from src.validate import CHORD_TONES, NAMES, load_model

SR = 22050
CHORD_BASE = 48     # 伴奏和弦根音放在 C3 起的八度


@torch.no_grad()
def infill(model, x, mask, chord, temperature, seed, guidance=1.0):
    """由左到右逐格抽樣遮罩區。已生成的音會成為後面的上下文，所以比一次抽完連貫。

    guidance 只對 v2 adapter 有效：logits = ℓ_Ⓐ + λ (ℓ_和弦 − ℓ_Ⓐ)。
    """
    model.eval()
    kw = {"guidance": guidance} if isinstance(model, ChordAdapterModel) else {}
    gen = torch.Generator().manual_seed(seed)
    seq = x.clone()
    for t in mask.nonzero().flatten().tolist():
        logits = model(seq[None], mask[None], chord[None], **kw)[0, t] / temperature
        if seq[t - 1] == REST:      # 休止之後不能接延音
            logits[HOLD] = -torch.inf
        seq[t] = torch.multinomial(logits.softmax(-1), 1, generator=gen)
    return seq


def melody_notes(seq):
    """token 序列 -> [(起始格, 長度格, pitch)]"""
    notes, current = [], None
    for t, tok in enumerate(list(seq) + [REST]):
        if tok == HOLD:
            continue
        if current is not None:
            notes.append((current[0], t - current[0], current[1]))
        current = (t, int(tok)) if tok < HOLD else None
    return notes


def chord_notes(chord):
    notes = []
    for k, (root, quality, *_) in enumerate(chord):
        if quality != 0:
            notes += [(k * STEPS_PER_BAR, STEPS_PER_BAR, CHORD_BASE + int(root) + i)
                      for i in CHORD_TONES[QUALITIES[quality]]]
    return notes


def write_midi(path, parts, bpm):
    """parts: [(名稱, notes, velocity)]"""
    mid = mido.MidiFile(ticks_per_beat=480)
    tick = 480 // STEPS_PER_BEAT
    for ch, (name, notes, velocity) in enumerate(parts):
        track = mid.add_track(name)
        if ch == 0:
            track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm)))
        events = []
        for start, length, pitch in notes:
            events += [((start + length) * tick, 0, pitch), (start * tick, velocity, pitch)]
        now = 0
        for when, vel, pitch in sorted(events):     # 同一時間先放開再按下
            track.append(mido.Message("note_on", channel=ch, note=pitch, velocity=vel, time=when - now))
            now = when
    mid.save(path)


def write_wav(path, parts, bpm, n_steps):
    """簡單的加法合成：衰減的泛音，聽起來像電鋼琴。"""
    step = 60 / bpm / STEPS_PER_BEAT
    audio = np.zeros(int((n_steps * step + 1.0) * SR))
    for _, notes, velocity in parts:
        for start, length, pitch in notes:
            t = np.arange(int((length * step + 0.15) * SR)) / SR
            freq = 440 * 2 ** ((pitch - 69) / 12)
            tone = sum(0.5 ** h * np.sin(2 * np.pi * freq * (h + 1) * t) * np.exp(-(1.5 + h) * t)
                       for h in range(5) if freq * (h + 1) < SR / 2)
            tone *= np.minimum(t / 0.005, 1) * np.clip((t[-1] - t) / 0.15, 0, 1)    # attack / release
            s = int(start * step * SR)
            audio[s:s + len(t)] += tone * velocity / 127
    audio *= 0.9 / max(np.abs(audio).max(), 1e-9)
    wavfile.write(path, SR, (audio * 32767).astype(np.int16))


def write_page(path, clips):
    rows = []
    for title, files in clips:
        players = "".join(
            f'<tr><td>{html.escape(label)}</td><td><audio controls preload="none" src="{f}.wav"></audio></td>'
            f'<td><a href="{f}.mid">MIDI</a></td></tr>' for label, f in files)
        rows.append(f"<h2>{html.escape(title)}</h2><table>{players}</table>")
    path.write_text(f"""<!doctype html><html lang="zh-Hant"><meta charset="utf-8">
<meta name="viewport" content="width=device-width"><title>和弦條件式補全試聽</title>
<style>body{{font-family:sans-serif;max-width:720px;margin:2em auto;padding:0 1em}}
h2{{font-size:1.05em;margin-top:2em}} td{{padding:.2em .8em .2em 0}}</style>
<h1>和弦條件式補全試聽</h1>
<p>每段只有標示的秒數範圍不同，其餘旋律與伴奏都一樣。</p>{"".join(rows)}
<script>addEventListener("play",e=>document.querySelectorAll("audio").forEach(a=>a!==e.target&&a.pause()),true)</script>
</html>""", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoints", type=Path, nargs="+", help="run 資料夾或 .pt，可給 1–3 個條件")
    p.add_argument("--n", type=int, default=3, help="片段數")
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--seed", type=int, default=0, help="抽片段與抽樣用的種子，換一個就有不同結果")
    p.add_argument("--temperature", type=float, default=0.8, help="越低越保守")
    p.add_argument("--context", type=int, default=4, help="遮罩前後各播幾個小節")
    p.add_argument("--bpm", type=float, default=90)
    p.add_argument("--guidance", type=float, default=1.0, help="v2 的 CFG λ；1 = 不加強，>1 更貼和弦")
    p.add_argument("--no-chords", action="store_true", help="只要旋律，不要伴奏")
    p.add_argument("--data-root", type=Path, default=DATA_ROOT)
    p.add_argument("--out", type=Path, default=ROOT / "runs" / "listen")
    args = p.parse_args()

    models = {}
    for path in args.checkpoints:   # 量很小，用 CPU 就夠
        model, ck = load_model(path, "cpu")
        models[ck["model_args"]["cond"]] = model
    models = {c: models[c] for c in NAMES if c in models}

    ds = POP909Infilling(args.split, root=args.data_root)
    picks = np.random.default_rng(args.seed).choice(len(ds), min(args.n, len(ds)), replace=False)
    args.out.mkdir(parents=True, exist_ok=True)
    clips = []
    for i in map(int, picks):
        sid, _, bar, (a, m) = ds.items[i]
        item = ds[i]
        x, target, mask, chord = (item[k] for k in ("x", "target", "mask", "chord"))
        versions = [("原曲", "original", target), ("挖空（輸入）", "masked", target.masked_fill(mask, REST))]
        versions += [(f"補全 {NAMES[c]}", c, infill(net, x, mask, chord, args.temperature, args.seed, args.guidance))
                     for c, net in models.items()]

        lo, hi = max(0, a - args.context), min(ds.n_bars, a + m + args.context)
        sec = 60 / args.bpm * STEPS_PER_BAR / STEPS_PER_BEAT
        title = f"歌曲 {sid}，補全 {(a - lo) * sec:.1f}–{(a + m - lo) * sec:.1f} 秒（{m} 小節）"
        files = []
        for label, key, seq in versions:
            parts = [("MELODY", melody_notes(seq[lo * STEPS_PER_BAR:hi * STEPS_PER_BAR].tolist()), 100)]
            if not args.no_chords:
                parts.append(("CHORDS", chord_notes(chord[lo:hi].tolist()), 30))
            name = f"{args.split}{sid}_bar{bar}_{key}"
            write_midi(args.out / f"{name}.mid", parts, args.bpm)
            write_wav(args.out / f"{name}.wav", parts, args.bpm, (hi - lo) * STEPS_PER_BAR)
            files.append((label, name))
        clips.append((title, files))
        print(title)
    write_page(args.out / "index.html", clips)
    print(f"用瀏覽器打開 {args.out / 'index.html'}")


if __name__ == "__main__":
    main()
