"""v3 生成與試聽：把補全結果渲染成 MIDI / WAV，並產生網頁播放器。

    python src/generate_v3.py runs/v3_rel_lam0.5_s0_thfit --n 4                   # 四種條件並排
    python src/generate_v3.py runs/v3_rel_lam0.5_s0_thfit runs/v3_rel_lam0_s0_thfit --conds both --n 4

每個片段：原曲、挖空、擬哼唱（以原曲旋律的音域播放，只當參考），以及每個模型在各條件下的補全。
補全由左到右逐格抽樣（和 v1 的 generate.py 相同）：已抽出的格會成為後面的上下文。
四個聲部：旋律（鋼琴音色、較響）、低音、和聲（音級集合以 G3–F#4 的密集排列彈出，延續到下一個和聲起音，
最多半小節），力度取自 vel stream。用瀏覽器打開 runs/listen_v3/index.html 即可播放。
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
from dataloader.POPloader_v3 import (BASS, DATA_ROOT, HARM, HOLD, MEL, NO_HARM, NO_VEL, REST,  # noqa: E402
                                     STEPS_PER_BAR, STEPS_PER_BEAT, VEL, POP909HumInfilling, vel_center)
from models.hum_chord_transformer_v3 import load_model  # noqa: E402

SR = 22050
HARM_LOW = 55          # 和聲音級放在 G3–F#4
HARM_MAX_LEN = 8
CONDS = {"none": (False, False), "chord": (True, False), "hum": (False, True), "both": (True, True)}
COND_NAMES = {"none": "無條件", "chord": "和弦", "hum": "哼唱", "both": "和弦＋哼唱"}


@torch.no_grad()
def infill(model, x, mask, chord, hum, chord_on, hum_on, temperature=0.8, gen=None):
    """由左到右逐格自回歸抽樣填補遮罩區（每次迭代同時採樣批次中每筆資料的第 j 個遮罩格）。

    注意：訓練時遮罩區整段同時為 MASK，推論時採由左到右逐格填入並作為後續格點上下文，
    這是目前已知的 train/inference mismatch（詳見 docs/experiments_and_limitations.md）。

    硬性合法性約束：
    - 休止符 (REST) 之後不可直接接延音 (HOLD)
    - 若 mel/bass/harm 任一聲部有起音，力度 vel 不可抽到 NO_VEL；若全無起音，強制為 NO_VEL
    """
    model.eval()
    device = x.device
    seq = x.clone()
    pos = mask.cumsum(1) - 1
    for j in range(int(mask.sum(1).max())):
        sel = mask & (pos == j)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(seq, mask, chord, hum, chord_on, hum_on, select=sel)
        b, t = sel.nonzero(as_tuple=True)
        prev = seq[b, t - 1]
        out = []
        for k in (MEL, BASS, HARM):
            lg = logits[k].float() / temperature
            if k != HARM:
                # 若前一格為 REST，遮蔽 HOLD 避免產生孤立無頭延音
                lg[:, HOLD] = torch.where(prev[:, k] == REST, -torch.inf, lg[:, HOLD])
            out.append(torch.multinomial(lg.softmax(-1), 1, generator=gen).squeeze(1))
        onset = (out[0] < HOLD) | (out[1] < HOLD) | (out[2] != NO_HARM)
        lg = logits[VEL].float() / temperature
        lg[:, NO_VEL] = torch.where(onset, -torch.inf, lg[:, NO_VEL])
        v = torch.multinomial(lg.softmax(-1), 1, generator=gen).squeeze(1)
        seq[b, t] = torch.stack([*out, torch.where(onset, v, NO_VEL)], -1)
    return seq


# ---------------------------------------------------------------- token -> 音符

def line_notes(col, vel):
    """單音聲部 -> [(起始格, 長度, pitch, velocity)]"""
    notes, cur = [], None
    for t, tok in enumerate(list(col) + [REST]):
        if tok == HOLD:
            continue
        if cur is not None:
            notes.append((cur[0], t - cur[0], cur[1], cur[2]))
        cur = (t, int(tok), _vel(vel, t)) if tok < HOLD else None
    return notes


def harm_notes(col, vel):
    """將 12-bit 和聲音級序列解碼為密集排列（G3–F#4）的伴奏音符列表，長度延伸至下一個起音或半小節。"""
    onsets = [t for t, h in enumerate(col) if h != NO_HARM]
    notes = []
    for i, t in enumerate(onsets):
        end = min(onsets[i + 1] if i + 1 < len(onsets) else len(col), t + HARM_MAX_LEN)
        for pc in range(12):
            if col[t] >> pc & 1:
                notes.append((t, end - t, HARM_LOW + (pc - HARM_LOW) % 12, _vel(vel, t)))
    return notes


def _vel(vel, t):
    return int(vel_center(vel[t])) if t < len(vel) and vel[t] < NO_VEL else 80


def parts_of(seq, with_acc=True):
    """(T, 4) token -> [(名稱, notes, 音量比例)]"""
    seq = np.asarray(seq)
    v = seq[:, VEL]
    parts = [("MELODY", line_notes(seq[:, MEL], v), 1.0)]
    if with_acc:
        parts += [("BASS", line_notes(seq[:, BASS], v), 0.7), ("HARM", harm_notes(seq[:, HARM], v), 0.45)]
    return parts


def hum_notes(feat, ref_pitch):
    """擬哼唱特徵 (L, 3) -> 參考用的單音音符（以 ref_pitch 為中心，四捨五入到半音）。"""
    notes, cur = [], None
    for t, (rel, voiced, onset) in enumerate(list(feat) + [(0, 0, 0)]):
        p = int(round(ref_pitch + rel)) if voiced else None
        if cur and (p is None or onset or p != cur[2]):
            notes.append((cur[0], t - cur[0], cur[2], 90))
            cur = None
        if p is not None and cur is None:
            cur = [t, 0, p]
    return notes


# ---------------------------------------------------------------- 輸出

def write_midi(path, parts, bpm):
    """將多聲部音符列表匯出為多軌標準 MIDI 檔。"""
    mid = mido.MidiFile(ticks_per_beat=480)
    tick = 480 // STEPS_PER_BEAT
    for ch, (name, notes, scale) in enumerate(parts):
        track = mid.add_track(name)
        if ch == 0:
            track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm)))
        events = []
        for start, length, pitch, vel in notes:
            v = max(1, min(127, int(vel * scale)))
            events += [((start + length) * tick, 0, pitch), (start * tick, v, pitch)]
        now = 0
        for when, v, pitch in sorted(events):
            track.append(mido.Message("note_on", channel=ch, note=pitch, velocity=v, time=when - now))
            now = when
    mid.save(path)


def render(parts, bpm, n_steps):
    """加法合成（衰減泛音，像電鋼琴），回傳 float32 音訊。"""
    step = 60 / bpm / STEPS_PER_BEAT
    audio = np.zeros(int((n_steps * step + 1.0) * SR))
    for _, notes, scale in parts:
        for start, length, pitch, vel in notes:
            t = np.arange(int((length * step + 0.15) * SR)) / SR
            freq = 440 * 2 ** ((pitch - 69) / 12)
            tone = sum(0.5 ** h * np.sin(2 * np.pi * freq * (h + 1) * t) * np.exp(-(1.5 + h) * t)
                       for h in range(5) if freq * (h + 1) < SR / 2)
            tone *= np.minimum(t / 0.005, 1) * np.clip((t[-1] - t) / 0.15, 0, 1)
            s = int(start * step * SR)
            audio[s:s + len(t)] += tone * vel / 127 * scale
    return audio.astype(np.float32)


def write_wav(path, audio):
    audio = audio * 0.9 / max(np.abs(audio).max(), 1e-9)
    wavfile.write(path, SR, (audio * 32767).astype(np.int16))


def write_page(path, clips, title="v3 哼唱＋和弦條件式補全試聽", note=""):
    rows = []
    for head, files in clips:
        players = "".join(
            f'<tr><td>{html.escape(label)}</td><td><audio controls preload="none" src="{f}.wav"></audio></td>'
            f'<td>{"" if f.endswith("_hum_audio") else f"<a href={chr(34)}{f}.mid{chr(34)}>MIDI</a>"}</td></tr>'
            for label, f in files)
        rows.append(f"<h2>{html.escape(head)}</h2><table>{players}</table>")
    path.write_text(f"""<!doctype html><html lang="zh-Hant"><meta charset="utf-8">
<meta name="viewport" content="width=device-width"><title>{html.escape(title)}</title>
<style>body{{font-family:sans-serif;max-width:760px;margin:2em auto;padding:0 1em}}
h2{{font-size:1.05em;margin-top:2em}} td{{padding:.2em .8em .2em 0}}</style>
<h1>{html.escape(title)}</h1><p>{html.escape(note)}</p>{"".join(rows)}
<script>addEventListener("play",e=>document.querySelectorAll("audio").forEach(a=>a!==e.target&&a.pause()),true)</script>
</html>""", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoints", type=Path, nargs="+")
    p.add_argument("--conds", nargs="+", choices=list(CONDS), default=["none", "chord", "hum", "both"])
    p.add_argument("--n", type=int, default=4)
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--sigma", type=float, default=1.0, help="擬哼唱的退化強度")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--context", type=int, default=2, help="遮罩前後各播幾小節")
    p.add_argument("--bpm", type=float, default=90)
    p.add_argument("--data-root", type=Path, default=DATA_ROOT)
    p.add_argument("--out", type=Path, default=ROOT / "runs" / "listen_v3")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    models = []
    for path in args.checkpoints:
        model, ck = load_model(path, device)
        models.append((Path(path).name, model, ck))
    theta = models[0][2]["theta"]
    ds = POP909HumInfilling(args.split, root=args.data_root, theta=theta, sigma=args.sigma, seed=args.seed)
    picks = np.random.default_rng(args.seed).choice(len(ds), min(args.n, len(ds)), replace=False)
    args.out.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator(device).manual_seed(args.seed)
    clips = []
    for i in map(int, picks):
        sid, _, bar, (a, m) = ds.items[i]
        item = {k: v.to(device) for k, v in ds[i].items()}
        x, target, mask, chord, hum = (item[k][None] for k in ("x", "target", "mask", "chord", "hum"))
        lo, hi = max(0, a - args.context), min(ds.n_bars, a + m + args.context)
        span = slice(lo * STEPS_PER_BAR, hi * STEPS_PER_BAR)
        tgt = target[0].cpu().numpy()
        masked = tgt.copy()
        masked[mask[0].cpu().numpy()] = [REST, REST, NO_HARM, NO_VEL]
        versions = [("原曲", "original", tgt), ("挖空（輸入）", "masked", masked)]
        for name, model, _ in models:
            for cond in args.conds:
                c, h = CONDS[cond]
                flags = (torch.tensor([c], device=device), torch.tensor([h], device=device))
                out = infill(model, x, mask, chord, hum, *flags, args.temperature, gen)[0].cpu().numpy()
                label = f"{COND_NAMES[cond]}" + (f"（{name}）" if len(models) > 1 else "")
                versions.append((label, f"{name}_{cond}", out))

        sec = 60 / args.bpm * STEPS_PER_BAR / STEPS_PER_BEAT
        head = f"歌曲 {sid}，補全 {(a - lo) * sec:.1f}–{(a + m - lo) * sec:.1f} 秒（{m} 小節，σ = {args.sigma:g}）"
        files = []
        base = f"{args.split}{sid}_bar{bar}"
        mel = tgt[mask[0].cpu().numpy(), MEL]
        ref = float(np.median(mel[mel < HOLD])) if (mel < HOLD).any() else 67.0
        feat = item["hum"][mask[0]].cpu().numpy()
        hum_part = [("HUM", [(s + a * STEPS_PER_BAR - lo * STEPS_PER_BAR, n, pch, v)
                             for s, n, pch, v in hum_notes(feat, ref)], 1.0)]
        n_steps = (hi - lo) * STEPS_PER_BAR
        write_midi(args.out / f"{base}_hum.mid", hum_part, args.bpm)
        write_wav(args.out / f"{base}_hum.wav", render(hum_part, args.bpm, n_steps))
        files.append(("擬哼唱 h̃（參考，放在原曲旋律的音域）", f"{base}_hum"))
        for label, key, seq in versions:
            parts = parts_of(seq[span])
            write_midi(args.out / f"{base}_{key}.mid", parts, args.bpm)
            write_wav(args.out / f"{base}_{key}.wav", render(parts, args.bpm, n_steps))
            files.append((label, f"{base}_{key}"))
        clips.append((head, files))
        print(head)
    write_page(args.out / "index.html", clips,
               note="每段只有遮罩區不同。哼唱只提供旋律走向，調性由前後文決定；和聲聲部以密集排列彈出音級集合。")
    print(f"用瀏覽器打開 {args.out / 'index.html'}")


if __name__ == "__main__":
    main()
