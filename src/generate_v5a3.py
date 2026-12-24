"""【V5A3】補全（infill）、token → 音符 → MIDI／WAV，以及各腳本共用的 matplotlib 設定。

取樣規則與渲染複製自 generate_v5a1.py；infill 多了 draft（音高照抄用）。給 eval、infer、demo 引用，沒有單獨的指令。
"""
import math
import sys
from pathlib import Path

import mido
import numpy as np
import torch
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataloader.POPloader_v5a3 import (BASS, HARM, HOLD, MEL, NO_HARM, NO_VEL, REST, STEPS_PER_BEAT, VEL,  # noqa: E402
                                       vel_center)

SR = 22050
HARM_LOW = 55          # 和聲音級放在 G3–F#4
HARM_MAX_LEN = 8


def setup_plt():
    """不需要螢幕的 matplotlib，字型可顯示中文。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.sans-serif": [
            "Noto Sans CJK TC", "Microsoft JhengHei", "PingFang TC",
            "Noto Sans CJK JP", "Microsoft YaHei", "SimHei",
            "Droid Sans Fallback", "DejaVu Sans",
        ],
        "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 130,
    })
    return plt


def _sample_cells(logits, prev, prev_known, temperature, gen):
    """對一批格子（N 個）各抽一個複合 token；回傳 (tokens (N, 4), 信心 (N,))。

    信心 = Σ_k log max_v p^k(v)（v5 式 16 的「最有把握」，四個 stream 相加）。
    限制：前一格已知且是休止時不能 HOLD；這格有起音時力度不能是「無」，沒有起音時力度一定是「無」。
    """
    out, conf = [], 0.0
    for k in (MEL, BASS, HARM):
        lg = logits[k].float()
        conf = conf + lg.log_softmax(-1).max(-1).values
        lg = lg / temperature
        if k != HARM:
            lg[:, HOLD] = torch.where(prev_known & (prev[:, k] == REST), -torch.inf, lg[:, HOLD])
        out.append(torch.multinomial(lg.softmax(-1), 1, generator=gen).squeeze(1))
    onset = (out[0] < HOLD) | (out[1] < HOLD) | (out[2] != NO_HARM)
    lg = logits[VEL].float()
    conf = conf + lg.log_softmax(-1).max(-1).values
    lg = lg / temperature
    lg[:, NO_VEL] = torch.where(onset, -torch.inf, lg[:, NO_VEL])
    v = torch.multinomial(lg.softmax(-1), 1, generator=gen).squeeze(1)
    return torch.stack([*out, torch.where(onset, v, NO_VEL)], -1), conf


@torch.no_grad()
def infill(model, batch, chord_on=True, hum_on=True, temperature=0.2, gen=None, rounds=10):
    """補全遮罩區，回傳 (B, T, 4)。batch：x、mask、chord（逐格）、hum、draft（已在 device 上）。

    rounds=0  由左到右逐格；rounds=R  MaskGIT 式（式 16）：第 r 輪後仍遮住 ⌈|M| cos(πr / 2R)⌉ 格
    """
    model.eval()
    x, mask, chord, hum, draft = (batch[k] for k in ("x", "mask", "chord", "hum", "draft"))
    dev, B = x.device, len(x)
    flag = lambda v: torch.full((B,), v, dtype=torch.bool, device=dev) if isinstance(v, bool) else v
    chord_on, hum_on = flag(chord_on), flag(hum_on)

    def run(seq, sel):
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            return model(seq, mask, chord, hum, draft, chord_on, hum_on, select=sel)

    seq, total = x.clone(), mask.sum(1)
    if not rounds:
        pos = mask.cumsum(1) - 1
        for j in range(int(total.max())):
            sel = mask & (pos == j)
            b, t = sel.nonzero(as_tuple=True)
            seq[b, t] = _sample_cells(run(seq, sel), seq[b, t - 1], torch.ones_like(b, dtype=torch.bool), temperature, gen)[0]
        return seq
    todo = mask.clone()                                     # 還沒定案的格子
    for r in range(1, rounds + 1):
        if not todo.any():
            break
        b, t = todo.nonzero(as_tuple=True)
        tok, conf = _sample_cells(run(seq, todo), seq[b, t - 1], ~todo[b, t - 1], temperature, gen)
        remain = (total * math.cos(math.pi * r / (2 * rounds))).ceil().long() if r < rounds else torch.zeros_like(total)
        n_fix = (todo.sum(1) - remain).clamp(min=1)
        score = torch.full(mask.shape, -torch.inf, device=dev)
        score[b, t] = conf.float()
        fix = todo & (score.argsort(1, descending=True).argsort(1) < n_fix[:, None])
        keep = fix[b, t]
        seq[b[keep], t[keep]] = tok[keep]
        todo &= ~fix
    for k in (MEL, BASS):                                   # 平行抽樣後，把「休止後接 HOLD」改成休止
        col = seq[..., k]
        for j in range(1, col.size(1)):
            col[mask[:, j] & (col[:, j] == HOLD) & (col[:, j - 1] == REST), j] = REST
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


# ---------------------------------------------------------------- 輸出

def write_midi(path, parts, bpm):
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
