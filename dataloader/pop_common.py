"""POP909 共用常數與 MIDI / 標註解析工具（自原版 POPloader 抽出的無副作用基礎模組）。

供 `dataloader/POPloader_v3.py`、`dataloader/augment_v35.py`、
`dataloader/humtrans_v3.py`、`src/train_v3.py`、`src/train_v35.py`、
`analysis/f0_utils.py` 共用，保持現行主線模組獨立運作。
"""
import os
from pathlib import Path

import mido
import numpy as np
import torch

# ---------------------------------------------------------------- 基礎 Token 與和弦常數

HOLD, REST = 128, 129                   # 延音、休止符 token ID（0–127 為 MIDI pitch）
STEPS_PER_BEAT, BEATS_PER_BAR = 4, 4    # 每拍 4 個 16 分音符、每小節 4 拍（僅用 4/4 拍）
STEPS_PER_BAR = STEPS_PER_BEAT * BEATS_PER_BAR  # 每小節 16 格

# POP909 16 種和弦品質詞彙表（index 0 = N 無和弦）
QUALITIES = [
    "N", "maj", "min", "dim", "aug", "sus2", "sus4", "7", "maj7", "min7",
    "sus4(b7)", "maj6", "min6", "hdim7", "dim7", "minmaj7",
]
N_ROOT = 13     # 0–11 是 12 個半音音級，12 代表無和弦 (N)
NO_ROOT = 12
MODES = ["maj", "min"]
PITCH_CLASS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


# ---------------------------------------------------------------- 標註解析

def parse_root(name):
    """將音名轉為半音音級 0–11，例如 'C#' -> 1, 'Bb' -> 10。"""
    return (PITCH_CLASS[name[0]] + name.count("#") - name.count("b")) % 12


def parse_chord(label):
    """解析 POP909 和弦標註，例如 'C#:min7/b7' -> (1, quality_id)；轉位低音會被忽略。"""
    if label == "N":
        return NO_ROOT, 0
    root, quality = label.split(":")
    return parse_root(root), QUALITIES.index(quality.split("/")[0])


def parse_key(label):
    """解析調性標註，例如 'Gb:maj' -> (6, 0)。"""
    tonic, mode = label.split(":")
    return parse_root(tonic), MODES.index(mode)


def read_intervals(path, parse):
    """讀取每行 `(start_sec, end_sec, label)` 的時間區間標註檔。"""
    rows = [line.split() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    return [(float(s), float(e), parse(label)) for s, e, label in rows]


def longest_overlap(intervals, start, end, default):
    """找出區間 `[start, end)` 內累計重疊時間最長的標籤。"""
    total = {}
    for s, e, value in intervals:
        dur = min(e, end) - max(s, start)
        if dur > 0:
            total[value] = total.get(value, 0.0) + dur
    return max(total, key=total.get) if total else default


def key_signature(chord):
    """由 `(..., 4)` 和弦張量計算調號（關係大調主音 0–11），例如 C 大調與 A 小調皆為 0。"""
    return (chord[..., 2] + 3 * chord[..., 3]) % 12


# ---------------------------------------------------------------- MIDI 解析

def read_notes(path, track_name):
    """讀取單一或全部音軌的音符列表 `[(onset_sec, offset_sec, pitch)]`，自動處理 tempo 變化。"""
    mid = mido.MidiFile(path)
    tempi, notes = [], []
    for track in mid.tracks:
        tick, active = 0, {}
        for msg in track:
            tick += msg.time
            if msg.type == "set_tempo":
                tempi.append((tick, msg.tempo))
            elif track_name is not None and track.name != track_name:
                continue
            elif msg.type == "note_on" and msg.velocity > 0:
                active.setdefault(msg.note, []).append(tick)
            elif msg.type in ("note_on", "note_off") and active.get(msg.note):
                notes.append((active[msg.note].pop(0), tick, msg.note))
    if not notes:
        return []

    # tick -> 秒：tempo 為分段常數，所以在各段起點間線性內插
    tempi = dict([(0, 500_000)] + sorted(tempi, key=lambda t: t[0]))
    ticks = np.array(sorted(tempi) + [max(n[1] for n in notes) + max(tempi) + 1], float)
    spt = np.array([tempi[t] for t in sorted(tempi)]) / 1e6 / mid.ticks_per_beat
    secs = np.concatenate([[0.0], np.cumsum(np.diff(ticks) * spt)])
    arr = np.array(notes)
    return list(zip(np.interp(arr[:, 0], ticks, secs),
                    np.interp(arr[:, 1], ticks, secs), arr[:, 2]))


def notes_to_grid(notes, beat_times):
    """將音符序列量化到 16 分音符格點，回傳長度 `(拍數 - 1) * 4` 的單音 token 序列。"""
    n_steps = (len(beat_times) - 1) * STEPS_PER_BEAT
    beat_idx = np.arange(len(beat_times))
    to_step = lambda sec: int(round(np.interp(sec, beat_times, beat_idx) * STEPS_PER_BEAT))

    onset = {}  # step -> (pitch, offset_step)，同一格取最高音
    for start, end, pitch in notes:
        if not beat_times[0] - 0.05 <= start < beat_times[-1]:
            continue
        s = to_step(start)
        if s < n_steps and (s not in onset or pitch > onset[s][0]):
            onset[s] = (int(pitch), max(s + 1, to_step(end)))

    grid = np.full(n_steps, REST, dtype=np.int64)
    for s in sorted(onset):     # 依序寫入，後來的起音會截斷前一個音
        pitch, e = onset[s]
        grid[s:e] = HOLD
        grid[e:] = REST
        grid[s] = pitch
    return grid


def load_song(song_dir, track):
    """回傳一首歌的連續 4/4 小節段落（用於 `_check()` 比對 v1 與 v3 的 mel stream）；三拍子歌曲回傳空 list。"""
    song_dir = Path(song_dir)
    beats = np.loadtxt(song_dir / "beat_midi.txt")
    times, downbeats = beats[:, 0], np.flatnonzero(beats[:, 2])
    gaps = np.diff(downbeats)
    if len(gaps) == 0 or np.bincount(gaps).argmax() != BEATS_PER_BAR:
        return []

    grid = notes_to_grid(read_notes(song_dir / f"{song_dir.name}.mid", track), times)
    chords = read_intervals(song_dir / "chord_midi.txt", parse_chord)
    keys = read_intervals(song_dir / "key_audio.txt", parse_key)

    segments, tokens, conds = [], [], []

    def flush():
        if tokens:
            segments.append({"tokens": np.stack(tokens), "chord": np.array(conds)})
            tokens.clear()
            conds.clear()

    for beat, gap in zip(downbeats, gaps):
        if gap != BEATS_PER_BAR:
            flush()
            continue
        step = beat * STEPS_PER_BEAT
        start, end = times[beat], times[beat + BEATS_PER_BAR]
        chord = longest_overlap(chords, start, end, (NO_ROOT, 0))
        key = longest_overlap(keys, start, end, None) or min(
            keys, key=lambda k: max(k[0] - end, start - k[1]))[2]
        tokens.append(grid[step:step + STEPS_PER_BAR])
        conds.append([*chord, *key])
    flush()
    return segments


# ---------------------------------------------------------------- 安全寫檔

def save_atomic(obj, path):
    """以「寫入暫存檔 -> fsync -> replace」原子取代目標檔，防止斷電時損毀快取或 checkpoint。"""
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)
    if os.name != "nt":
        fd = os.open(path.parent, os.O_RDONLY)  # Linux 下確保目錄項目改名也落盤
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
