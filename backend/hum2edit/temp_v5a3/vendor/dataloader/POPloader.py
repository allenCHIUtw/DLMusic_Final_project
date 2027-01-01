"""POP909 dataloader：和弦條件式 masked infilling。

每個 16 分音符格點一個 token（單音軌，同時多音取最高音）：
    0–127  在此格起音的 MIDI pitch
    HOLD   延續前一個音
    REST   休止
    MASK   被遮住，只會出現在輸入

每筆資料是 n_bars 個連續小節，其中連續 2 或 4 小節被遮住，前後至少各留 1 小節。

    python dataloader/POPloader.py      # 印出統計與一筆範例
"""
import os
import zlib
from pathlib import Path

import mido
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

DATA_ROOT = Path("/home/allenx570/linux_data/POP909-Dataset/POP909")
CACHE_DIR = Path.home() / ".cache" / "pop909_infilling"
CACHE_VERSION = 1  # 改動解析邏輯時 +1，舊快取就會失效

HOLD, REST, MASK = 128, 129, 130
N_OUT = 130     # 可預測的 token 數（不含 MASK）
N_TOKENS = 131
STEPS_PER_BEAT, BEATS_PER_BAR = 4, 4
STEPS_PER_BAR = STEPS_PER_BEAT * BEATS_PER_BAR

QUALITIES = ["N", "maj", "min", "dim", "aug", "sus2", "sus4", "7", "maj7", "min7",
             "sus4(b7)", "maj6", "min6", "hdim7", "dim7", "minmaj7"]
N_ROOT = 13     # 0–11 是音級，12 代表無和弦 (N)
NO_ROOT = 12
MODES = ["maj", "min"]
PITCH_CLASS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


# ---------------------------------------------------------------- 解析標註

def parse_root(name):
    """'C#' -> 1, 'Bb' -> 10"""
    return (PITCH_CLASS[name[0]] + name.count("#") - name.count("b")) % 12


def parse_chord(label):
    """'C#:min7/b7' -> (1, quality id)。轉位低音會被忽略。"""
    if label == "N":
        return NO_ROOT, 0
    root, quality = label.split(":")
    return parse_root(root), QUALITIES.index(quality.split("/")[0])


def parse_key(label):
    """'Gb:maj' -> (6, 0)"""
    tonic, mode = label.split(":")
    return parse_root(tonic), MODES.index(mode)


def read_intervals(path, parse):
    """讀取每行 (start, end, label) 的標註檔。"""
    rows = [line.split() for line in path.read_text().splitlines() if line.strip()]
    return [(float(s), float(e), parse(label)) for s, e, label in rows]


def longest_overlap(intervals, start, end, default):
    """[start, end) 內累計時間最長的標籤。"""
    total = {}
    for s, e, value in intervals:
        dur = min(e, end) - max(s, start)
        if dur > 0:
            total[value] = total.get(value, 0.0) + dur
    return max(total, key=total.get) if total else default


def key_signature(chord):
    """(..., 4) -> 調號（以關係大調主音 0–11 表示），例如 C 大調與 A 小調都是 0。"""
    return (chord[..., 2] + 3 * chord[..., 3]) % 12


# ---------------------------------------------------------------- 解析 MIDI

def read_notes(path, track_name):
    """回傳 [(onset 秒, offset 秒, pitch)]，會處理 tempo 變化。track_name=None 時讀所有音軌。"""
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
    """把音符量化到 16 分格點，回傳長度 (拍數-1)*4 的 token 序列。"""
    n_steps = (len(beat_times) - 1) * STEPS_PER_BEAT
    beat_idx = np.arange(len(beat_times))
    to_step = lambda sec: int(round(np.interp(sec, beat_times, beat_idx) * STEPS_PER_BEAT))

    onset = {}  # step -> (pitch, offset step)，同一格取最高音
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
    """回傳一首歌的連續 4/4 小節段落；三拍子的歌回傳空 list。

    每段：tokens (bars, 16)，chord (bars, 4)，
    chord 欄位為 root, quality, tonic, mode。
    """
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
        if gap != BEATS_PER_BAR:    # 拍數異常的小節：在此切段
            flush()
            continue
        step = beat * STEPS_PER_BEAT
        start, end = times[beat], times[beat + BEATS_PER_BAR]
        chord = longest_overlap(chords, start, end, (NO_ROOT, 0))
        # 調性標註可能有空隙，沒有重疊時取時間上最近的一段
        key = longest_overlap(keys, start, end, None) or min(
            keys, key=lambda k: max(k[0] - end, start - k[1]))[2]
        tokens.append(grid[step:step + STEPS_PER_BAR])
        conds.append([*chord, *key])
    flush()
    return segments


def save_atomic(obj, path):
    """寫暫存檔、fsync 到硬碟後才改名，斷電時舊檔仍完整。"""
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)
    fd = os.open(path.parent, os.O_RDONLY)  # 改名本身也要落盤
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def load_all(root=DATA_ROOT, track="MELODY"):
    """解析所有歌曲，{song_id: segments}；結果快取在 CACHE_DIR。"""
    cache = CACHE_DIR / f"v{CACHE_VERSION}_{track}_{zlib.crc32(str(root).encode()):08x}.pt"
    if cache.exists():
        return torch.load(cache, weights_only=False)
    dirs = sorted(d for d in Path(root).iterdir() if d.is_dir() and d.name.isdigit())
    if not dirs:
        raise FileNotFoundError(f"{root} 底下沒有歌曲資料夾")
    songs = {d.name: load_song(d, track) for d in dirs}
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    save_atomic(songs, cache)
    return songs


# ---------------------------------------------------------------- Dataset

class POP909Infilling(Dataset):
    """依「歌」切 train/val/test (8:1:1)，同一首歌不會跨 split。

    回傳：
        x       (T,)  遮罩後的輸入，T = n_bars * 16
        target  (T,)  原始 token
        mask    (T,)  bool，True 為遮罩區 M
        chord   (n_bars, 4)  每小節的 root, quality, tonic, mode

    holdout_keys  H2：要留出的調號。keys="seen" 只取完全不含留出調的視窗，
                  keys="unseen" 只取完全落在留出調的視窗。
    cross_key     H3：只取遮罩前後調號不同的視窗，遮罩置中，逐小節滑動。
    """

    def __init__(self, split="train", n_bars=16, mask_bars=(2, 4), hop=4,
                 track="MELODY", root=DATA_ROOT, seed=0,
                 holdout_keys=(), keys="seen", cross_key=False):
        assert keys in ("seen", "unseen"), keys
        assert max(mask_bars) + 2 <= n_bars, "遮罩前後至少各要 1 小節"
        self.train, self.n_bars, self.mask_bars = split == "train", n_bars, mask_bars

        songs = load_all(root, track)
        ids = [s for s in sorted(songs) if songs[s]]
        ids = [ids[i] for i in np.random.default_rng(seed).permutation(len(ids))]
        n_eval = len(ids) // 10
        self.song_ids = {"val": ids[:n_eval], "test": ids[n_eval:2 * n_eval],
                         "train": ids[2 * n_eval:]}[split]

        self.items = []     # (song id, segment, 起始小節, 遮罩)；train 的遮罩為 None，取用時才抽
        for sid in self.song_ids:
            for seg in songs[sid]:
                key = key_signature(seg["chord"])
                for b in range(0, len(key) - n_bars + 1, 1 if cross_key else hop):
                    held = np.isin(key[b:b + n_bars], holdout_keys)
                    if not (held.all() if keys == "unseen" else not held.any()):
                        continue
                    choices = self._mask_choices(seg["tokens"][b:b + n_bars])
                    if cross_key:
                        spans = [(a, m) for m in mask_bars
                                 if (a := (n_bars - m) // 2) in choices.get(m, ())
                                 and key[b + a - 1] != key[b + a + m]]
                    elif not choices:
                        spans = []
                    elif self.train:
                        spans = [None]
                    else:   # 遮罩由 (歌, 小節) 決定，A/B/C 才能公平比較
                        spans = [self._draw(choices, np.random.default_rng((seed, int(sid), b)))]
                    self.items += [(sid, seg, b, span) for span in spans]

    def _mask_choices(self, tokens):
        """所有可用的 (起點 a, 長度)：前後有上下文，且遮罩區至少有一個起音。"""
        has_onset = (tokens < HOLD).any(axis=1)
        return {m: starts for m in self.mask_bars
                if (starts := [a for a in range(1, self.n_bars - m)
                               if has_onset[a:a + m].any()])}

    @staticmethod
    def _draw(choices, rng):
        m = int(rng.choice(list(choices)))
        return int(rng.choice(choices[m])), m

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        _, seg, b, span = self.items[i]
        tokens, chord = seg["tokens"][b:b + self.n_bars], seg["chord"][b:b + self.n_bars]
        if span is None:    # 用 torch 的 RNG 取種子，各 worker 才不會重複
            rng = np.random.default_rng(int(torch.randint(2**31, ()).item()))
            span = self._draw(self._mask_choices(tokens), rng)
        a, m = span

        mask = np.zeros_like(tokens, dtype=bool)
        mask[a:a + m] = True
        target = torch.from_numpy(tokens.reshape(-1).copy())
        mask = torch.from_numpy(mask.reshape(-1))
        return {"x": target.masked_fill(mask, MASK), "target": target, "mask": mask,
                "chord": torch.from_numpy(chord.copy()).long()}


def make_loader(split, batch_size=64, num_workers=4, **kw):
    ds = POP909Infilling(split, **kw)
    return DataLoader(ds, batch_size, shuffle=ds.train, drop_last=ds.train,
                      num_workers=num_workers, pin_memory=True)


if __name__ == "__main__":
    for split in ("train", "val", "test"):
        ds = POP909Infilling(split)
        print(f"{split:5s} {len(ds.song_ids)} songs, {len(ds)} windows")
    item = ds[0]
    for k, bar in enumerate(item["x"].view(-1, STEPS_PER_BAR).tolist()):
        names = {HOLD: "--", REST: " .", MASK: " ?"}
        print(f"bar {k:2d} chord {item['chord'][k].tolist()}:",
              " ".join(names.get(t, f"{t:2d}") for t in bar))
