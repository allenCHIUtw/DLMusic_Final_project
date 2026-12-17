"""v3 POP909 dataloader：多軌 16 分格點 + 和弦 + 擬哼唱（對應圖二 式 (1) 與 POP909 格點化管線）。

每個 16 分音符格點 t 是一個四聲部複合 token x_t = (mel, bass, harm, vel)，總長 T = 16 * n_bars（預設 256 格）：
    mel   MELODY 音軌，同一格取最高音（與 v1 token 完全一致）：0–127 起音、128=HOLD、129=REST
    bass  BRIDGE＋PIANO 中低於 BASS_MAX(55, G3) 的伴奏音，同一格取最低音：0–127 起音、128=HOLD、129=REST
    harm  BRIDGE＋PIANO 其餘起音的音級集合（12-bit bitmask，0..4095），0 = 這格沒有和聲伴奏起音
    vel   這格所有起音的平均力度分 8 級（每級寬 16，0..7），8 = 這格沒有任何起音（NO_VEL）

遮罩區 M 的每個 stream 都換成各自的 MASK_ID = N_OUT = (130, 130, 4096, 9)。
模型對四個 stream 各輸出一個獨立 softmax，即因式分解分布 V = V_mel × V_bass × V_harm × V_vel。

每筆訓練／評估視窗：
    - 16 個連續 4/4 小節（T = 256），隨機遮住連續 2 或 4 小節（前後至少各留 1 小節）
    - 遮罩區內至少要有一個旋律起音（確保哼唱條件不為空）
    - 擬哼唱 h̃ = g(mel(x_M); θ_g, σ) 在 __getitem__ 動態模擬：
        訓練時 σ ~ U(sigma)，驗證／測試時 σ 固定，且亂數種子由 (seed, song_id, 起始小節) 決定，
        確保不同模型與不同 σ 評估同一批固定視窗與遮罩。

用法：
    python dataloader/POPloader_v3.py      # 建立快取、檢查 mel 和 v1 一致、印出統計與一筆範例
"""
import os
import sys
import zlib
from pathlib import Path

import mido
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataloader.hum_degrade_v3 import (DEFAULT_THETA, N_HUM_FEAT, hum_features,  # noqa: E402
                                       simulate_hum)
from dataloader.pop_common import (BEATS_PER_BAR, HOLD, MODES, NO_ROOT, QUALITIES,  # noqa: E402
                                  REST, STEPS_PER_BAR, STEPS_PER_BEAT, key_signature,
                                  longest_overlap, notes_to_grid, parse_chord, parse_key,
                                  read_intervals, save_atomic)

# 預設資料根目錄：優先讀環境變數 POP909_ROOT，未設定時回退到專案目錄下的 data/POP909
DATA_ROOT = Path(os.environ.get("POP909_ROOT", ROOT / "data" / "POP909"))
CACHE_DIR = Path.home() / ".cache" / "pop909_infilling"
CACHE_VERSION = 1

# 四聲部串流定義與詞彙表大小（對應圖二 式 (1)）
STREAMS = ("mel", "bass", "harm", "vel")
MEL, BASS, HARM, VEL = range(4)
N_OUT = (130, 130, 4096, 9)              # 輸出類別數：0..127 + HOLD(128) + REST(129)；harm 12-bit；vel 0..7 + NO_VEL(8)
MASK_ID = N_OUT                          # 每個 stream 的 MASK token 就是該輸出詞彙表的下一個 ID
N_IN = tuple(n + 1 for n in N_OUT)       # 輸入 Embedding 大小 = N_OUT + 1 (含 MASK)
NO_HARM, NO_VEL, N_VEL_BINS = 0, 8, 8
BASS_MAX = 55                            # MIDI 55 = G3；嚴格低於 G3 的伴奏音才歸入低音 (bass) 聲部
ACC_TRACKS = ("BRIDGE", "PIANO")         # POP909 伴奏音軌名稱


# ---------------------------------------------------------------- MIDI

def read_tracks(path):
    """{音軌名: [(onset 秒, offset 秒, pitch, velocity)]}，處理 tempo 變化（同 v1 read_notes）。"""
    mid = mido.MidiFile(path)
    tempi, notes = [], []
    for track in mid.tracks:
        tick, active = 0, {}
        for msg in track:
            tick += msg.time
            if msg.type == "set_tempo":
                tempi.append((tick, msg.tempo))
            elif msg.type == "note_on" and msg.velocity > 0:
                active.setdefault(msg.note, []).append((tick, msg.velocity))
            elif msg.type in ("note_on", "note_off") and active.get(msg.note):
                on, vel = active[msg.note].pop(0)
                notes.append((on, tick, msg.note, vel, track.name))
    if not notes:
        return {}
    tempi = dict([(0, 500_000)] + sorted(tempi, key=lambda t: t[0]))
    ticks = np.array(sorted(tempi) + [max(n[1] for n in notes) + max(tempi) + 1], float)
    spt = np.array([tempi[t] for t in sorted(tempi)]) / 1e6 / mid.ticks_per_beat
    secs = np.concatenate([[0.0], np.cumsum(np.diff(ticks) * spt)])
    out = {}
    for on, off, pitch, vel, name in notes:
        out.setdefault(name, []).append((float(np.interp(on, ticks, secs)),
                                         float(np.interp(off, ticks, secs)), int(pitch), int(vel)))
    return out


def vel_bin(v):
    """將 MIDI 力度 (1–127) 線性量化為 0..7 共 8 個等級（每級寬 16）。"""
    return min(N_VEL_BINS - 1, max(0, (int(round(v)) - 1) // 16))


def vel_center(b):
    """將力度分級 (0..7) 還原為該級中點的 MIDI velocity（輸出試聽 MIDI 時使用）。"""
    return 16 * b + 8.5


def tracks_to_grid(tracks, beat_times):
    """將單首歌曲的多軌 MIDI 音符量化為 `(n_steps, 4)` 的 16 分格點複合 token（式 (1)）。"""
    n_steps = (len(beat_times) - 1) * STEPS_PER_BEAT
    beat_idx = np.arange(len(beat_times))
    to_step = lambda sec: int(round(np.interp(sec, beat_times, beat_idx) * STEPS_PER_BEAT))
    inside = lambda start: beat_times[0] - 0.05 <= start < beat_times[-1]

    melody = tracks.get("MELODY", [])
    acc = [n for name in ACC_TRACKS for n in tracks.get(name, [])]
    grid = np.zeros((n_steps, 4), np.int64)
    grid[:, MEL] = notes_to_grid([(a, b, p) for a, b, p, _ in melody], beat_times)

    # 低音：只取 BASS_MAX 以下的伴奏音，同一格取最低音；寫法同 notes_to_grid，只是取最低
    onset = {}
    for start, end, pitch, _ in acc:
        if pitch >= BASS_MAX or not inside(start):
            continue
        s = to_step(start)
        if s < n_steps and (s not in onset or pitch < onset[s][0]):
            onset[s] = (pitch, max(s + 1, to_step(end)))
    bass = np.full(n_steps, REST, np.int64)
    for s in sorted(onset):
        pitch, e = onset[s]
        bass[s:e] = HOLD
        bass[e:] = REST
        bass[s] = pitch
    grid[:, BASS] = bass

    # 和聲：其餘伴奏起音的音級集合；力度：這格所有起音的平均
    used = set()
    vels = {}
    for start, end, pitch, vel in acc:
        if not inside(start):
            continue
        s = to_step(start)
        if s >= n_steps:
            continue
        vels.setdefault(s, []).append(vel)
        if s in onset and onset[s][0] == pitch and s not in used:
            used.add(s)
            continue
        grid[s, HARM] |= 1 << (pitch % 12)
    for start, end, pitch, vel in melody:
        if inside(start) and (s := to_step(start)) < n_steps:
            vels.setdefault(s, []).append(vel)
    grid[:, VEL] = NO_VEL
    for s, v in vels.items():
        grid[s, VEL] = vel_bin(np.mean(v))
    return grid


def has_onset(tokens):
    """(..., 4) -> (...) bool：這格有沒有任何起音。"""
    return (tokens[..., MEL] < HOLD) | (tokens[..., BASS] < HOLD) | (tokens[..., HARM] != NO_HARM)


def load_song(song_dir):
    """一首歌的連續 4/4 段落：[{tokens (bars, 16, 4), chord (bars, 4)}]；三拍子回傳空 list。"""
    beats = np.loadtxt(song_dir / "beat_midi.txt")
    times, downbeats = beats[:, 0], np.flatnonzero(beats[:, 2])
    gaps = np.diff(downbeats)
    if len(gaps) == 0 or np.bincount(gaps).argmax() != BEATS_PER_BAR:
        return []
    grid = tracks_to_grid(read_tracks(song_dir / f"{song_dir.name}.mid"), times)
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


def load_all(root=DATA_ROOT):
    """{song_id: segments}，快取在 CACHE_DIR。"""
    root = Path(root)
    cache = CACHE_DIR / f"v3_{CACHE_VERSION}_{zlib.crc32(str(root).encode()):08x}.pt"
    if cache.exists():
        return torch.load(cache, weights_only=False)
    if not root.exists():
        raise FileNotFoundError(
            f"找不到 POP909 資料夾：{root}（可用 --data-root 或環境變數 POP909_ROOT 指定）"
        )
    dirs = sorted(d for d in root.iterdir() if d.is_dir() and d.name.isdigit())
    if not dirs:
        raise FileNotFoundError(f"{root} 底下沒有歌曲資料夾（可用 --data-root 或環境變數 POP909_ROOT 指定）")
    songs = {d.name: load_song(d) for d in dirs}
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    save_atomic(songs, cache)
    return songs


# ---------------------------------------------------------------- Dataset

class POP909HumInfilling(Dataset):
    """依「歌」切 train/val/test (8:1:1)，和 v1 用同一個 seed 時切分相同。

    回傳：
        x        (T, 4) 遮罩後的輸入
        target   (T, 4) 原始 token
        mask     (T,)   bool，遮罩區 M
        chord    (n_bars, 4)  每小節 root, quality, tonic, mode
        hum      (T, 3) 擬哼唱特徵，只有 t ∈ M 有值（見 hum_degrade_v3.hum_features）
        sigma    ()     這筆哼唱的退化強度

    sigma         float 固定強度；(lo, hi) 時每次取資料均勻抽
    holdout_keys  H2：要留出的調號；keys="seen" 只取完全不含留出調的視窗，"unseen" 只取完全落在留出調的
    cross_key     H3：只取遮罩前後調號不同的視窗，遮罩置中，逐小節滑動
    """

    def __init__(self, split="train", n_bars=16, mask_bars=(2, 4), hop=4, root=DATA_ROOT, seed=0,
                 holdout_keys=(), keys="seen", cross_key=False, theta=None, sigma=(0.0, 2.0)):
        assert keys in ("seen", "unseen"), keys
        assert max(mask_bars) + 2 <= n_bars, "遮罩前後至少各要 1 小節"
        self.train, self.n_bars, self.mask_bars, self.seed = split == "train", n_bars, mask_bars, seed
        self.theta = dict(theta or DEFAULT_THETA)
        self.sigma = sigma

        songs = self.songs = load_all(root)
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
                    else:
                        spans = [self._draw(choices, np.random.default_rng((seed, int(sid), b)))]
                    self.items += [(sid, seg, b, span) for span in spans]

    def _mask_choices(self, tokens):
        """所有可用的 (起點 a, 長度)：前後有上下文，且遮罩區至少有一個旋律起音。"""
        mel_onset = (tokens[..., MEL] < HOLD).any(axis=1)
        return {m: starts for m in self.mask_bars
                if (starts := [a for a in range(1, self.n_bars - m) if mel_onset[a:a + m].any()])}

    @staticmethod
    def _draw(choices, rng):
        m = int(rng.choice(list(choices)))
        return int(rng.choice(choices[m])), m

    def __len__(self):
        return len(self.items)

    def _window(self, i):
        """(tokens (n_bars, 16, 4), chord (n_bars, 4))；子類別可覆寫（v3.5 的 MIDI augmentation）。"""
        sid, seg, b, _ = self.items[i]
        return seg["tokens"][b:b + self.n_bars], seg["chord"][b:b + self.n_bars]

    def __getitem__(self, i):
        sid, seg, b, span = self.items[i]
        tokens, chord = self._window(i)
        if span is None:    # 用 torch 的 RNG 取種子，各 worker 才不會重複
            rng = np.random.default_rng(int(torch.randint(2**31, ()).item()))
            span = self._draw(self._mask_choices(tokens), rng)
        else:
            rng = np.random.default_rng((self.seed, int(sid), b, 1))
        a, m = span
        sigma = float(rng.uniform(*self.sigma)) if isinstance(self.sigma, (tuple, list)) else float(self.sigma)

        flat = tokens.reshape(-1, 4)     # 攤平為 (T, 4)，T = n_bars * 16
        lo, hi = a * STEPS_PER_BAR, (a + m) * STEPS_PER_BAR
        # 抓遮罩前最後仍在響的旋律音高，作為遮罩開頭若為 HOLD 時的銜接音高
        lead = _sounding(flat[:lo, MEL])
        pitch, onset = simulate_hum(flat[lo:hi, MEL], self.theta, sigma, rng, lead_pitch=lead)
        hum = np.zeros((len(flat), N_HUM_FEAT), np.float32)
        hum[lo:hi] = hum_features(pitch, onset)

        mask = np.zeros(len(flat), bool)
        mask[lo:hi] = True
        target = torch.from_numpy(flat.copy())
        mask_t = torch.from_numpy(mask)
        # 遮罩區 M 內的四個 stream 全部替換成各自對應的 MASK_ID（式 (1)）
        x = torch.where(mask_t[:, None], torch.tensor(MASK_ID), target)
        return {"x": x, "target": target, "mask": mask_t, "chord": torch.from_numpy(chord.copy()).long(),
                "hum": torch.from_numpy(hum), "sigma": torch.tensor(sigma, dtype=torch.float32)}


def _sounding(mel):
    """遮罩前最後一格還在響的旋律音高；沒有就回傳 None。"""
    for tok in mel[::-1]:
        if tok == REST:
            return None
        if tok < HOLD:
            return int(tok)
    return None


def make_loader(split, batch_size=64, num_workers=4, **kw):
    ds = POP909HumInfilling(split, **kw)
    return DataLoader(ds, batch_size, shuffle=ds.train, drop_last=ds.train,
                      num_workers=num_workers, pin_memory=True, persistent_workers=num_workers > 0)


# ---------------------------------------------------------------- 檢查

def _check():
    from dataloader.pop_common import load_song as load_song_v1
    songs = load_all()
    ok = True
    for sid in ["001", "123", "400", "777"]:
        v1 = load_song_v1(DATA_ROOT / sid, "MELODY")
        same = len(v1) == len(songs[sid]) and all(
            np.array_equal(a["tokens"], b["tokens"][..., MEL]) and np.array_equal(a["chord"], b["chord"])
            for a, b in zip(v1, songs[sid]))
        ok &= same
        print(f"  {'✓' if same else '✗'} 歌曲 {sid}：mel stream 與和弦和 v1 完全相同")
    allt = np.concatenate([s["tokens"].reshape(-1, 4) for segs in songs.values() for s in segs])
    on = has_onset(allt)
    consistent = np.array_equal(on, allt[:, VEL] != NO_VEL)
    ok &= consistent
    print(f"  {'✓' if consistent else '✗'} 力度為「無」⇔ 這格沒有任何起音")
    print(f"  {len([s for s in songs.values() if s])} 首 4/4 歌，{len(allt) // STEPS_PER_BAR} 小節")
    for k, name in enumerate(STREAMS[:2]):
        col = allt[:, k]
        print(f"  {name:4s} 起音 {np.mean(col < HOLD):.3f}  HOLD {np.mean(col == HOLD):.3f}  REST {np.mean(col == REST):.3f}")
    harm = allt[:, HARM]
    vals, counts = np.unique(harm[harm != NO_HARM], return_counts=True)
    print(f"  harm 有起音 {np.mean(harm != NO_HARM):.3f}，出現過 {len(vals)} 種音級集合，"
          f"前 200 種涵蓋 {np.sort(counts)[::-1][:200].sum() / counts.sum():.1%}")
    print(f"  vel 分布 {np.bincount(allt[:, VEL], minlength=9)[:8] / on.sum()}")
    return ok


if __name__ == "__main__":
    ok = _check()
    for split in ("train", "val", "test"):
        ds = POP909HumInfilling(split)
        print(f"{split:5s} {len(ds.song_ids)} songs, {len(ds)} windows")
    item = ds[0]
    names = {HOLD: "--", REST: " ."}
    m = item["mask"].view(-1, STEPS_PER_BAR).any(1)
    for k in range(ds.n_bars):
        rows = item["target"].view(-1, STEPS_PER_BAR, 4)[k]
        mel = " ".join(names.get(t, f"{t % 100:2d}") for t in rows[:, MEL].tolist())
        print(f"bar {k:2d}{' M' if m[k] else '  '} chord {item['chord'][k].tolist()} mel: {mel}")
    hum = item["hum"][item["mask"]]
    print("hum (rel pitch, voiced, onset) 前 16 格:\n", hum[:16].numpy().round(2).T)
    sys.exit(0 if ok else 1)
