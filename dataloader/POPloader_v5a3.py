"""【V5A3】POP909 → 四聲部 token、逐格和弦、切視窗、產生哼唱的訓練資料（規格第 2、3 節）。

複製自 POPloader_v5a2.py。token、切分、視窗、遮罩、哼唱誤差與變形都和 V5A2 完全相同，只差在和弦：
    chord_path = "token"  每格一個當下和弦
                 "bar"    每小節一個（重複 16 格），數值和 V5A2 相同，給回歸測試與 ablation 用
和弦在快取與切片時是 (小節, 16, 5)，交給模型前攤平成 (T, 6)，見 chord_timeline_v5a3.py。

每筆回傳（T = 16·n_bars；哼唱靠前排放，只有前 16·m·K 段有值）
    x, target (T,4)、mask (T,)、chord (T,6)、chord_ref (T,6) 固定是逐格和弦，評分用，不受 chord_path 影響
    hum (T·K, 3) = [相對音高, 有聲, 起音]、draft (T·K,) 絕對音高，無聲 = −1

    python dataloader/POPloader_v5a3.py                  # 自我檢查（含：bar 模式和 V5A2 逐筆相同）
    python dataloader/POPloader_v5a3.py --write-split    # 把歌曲切分寫成 splits/pop909_song_split.json（換 POP909_CL 時共用）

第一次使用會花約 1 分鐘建快取 ~/.cache/pop909_infilling/v5a3_*.pt（可用環境變數 POP909_V5A3_CACHE 換位置）；不會動舊快取。
"""
import hashlib
import json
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
from dataloader.chord_timeline_v5a3 import (PATHS, cell_edges, chord_at_cells, finalize, label_at,  # noqa: E402
                                            parse_chord_bass, seg_chord, transpose_chord)
from dataloader.hum_degrade_v5a3 import DEFAULT_THETA, N_HUM_FEAT, hum_features, simulate_hum, token_notes  # noqa: E402
from dataloader.hum_draft_v5a3 import W_ALIGNED, WRONG, apply_k, base_draft, choose_k, sounding  # noqa: E402
from dataloader.hum_warp_v5a3 import WarpParams, make_hum, parse_cond  # noqa: E402
from dataloader.pop_common import (BEATS_PER_BAR, HOLD, NO_ROOT, REST, STEPS_PER_BAR, STEPS_PER_BEAT,  # noqa: E402
                                  longest_overlap, notes_to_grid, parse_chord, parse_key, read_intervals, save_atomic)

DATA_ROOT = Path(os.environ.get("POP909_ROOT", ROOT / "data" / "POP909"))
CL_ROOT = Path(os.environ.get("POP909_CL_ROOT", ROOT / "data" / "POP909-CL"))
CACHE_DIR = Path.home() / ".cache" / "pop909_infilling"          # MIDI 增強的快取，和 V5A1、V5A2 共用
SONG_CACHE = Path(os.environ.get("POP909_V5A3_CACHE", CACHE_DIR))
CACHE_VERSION = 1
DATASETS = ("pop909", "pop909_cl")
SPLIT_FILE = ROOT / "splits" / "pop909_song_split.json"

STREAMS = ("mel", "bass", "harm", "vel")
MEL, BASS, HARM, VEL = range(4)
N_OUT = (130, 130, 4096, 9)              # 每個 stream 可預測的類別數
MASK_ID = N_OUT                          # 每個 stream 的 MASK 就是下一個 id
N_IN = tuple(n + 1 for n in N_OUT)
NO_HARM, NO_VEL, N_VEL_BINS = 0, 8, 8
BASS_MAX = 55                            # 低於 G3 的伴奏音才算低音聲部
ACC_TRACKS = ("BRIDGE", "PIANO")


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
    return min(N_VEL_BINS - 1, max(0, (int(round(v)) - 1) // 16))


def vel_center(b):
    """力度分級 -> MIDI velocity（該級中點）。"""
    return 16 * b + 8.5


def tracks_to_grid(tracks, beat_times):
    """回傳 (步數, 4) 的複合 token。"""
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
    """一首歌的連續 4/4 段落；三拍子回傳空 list。每段：
    tokens (bars, 16, 4)、chord (bars, 4) V5A2 的每小節和弦、cell (bars, 16, 5) 逐格和弦、edges (bars, 17) 格起點（秒）
    """
    beats = np.loadtxt(song_dir / "beat_midi.txt")
    times, downbeats = beats[:, 0], np.flatnonzero(beats[:, 2])
    gaps = np.diff(downbeats)
    if len(gaps) == 0 or np.bincount(gaps).argmax() != BEATS_PER_BAR:
        return []
    grid = tracks_to_grid(read_tracks(song_dir / f"{song_dir.name}.mid"), times)
    chords = read_intervals(song_dir / "chord_midi.txt", parse_chord)
    timeline = read_intervals(song_dir / "chord_midi.txt", parse_chord_bass)
    keys = read_intervals(song_dir / "key_audio.txt", parse_key)

    edges = cell_edges(times)
    mid = (edges[:-1] + edges[1:]) / 2
    now = chord_at_cells(timeline, edges)
    cells = np.concatenate([now[:, :2], np.array(label_at(keys, mid), np.int64), now[:, 2:]], 1)

    segments, tokens, conds, cell, edge = [], [], [], [], []

    def flush():
        if tokens:
            segments.append({"tokens": np.stack(tokens), "chord": np.array(conds), "cell": np.stack(cell), "edges": np.stack(edge)})
            for q in (tokens, conds, cell, edge):
                q.clear()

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
        cell.append(cells[step:step + STEPS_PER_BAR])
        edge.append(edges[step:step + STEPS_PER_BAR + 1])
    flush()
    return segments


def default_root(dataset="pop909"):
    assert dataset in DATASETS, dataset
    return CL_ROOT if dataset == "pop909_cl" else DATA_ROOT


def load_all(root=None, dataset="pop909"):
    """{song_id: segments}，快取在 SONG_CACHE，檔名含資料集與路徑的雜湊。root=None 用該資料集的預設位置。"""
    root = default_root(dataset) if root is None else root
    cache = SONG_CACHE / f"v5a3_{dataset}_{CACHE_VERSION}_{zlib.crc32(str(root).encode()):08x}.pt"
    if cache.exists():
        return torch.load(cache, weights_only=False)
    if dataset == "pop909_cl":
        from dataloader.pop909cl_v5a3 import list_songs, load_song_cl
        files = list_songs(root)
        if not files:
            raise FileNotFoundError(f"{root} 不是 POP909-CL 資料夾（可用 --data-root 或環境變數 POP909_CL_ROOT 指定）")
        songs = {sid: load_song_cl(m, c) for sid, m, c in files}
    else:
        dirs = sorted(d for d in Path(root).iterdir() if d.is_dir() and d.name.isdigit())
        if not dirs:
            raise FileNotFoundError(f"{root} 底下沒有歌曲資料夾（可用 --data-root 或環境變數 POP909_ROOT 指定）")
        songs = {d.name: load_song(d) for d in dirs}
    SONG_CACHE.mkdir(parents=True, exist_ok=True)
    save_atomic(songs, cache)
    return songs


def song_split(songs, seed=0):
    """依「歌」切 8:1:1，和 V5A1、V5A2 相同。"""
    ids = [s for s in sorted(songs) if songs[s]]
    ids = [ids[i] for i in np.random.default_rng(seed).permutation(len(ids))]
    n_eval = len(ids) // 10
    return {"val": ids[:n_eval], "test": ids[n_eval:2 * n_eval], "train": ids[2 * n_eval:]}


def split_hash(split):
    return hashlib.sha256(json.dumps(split, sort_keys=True).encode()).hexdigest()[:12]


def split_parts(songs, seed=0, dataset="pop909"):
    """原版照 song_split。CL 版沿用原版存下來的歌曲清單（換資料不換歌）：val、test 只留 CL 也可用的歌；
    原版清單裡沒有的歌（原版判定不是 4/4）只放進 train。"""
    if dataset == "pop909":
        return song_split(songs, seed)
    if not SPLIT_FILE.exists():
        raise FileNotFoundError(f"找不到 {SPLIT_FILE}：先跑 python dataloader/POPloader_v5a3.py --write-split")
    saved = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))
    if saved["seed"] != seed:
        raise ValueError(f"{SPLIT_FILE.name} 是 seed {saved['seed']} 的切分，現在要 seed {seed}")
    parts = {k: [s for s in saved[k] if songs.get(s)] for k in ("val", "test", "train")}
    known = {s for k in parts for s in saved[k]}
    parts["train"] += sorted(s for s in songs if songs[s] and s not in known)
    return parts


def write_split(root=DATA_ROOT, seed=0):
    split = song_split(load_all(root), seed)
    SPLIT_FILE.parent.mkdir(exist_ok=True)
    SPLIT_FILE.write_text(json.dumps({"seed": seed, "hash": split_hash(split), **split}, indent=1))
    print(f"{SPLIT_FILE}：" + "、".join(f"{k} {len(v)} 首" for k, v in split.items()) + f"，雜湊 {split_hash(split)}")


# ---------------------------------------------------------------- 哼唱 → 模型輸入

def _sounding(mel):
    """遮罩前最後一格還在響的旋律音高；沒有就回傳 None。"""
    for tok in mel[::-1]:
        if tok == REST:
            return None
        if tok < HOLD:
            return int(tok)
    return None


def pack_hum(pitch, onset, T, K, mel_in, lo, hi, chord, weights=W_ALIGNED, k=None):
    """(pitch (J,), onset (J,)) -> hum (T·K, 3)、draft (T·K,)、k*。訓練、評估、推論共用這一個函式。chord (T, ≥2) 逐格。"""
    J = len(pitch)
    assert J == (hi - lo) * K, (J, lo, hi, K)
    hum = np.zeros((T * K, N_HUM_FEAT), np.float32)
    hum[:J] = hum_features(pitch, onset)
    d = base_draft(pitch, onset)
    if k is None:
        k = choose_k(d, mel_in, lo, hi, chord, K, weights)
    draft = np.full(T * K, -1, np.int64)
    draft[:J] = apply_k(d, k)
    return hum, draft, k


def splice(tokens, chord, s, n, m, n_bars=16, fill_chord=None):
    """切 n 填 m（文件式 24）：切掉第 s 小節起的 n 小節，換成 m 小節空白，前後文補滿 n_bars 小節。

    chord (bars, …) 以小節為單位切接。回傳 (tokens (n_bars,16,4)、chord (n_bars, …)、a 遮罩起始小節、l, r 左右各取幾小節)。遮罩區 token 是 MASK。
    fill_chord：(m, …)；None 時重複原本被切掉的和弦（n = 0 時重複切口前一小節的和弦）。
    """
    N = len(tokens)
    if not (1 <= m <= n_bars - 2 and 0 <= n and 1 <= s and s + n <= N - 1):
        raise ValueError(f"切口要在曲子中間、前後至少各 1 小節，且 1 ≤ m ≤ {n_bars - 2}：s={s}, n={n}, m={m}, 共 {N} 小節")
    left, right = s, N - s - n
    if left + right < n_bars - m:
        raise ValueError(f"前後文只有 {left + right} 小節，不足 {n_bars - m} 小節")
    l = min(left, max((n_bars - m) // 2, n_bars - m - right))
    r = n_bars - m - l
    if fill_chord is None:
        src = chord[s:s + n] if n else chord[s - 1:s]
        fill_chord = src[np.arange(m) % len(src)]
    blank = np.tile(np.array(MASK_ID, tokens.dtype), (m, STEPS_PER_BAR, 1))
    return (np.concatenate([tokens[s - l:s], blank, tokens[s + n:s + n + r]]),
            np.concatenate([chord[s - l:s], np.asarray(fill_chord), chord[s + n:s + n + r]]), l, l, r)


# ---------------------------------------------------------------- Dataset

class POP909FreeHum(Dataset):
    """依「歌」切 train/val/test (8:1:1)，切分與 V5A1 相同（同 seed、同 mask_bars 時，val/test 的視窗與遮罩也相同）。

    cond       None = 訓練：每筆抽 η ~ U(0, eta_max) 的 free；字串（見 hum_warp_v5a3）= 固定條件
    eta_max    cond=None 時的變形強度上限；val 的 η 由固定種子決定
    bank, bank_p  以機率 bank_p 改用真實誤差移植
    acc_drop   以這個機率把前後文的低音、和聲、力度換成 MASK，並回傳 no_acc=True（訓練與評估要同時關掉和弦），
               模擬 HumTrans 那種只有旋律的輸入（實驗 B5）；val/test 只接受 0 或 1
    p_aligned  訓練時以這個機率改給逐格對齊的哼唱（實驗 B3）；val/test 不受影響
    max_stretch  > 0 時，只用「頭尾對齊不會把旋律拉長超過這個倍數」的遮罩。旋律只佔 B 段一小部分時，
               頭尾對齊會把它硬拉滿，原本的位置無從得知（val 約 15% 的視窗超過 1.25 倍）；0 = 不過濾
    skip       右側前後文再往後跳幾小節：n = m + skip。只支援 ≥ 0：n < m 時右側前後文會包含答案
    """

    def __init__(self, split="train", n_bars=16, mask_bars=(2, 4), hop=4, root=None, seed=0, theta=None,
                 sigma=(0.0, 2.0), bank=None, bank_p=0.0, aug=None, K=1, cond=None, eta_max=1.0, warp=None,
                 weights=W_ALIGNED, k_wrong=0.0, ctx_drop=0.0, skip=0, max_stretch=0.0,
                 limit=None, p_aligned=0.0, acc_drop=0.0, chord_path="token", dataset="pop909"):
        assert chord_path in PATHS, chord_path
        self.chord_path, self.dataset = chord_path, dataset
        assert max(mask_bars) + 2 <= n_bars, "遮罩前後至少各要 1 小節"
        if skip < 0:
            raise ValueError("skip 必須 ≥ 0：n < m 時右側前後文會包含標準答案")
        self.train, self.n_bars, self.mask_bars, self.seed = split == "train", n_bars, tuple(mask_bars), seed
        self.theta, self.sigma = dict(theta or DEFAULT_THETA), sigma
        self.bank, self.bank_p = bank, bank_p if bank is not None else 0.0
        self.aug = aug if (aug is not None and aug.active and self.train) else None
        self.K, self.cond, self.eta_max = K, parse_cond(cond) if cond else None, eta_max
        self.warp, self.weights = warp or WarpParams(), tuple(weights)
        self.k_wrong = k_wrong if self.train else 0.0
        self.ctx_drop = ctx_drop if self.train else 0.0
        self.skip, self.max_stretch = skip, max_stretch
        self.p_aligned = p_aligned if self.train else 0.0
        self.acc_drop = acc_drop if self.train else float(acc_drop >= 1)
        songs = load_all(root, dataset)
        parts = split_parts(songs, seed, dataset)
        self.split_hash, self.song_ids = split_hash(parts), parts[split]
        self.items = []                     # (歌, 段落 index, 段落, 起始小節, 遮罩)；train 的遮罩取用時才抽
        for sid in self.song_ids:
            for j, seg in enumerate(songs[sid]):
                for b in range(0, len(seg["tokens"]) - n_bars - skip + 1, hop):
                    choices = self._mask_choices(seg["tokens"][b:b + n_bars])
                    if choices:
                        span = None if self.train else self._draw(choices, np.random.default_rng((seed, int(sid), b)))
                        self.items.append((sid, j, seg, b, span))
        if limit and limit < len(self.items):
            pick = np.sort(np.random.default_rng(seed).choice(len(self.items), limit, replace=False))
            self.items = [self.items[i] for i in pick]

    def _mask_choices(self, tokens):
        mel_onset = (tokens[..., MEL] < HOLD).any(axis=1)
        heard = sounding(tokens[..., MEL].reshape(-1)) >= 0

        def usable(a, m):
            if not mel_onset[a:a + m].any():
                return False
            if not self.max_stretch:
                return True
            v = np.flatnonzero(heard[a * STEPS_PER_BAR:(a + m) * STEPS_PER_BAR])
            return m * STEPS_PER_BAR <= self.max_stretch * (v[-1] + 1 - v[0])

        return {m: starts for m in self.mask_bars
                if (starts := [a for a in range(1, self.n_bars - m) if usable(a, m)])}

    @staticmethod
    def _draw(choices, rng):
        m = int(rng.choice(list(choices)))
        return int(rng.choice(choices[m])), m

    def __len__(self):
        return len(self.items)

    def songs_of(self):
        return [i[0] for i in self.items]

    def __getitem__(self, i):
        sid, j, seg, b, span = self.items[i]
        n = self.n_bars
        if self.train:                      # 用 torch 的 RNG 取種子，各 worker 才不會重複
            base = int(torch.randint(2 ** 31, ()).item())
            rngs = [np.random.default_rng((base, q)) for q in range(4)]
        else:                               # 音高誤差與時間變形分開取種子：不同 K、不同 cond 看到同一份誤差
            rngs = [np.random.default_rng((self.seed, int(sid), b, q)) for q in range(1, 5)]
        r_src, r_bank, r_warp, r_misc = rngs
        every, ref = seg_chord(seg, self.chord_path), seg["cell"]
        if self.aug is not None:
            tokens, chord, k_aug, _ = self.aug.apply(sid, j, b, n, every[b:b + n], r_misc)
            ref = transpose_chord(ref[b:b + n], k_aug)
        else:
            tokens, chord, ref = seg["tokens"][b:b + n], every[b:b + n], ref[b:b + n]
        a, m = span if span is not None else self._draw(self._mask_choices(tokens), r_misc)
        if self.skip:                       # n = m + skip：接縫右側換成更後面的小節
            e, q = b + a + m, self.skip
            tokens = np.concatenate([tokens[:a + m], seg["tokens"][e + q:b + n + q]])
            chord = np.concatenate([chord[:a + m], every[e + q:b + n + q]])
            ref = np.concatenate([ref[:a + m], seg["cell"][e + q:b + n + q]])
        chord, ref = finalize(chord), finalize(ref)

        flat = tokens.reshape(-1, 4).astype(np.int64)
        T, lo, hi = len(flat), a * STEPS_PER_BAR, (a + m) * STEPS_PER_BAR
        mel, lead = flat[lo:hi, MEL], _sounding(flat[:lo, MEL])
        sigma = float(r_src.uniform(*self.sigma)) if isinstance(self.sigma, (tuple, list)) else float(self.sigma)
        if r_bank.random() < self.bank_p:
            pitch, onset = self.bank.transplant(mel, r_bank, lead_pitch=lead)
        else:
            pitch, onset = simulate_hum(mel, self.theta, sigma, r_src, lead_pitch=lead)

        eta = r_misc.uniform(0, self.eta_max)
        cond = self.cond or ("free", eta)
        if self.p_aligned and r_misc.random() < self.p_aligned:
            cond = ("aligned", 0.0)
        notes = token_notes(mel, lead)
        pitch, onset = make_hum(pitch, onset, notes, hi - lo, self.K, 1, cond, self.warp, r_warp)

        mask = np.zeros(T, bool)
        mask[lo:hi] = True
        x = flat.copy()
        x[mask] = MASK_ID
        if self.ctx_drop and r_misc.random() < self.ctx_drop:     # 只留接縫旁 1–2 小節，另一側不動
            keep = int(r_misc.integers(1, 3)) * STEPS_PER_BAR
            if r_misc.random() < 0.5:
                x[:max(0, lo - keep)] = MASK_ID
            else:
                x[hi + keep:] = MASK_ID
        no_acc = bool(self.acc_drop) and (self.acc_drop >= 1 or r_misc.random() < self.acc_drop)
        if no_acc:
            x[:, [BASS, HARM, VEL]] = np.array(MASK_ID)[[BASS, HARM, VEL]]
            chord, ref = np.zeros_like(chord), np.zeros_like(ref)  # 選 k* 時也不能看和弦
        hum, draft, k = pack_hum(pitch, onset, T, self.K, x[:, MEL], lo, hi, chord, self.weights)
        if self.k_wrong and r_misc.random() < self.k_wrong:
            draft = apply_k(draft, int(r_misc.choice(WRONG)))
        return {"x": torch.from_numpy(x), "target": torch.from_numpy(flat), "mask": torch.from_numpy(mask),
                "chord": torch.from_numpy(chord), "chord_ref": torch.from_numpy(ref), "hum": torch.from_numpy(hum),
                "draft": torch.from_numpy(draft), "k": torch.tensor(k), "no_acc": torch.tensor(no_acc)}


def make_pop_loader(split, batch_size=64, num_workers=4, **kw):
    ds = POP909FreeHum(split, **kw)
    return DataLoader(ds, batch_size, shuffle=ds.train, drop_last=ds.train, num_workers=num_workers,
                      pin_memory=torch.cuda.is_available(), persistent_workers=num_workers > 0)


# ---------------------------------------------------------------- 檢查

def _selftest():
    import time
    ok = True

    def check(name, cond):
        nonlocal ok
        ok &= bool(cond)
        print(f"  {'✓' if cond else '✗'} {name}")

    kw = dict(sigma=0.0, limit=200)
    al = POP909FreeHum("val", cond="aligned", **kw)
    f0, f4 = POP909FreeHum("val", cond="free:1", **kw), POP909FreeHum("val", cond="free:1", K=4, **kw)
    it, a4 = al[0], f4[0]
    L = int(it["mask"].sum())
    check("遮罩區全是 MASK，其餘等於答案", bool((it["x"][it["mask"]] == torch.tensor(MASK_ID)).all()
                                       and (it["x"][~it["mask"]] == it["target"][~it["mask"]]).all()))
    check("K=4 的哼唱長度是 4 倍", a4["hum"].shape[0] == 4 * len(it["mask"]) and bool((a4["hum"][4 * L:] == 0).all()))
    check("答案不受變形影響", all(torch.equal(al[i]["target"], f4[i]["target"]) for i in range(20)))
    check("同一筆取兩次完全相同（val）", all(torch.equal(f4[i]["hum"], f4[i]["hum"]) for i in range(5)))
    right = []
    for i in range(len(al)):
        s = al[i]
        mel, mk = s["target"][:, MEL].numpy(), s["mask"].numpy()
        ref = sounding(mel)[mk]
        d = s["draft"][:mk.sum()].numpy()
        both = (ref >= 0) & (d >= 0)
        right.append(np.mean(ref[both] == d[both]) if both.any() else np.nan)
    print(f"    完美哼唱＋自動對調的音高吻合率 {np.nanmean(right):.3f}")
    sk = POP909FreeHum("val", cond="aligned", skip=2, **kw)
    sid, j, seg, b, (a, m) = sk.items[0]
    s = sk[0]["target"].view(16, 16, 4).numpy()
    check("skip=2：接縫右側是再往後 2 小節", np.array_equal(s[a + m], seg["tokens"][b + a + m + 2]))
    tok, ch, a2, l, r = splice(seg["tokens"], seg["chord"], 8, 2, 4)
    check("splice：切 2 填 4 仍是 16 小節", len(tok) == 16 and l + 4 + r == 16
          and np.array_equal(tok[a2 + 4], seg["tokens"][10]) and np.array_equal(tok[a2 - 1], seg["tokens"][7]))
    st = POP909FreeHum("val", max_stretch=1.25, sigma=0.0, cond="free:0")
    cover = []
    for i in range(0, len(st), 10):
        s = st[i]
        v = np.flatnonzero(sounding(s["target"][:, MEL].numpy())[s["mask"].numpy()] >= 0)
        cover.append(int(s["mask"].sum()) / (v[-1] + 1 - v[0]))
    check(f"max_stretch=1.25：最大拉長 {max(cover):.2f} 倍，剩 {len(st)} 個視窗", max(cover) <= 1.25)
    tr = POP909FreeHum("train", mask_bars=range(1, 9), K=4, ctx_drop=1.0, k_wrong=0.1)
    t0 = time.time()
    ms = [int(tr[i]["mask"].sum()) // 16 for i in range(200)]
    check(f"訓練集抽得到 1–8 小節（{sorted(set(ms))}）", min(ms) >= 1 and max(ms) <= 8)
    print(f"    每筆 {(time.time() - t0) / 200 * 1000:.1f} ms；train {len(tr)} 個視窗")
    # ---- V5A3：和弦（若本 repo 未包含舊版 v5a2 檔案則略過回歸對照）
    try:
        from dataloader import POPloader_v5a2 as old
        from dataloader.augment_v5a2 import MidiAugment as OldAug, load_cache
    except ImportError:
        old = None
        print("  - 略過 V5A2 回歸對照（未包含舊版 POPloader_v5a2.py / augment_v5a2.py）")
    if old is not None:
        from dataloader.augment_v5a3 import MidiAugment
        same = lambda p, q: all(torch.equal(p[k], q[k]) for k in ("x", "target", "mask", "hum", "draft", "k", "no_acc")) \
            and torch.equal(p["chord"][:, :4], q["chord"].repeat_interleave(16, 0))
        for tag, kw in (("V5A1 式（aligned、K=1）", dict(cond="aligned")), ("V5A2 式（自由、K=4）", dict(K=4, max_stretch=1.25)),
                        ("skip=2", dict(K=4, cond="free:0.5", skip=2))):
            p, q = POP909FreeHum("val", chord_path="bar", **kw), old.POP909FreeHum("val", **kw)
            check(f"bar 模式和 V5A2 逐筆相同：{tag}", len(p) == len(q) and all(same(p[i], q[i]) for i in range(0, len(p), 5)))
        cache = load_cache()
        kw = dict(K=4, max_stretch=1.25, k_wrong=0.1)
        p = POP909FreeHum("train", chord_path="bar", aug=MidiAugment(cache, mode="retok"), **kw)
        q = old.POP909FreeHum("train", aug=OldAug(cache, mode="retok"), **kw)

        def take(ds, i):
            torch.manual_seed(i)
            return ds[i]

        check("bar 模式和 V5A2 逐筆相同：訓練集＋移調增強", len(p) == len(q) and all(same(take(p, i), take(q, i)) for i in range(0, len(p), 40)))
        t = POP909FreeHum("train", aug=MidiAugment(cache, mode="retok"), **kw)
        check("換成逐格和弦不改變 token、遮罩與哼唱；chord_ref 永遠是逐格和弦", all(
            torch.equal(u["x"], v["x"]) and torch.equal(u["hum"], v["hum"]) and torch.equal(u["chord"], v["chord_ref"])
            for u, v in ((take(t, i), take(p, i)) for i in range(0, len(t), 200))))
    segs = [g for v in load_all().values() for g in v]
    bar, cel = np.concatenate([g["chord"] for g in segs]), np.concatenate([g["cell"] for g in segs])
    one = (cel[:, :, :2] == cel[:, :1, :2]).all((1, 2))
    agree = (bar[one][:, :2] == cel[one][:, 0, :2]).all(1)
    check(f"只有一個和弦的小節：逐格和 longest_overlap 一致 {agree.mean():.2%}", agree.mean() > 0.995)
    print(f"    多和弦小節 {1 - one.mean():.1%}（{len(one)} 小節）；低音 ≠ 根音的格 {(cel[..., 4] != cel[..., 0]).mean():.1%}")
    print("全部通過" if ok else "有項目沒通過")
    return ok


if __name__ == "__main__":
    if "--write-split" in sys.argv:
        write_split()
    else:
        sys.exit(0 if _selftest() else 1)
