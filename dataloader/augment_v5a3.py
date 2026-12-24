"""【V5A3】POP909 MIDI 增強；快取檔 aug_v5a1_*.pkl 內容相同，直接共用（複製自 augment_v5a1.py，獨立維護）。

v3_AH：POP909 MIDI augmentation（只用在訓練；val／test、HumTrans 一律不增強）。

    移調   k ~ U{允許的位移}，預設 −5..+6（12 個音級各一次）
    力度   s ~ U(0.8, 1.2)，在「分級之前」縮放：vel' = bin(clip(s · v̄, 1, 127))，v̄ 是這格起音的原始平均力度

和圖 v3_AH 的式 (1)(2) 對照，這裡刻意做了三個決定：
 1. 移調方式（mode）
    "token"（預設）聲部在 k=0 切好就固定：mel、bass 起音 +k，harm 的 12-bit 音級集合循環位移 k。
                   音的角色不隨移調改變；代價是 bass stream 會出現 k=0 時不會有的音高（≥ BASS_MAX）。
    "retok"        在 MIDI 音符層移調後重新切聲部（BASS_MAX=55 是絕對門檻）。和 val／test 的切法一致，
                   但 POP909 的伴奏大量落在 G3 附近，實測 bass 起音數在 k=−5 是 1.65 倍、k=+6 只剩 0.53 倍：
                   同一首歌換個調，bass 線就變了，等於讓聲部定義依調而變。所以不當預設，只留作對照。
 2. 力度在分級前縮放。對分級後的 token 乘 s（⌊s·vel⌋）會跑出 8 = NONE，也會讓 NONE ⇔ 沒有起音 失效。
 3. H2（--holdout-keys）：只從「移調後整個視窗都不落在留出調」的 k 裡抽。
    否則增強會把 seen 的歌移進留出的調，unseen 調就不再 unseen，H2 失去意義。
和弦：root、tonic 一起 +k (mod 12)，NO_ROOT 不動；quality、mode 不變。所以 --chord rel 的和弦輸入
對移調不變，--chord abs 才會看到差別（這正是 H2 的 2×2 要比的東西）。
哼唱特徵是相對音高（減中位數），移調後的 g(·) 與誤差移植照常在移調後的旋律上做。

    python dataloader/augment_v5a3.py --build     # 建快取（~/.cache/pop909_infilling/aug_*.pkl）並檢查 k=0 和 v3 一致
"""
import argparse
import os
import pickle
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataloader.pop_common import (BEATS_PER_BAR, HOLD, NO_ROOT, STEPS_PER_BAR, STEPS_PER_BEAT,  # noqa: E402
                                  key_signature)
from dataloader.chord_timeline_v5a3 import transpose_chord  # noqa: E402
from dataloader.pop909cl_v5a3 import list_songs, read_song  # noqa: E402
from dataloader.POPloader_v5a3 import (ACC_TRACKS, BASS, BASS_MAX, CACHE_DIR, DATA_ROOT, HARM, MEL, NO_VEL, N_VEL_BINS,  # noqa: E402
                                     VEL, default_root, load_all, read_tracks, tracks_to_grid)

SHIFTS = tuple(range(-5, 7))
AUG_VERSION = 1


# ---------------------------------------------------------------- 快取

def _shift_tracks(tracks, k):
    return {name: [(a, b, p + k, v) for a, b, p, v in notes if 0 <= p + k <= 127]
            for name, notes in tracks.items()}


def _vel_raw(tracks, beat_times):
    """(步數,) 這格所有起音的原始平均力度；沒有起音為 0。邏輯同 tracks_to_grid 的力度部分。"""
    n_steps = (len(beat_times) - 1) * STEPS_PER_BEAT
    beat_idx = np.arange(len(beat_times))
    tot, cnt = np.zeros(n_steps), np.zeros(n_steps)
    for name in (*ACC_TRACKS, "MELODY"):
        for start, _, _, vel in tracks.get(name, []):
            if not beat_times[0] - 0.05 <= start < beat_times[-1]:
                continue
            s = int(round(np.interp(start, beat_times, beat_idx) * STEPS_PER_BEAT))
            if s < n_steps:
                tot[s] += vel
                cnt[s] += 1
    return np.where(cnt > 0, tot / np.maximum(cnt, 1), 0.0).astype(np.float32)


def _shifted(tracks, beat_times, segments, shifts):
    """segments：[[小節起點格, …]]。每段回傳每種移調的 token 與原始力度。"""
    grids = np.stack([tracks_to_grid(_shift_tracks(tracks, k), beat_times) for k in shifts]).astype(np.int16)
    vraw = _vel_raw(tracks, beat_times)
    return [{"tokens": np.stack([grids[:, s:s + STEPS_PER_BAR] for s in steps], axis=1),
             "vel_raw": np.stack([vraw[s:s + STEPS_PER_BAR] for s in steps])} for steps in segments]


def load_song_shifts(song_dir, shifts=SHIFTS):
    """和 POPloader_v3.load_song 切出相同的段落，但每段有 len(shifts) 種移調的 token 與原始力度。

    回傳 [{"tokens": (len(shifts), bars, 16, 4) int16, "vel_raw": (bars, 16) float32}]，順序與 load_song 相同。
    """
    song_dir = Path(song_dir)
    beats = np.loadtxt(song_dir / "beat_midi.txt")
    times, downbeats = beats[:, 0], np.flatnonzero(beats[:, 2])
    gaps = np.diff(downbeats)
    if len(gaps) == 0 or np.bincount(gaps).argmax() != BEATS_PER_BAR:
        return []
    tracks = read_tracks(song_dir / f"{song_dir.name}.mid")
    segments, cur = [], []
    for beat, gap in zip(downbeats, gaps):
        if gap == BEATS_PER_BAR:
            cur.append(beat * STEPS_PER_BEAT)
        elif cur:
            segments.append(cur)
            cur = []
    if cur:
        segments.append(cur)
    return _shifted(tracks, times, segments, shifts)


def load_song_shifts_cl(midi_path, csv_path, shifts=SHIFTS):
    song = read_song(midi_path, csv_path)
    if song is None:
        return []
    tracks, beat_times, segments, *_ = song
    return _shifted(tracks, beat_times, segments, shifts)


def _job(d):
    return d.name, load_song_shifts(d)


def _job_cl(item):
    sid, midi_path, csv_path = item
    return sid, load_song_shifts_cl(midi_path, csv_path)


def cache_path(root=None, dataset="pop909"):
    root = default_root(dataset) if root is None else root
    tag = "aug_v5a3_cl" if dataset == "pop909_cl" else "aug_v5a1"       # 原版的快取和 V5A1、V5A2 共用
    return CACHE_DIR / f"{tag}_{AUG_VERSION}_{zlib.crc32(str(root).encode()):08x}_{SHIFTS[0]}_{SHIFTS[-1]}.pkl"


def build_cache(root=None, jobs=16, dataset="pop909"):
    root = default_root(dataset) if root is None else root
    with ProcessPoolExecutor(jobs) as ex:
        if dataset == "pop909_cl":
            out = dict(ex.map(_job_cl, list_songs(root), chunksize=4))
        else:
            dirs = sorted(d for d in Path(root).iterdir() if d.is_dir() and d.name.isdigit())
            out = dict(ex.map(_job, dirs, chunksize=4))
    path = cache_path(root, dataset)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)
    return out


def load_cache(root=None, dataset="pop909"):
    path = cache_path(root, dataset)
    if not path.exists():
        sys.exit(f"找不到 {path}：先跑 python dataloader/augment_v5a3.py --build --dataset {dataset}")
    with open(path, "rb") as f:
        return pickle.load(f)


# ---------------------------------------------------------------- 增強

def vel_bins(v):
    """向量版 POPloader_v3.vel_bin。"""
    return np.clip((np.rint(v).astype(np.int64) - 1) // 16, 0, N_VEL_BINS - 1)


def shift_tokens(tokens, k):
    """token 層移調：mel、bass 的起音 +k（HOLD、REST 不動），harm 音級集合循環位移 k。"""
    t = tokens.copy()
    for c in (MEL, BASS):
        on = t[..., c] < HOLD
        t[..., c] = np.where(on, np.clip(t[..., c] + k, 0, 127), t[..., c])
    r = k % 12
    h = t[..., HARM]
    t[..., HARM] = ((h << r) | (h >> (12 - r))) & 0xFFF
    return t


class MidiAugment:
    """訓練時的 POP909 MIDI augmentation。apply() 給 POP909HumInfillingV35._window 用。"""

    def __init__(self, cache, transpose=(-5, 6), vel_scale=(0.8, 1.2), holdout_keys=(), mode="token",
                 pitch_range=(0, 127), into_holdout=False):
        """pitch_range   式 (2) 的 K(x)：移調後 mel、bass 的起音都要在這個範圍內，否則這個 k 不抽
        into_holdout  True = 圖 v3_AH (D) 的做法：允許移調進留出調，H2 改看交互作用 Δ_int（式 15）"""
        lo, hi = transpose
        assert mode in ("token", "retok"), mode
        assert SHIFTS[0] <= lo <= 0 <= hi <= SHIFTS[-1], f"移調範圍要在快取的 {SHIFTS[0]}..{SHIFTS[-1]} 內且含 0"
        self.cache, self.vel_scale, self.mode = cache, tuple(vel_scale), mode
        self.shifts = list(range(lo, hi + 1))
        self.holdout = np.asarray([] if into_holdout else sorted(holdout_keys), int)
        self.pitch_range = tuple(pitch_range)

    @property
    def active(self):
        return len(self.shifts) > 1 or self.vel_scale != (1.0, 1.0)

    def allowed(self, chord, tokens=None):
        """K(x)：這個視窗可以用的移調。移調後 mel、bass 起音都在 pitch_range 內，
        且（into_holdout=False 時）每一小節的調號都不在留出調裡。k=0 永遠可用。"""
        ks = self.shifts
        if tokens is not None:
            p = tokens[..., (MEL, BASS)]
            p = p[p < HOLD]
            if len(p):
                lo, hi = self.pitch_range
                ks = [k for k in ks if lo <= p.min() + k and p.max() + k <= hi]
        if len(self.holdout):
            sig = key_signature(chord)
            ks = [k for k in ks if not np.isin((sig + k) % 12, self.holdout).any()]
        return ks or [0]

    def apply(self, sid, j, b, n_bars, chord, rng):
        """chord (n_bars,16,5) 或 (n_bars,4)。回傳 (tokens (n_bars,16,4) int64, 移調後的 chord, k, s)。"""
        seg = self.cache[sid][j]
        k = int(rng.choice(self.allowed(chord, seg["tokens"][SHIFTS.index(0), b:b + n_bars])))
        if self.mode == "retok":
            tokens = seg["tokens"][SHIFTS.index(k), b:b + n_bars].astype(np.int64)
        else:
            tokens = shift_tokens(seg["tokens"][SHIFTS.index(0), b:b + n_bars].astype(np.int64), k)
        s = float(rng.uniform(*self.vel_scale))
        if s != 1.0:
            has = tokens[..., VEL] != NO_VEL
            tokens[..., VEL] = np.where(has, vel_bins(np.clip(seg["vel_raw"][b:b + n_bars] * s, 1, 127)), NO_VEL)
        return tokens, transpose_chord(chord, k), k, s


# ---------------------------------------------------------------- 檢查

def _check(aug, dataset="pop909"):
    songs = load_all(dataset=dataset)
    ok = True
    n_seg = n_bars = 0
    bass_move, high, n_bass = [], {}, 0
    for sid, segs in songs.items():
        a = aug.get(sid, [])
        if len(a) != len(segs):
            print(f"  ✗ {sid}：段落數 {len(a)} ≠ v3 {len(segs)}")
            ok = False
            continue
        for seg, sa in zip(segs, a):
            t0 = sa["tokens"][SHIFTS.index(0)].astype(np.int64)
            same = np.array_equal(t0, seg["tokens"])
            vb = np.where(seg["tokens"][..., VEL] != NO_VEL, vel_bins(np.maximum(sa["vel_raw"], 1)), NO_VEL)
            same &= np.array_equal(vb, seg["tokens"][..., VEL])
            if not same:
                print(f"  ✗ {sid}：k=0 的 token 或力度和 v3 快取不同")
                ok = False
            n_seg += 1
            n_bars += len(t0)
            for i, k in enumerate(SHIFTS):        # 旋律應該剛好 +k
                mel0, melk = t0[..., MEL], sa["tokens"][i][..., MEL].astype(np.int64)
                on = mel0 < 128
                ok &= bool(np.array_equal(melk[on], mel0[on] + k) and np.array_equal(melk[~on], mel0[~on]))
            on0 = (t0[..., BASS] < HOLD).sum()
            if on0:
                bass_move.append([(sa["tokens"][i][..., BASS] < HOLD).sum() / on0 for i in range(len(SHIFTS))])
            for k in (-5, 6):                     # token 模式：harm 位移 −k 回得去、音級數不變
                tk = shift_tokens(t0, k)
                ok &= bool(np.array_equal(shift_tokens(tk, -k)[..., HARM], t0[..., HARM]))
                b0 = t0[..., BASS][t0[..., BASS] < HOLD]
                high.setdefault(k, []).append(((b0 + k) >= BASS_MAX).sum())
            n_bass += len(t0[..., BASS][t0[..., BASS] < HOLD])
    print(f"  {'✓' if ok else '✗'} {n_seg} 段、{n_bars} 小節：k=0 與 v3 完全相同、旋律逐格 +k")
    r = np.mean(np.array(bass_move), axis=0)
    print("  retok：bass 起音數相對 k=0（重新切聲部，會隨 k 變）:",
          " ".join(f"{k:+d}:{v:.2f}" for k, v in zip(SHIFTS, r)))
    print(f"  token：bass 起音數不變；k=+6 時 {sum(high[6]) / n_bass:.1%} 的 bass 起音 ≥ BASS_MAX（val／test 不會出現），"
          f"k=−5 時 {sum(high[-5]) / n_bass:.1%}")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--dataset", choices=["pop909", "pop909_cl"], default="pop909")
    a = ap.parse_args()
    cache = build_cache(jobs=a.jobs, dataset=a.dataset) if a.build else load_cache(dataset=a.dataset)
    sys.exit(0 if _check(cache, a.dataset) else 1)
