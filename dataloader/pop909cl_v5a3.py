"""【V5A3】POP909-CL 的 parser（規格第 3 節）。https://github.com/AndyWeasley2004/POP909-CL-Dataset（MIT）

    POP909_processed/NNN.mid        修正過小節線的 MIDI：MELODY、BRIDGE、PIANO 三軌音符，拍號在第 0 軌
    POP909_chord_labels/NNN.csv     offset_qb（四分音符）、root、quality、bass（音名）、local_key（小寫 = 小調）

時間一律用「四分音符」（tick / PPQ）當單位，和弦 CSV 本來就是這個單位，不必經過秒。4/4 的一拍 = 一個四分音符，
所以格點化直接沿用 POPloader_v5a3.tracks_to_grid。小節線只看拍號事件（強拍已由資料集修正）。
只有 edges（逐格對齊的錄音用）換算成秒：CL 版每首固定 0.6 秒一拍（100 BPM），不是歌曲原本的速度。

    python dataloader/pop909cl_v5a3.py       # 自我檢查（讀整個資料集，約 1 分鐘）
"""
import csv
import math
import sys
from pathlib import Path

import mido
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataloader.chord_timeline_v5a3 import chord_at_cells, label_at  # noqa: E402
from dataloader.pop_common import (BEATS_PER_BAR, MODES, NO_ROOT, QUALITIES, STEPS_PER_BAR, STEPS_PER_BEAT,  # noqa: E402
                                  longest_overlap, parse_root)
from dataloader.POPloader_v5a3 import tracks_to_grid  # noqa: E402

# CL 的性質名稱 -> 本專案的詞彙。+7（增七和弦，全資料集 4 次）沒有對應，併到 aug。
QUALITY_MAP = {"M": "maj", "m": "min", "o": "dim", "+": "aug", "sus2": "sus2", "sus4": "sus4", "D7": "7", "M7": "maj7",
               "m7": "min7", "/o7": "hdim7", "o7": "dim7", "mM7": "minmaj7", "+7": "aug"}
QUALITY_MERGE = {"+7": "aug"}
NONE = (NO_ROOT, 0, NO_ROOT)


def list_songs(root):
    """-> [(song_id, midi 路徑, csv 路徑)]，只列兩個檔都有的歌。"""
    mids = sorted(p for p in (Path(root) / "POP909_processed").glob("*.mid") if p.stem.isdigit())
    return [(p.stem, p, c) for p in mids if (c := Path(root) / "POP909_chord_labels" / f"{p.stem}.csv").exists()]


def read_midi(path):
    """-> ({音軌名: [(onset, offset, pitch, vel)]，單位四分音符}、拍號 [(時間, 分子, 分母)]、秒數換算函式)。"""
    mid = mido.MidiFile(path)
    ppq, tracks, meters, tempi = mid.ticks_per_beat, {}, [], {0: 500_000}
    for track in mid.tracks:
        tick, active = 0, {}
        for msg in track:
            tick += msg.time
            if msg.type == "set_tempo":
                tempi[tick] = msg.tempo
            elif msg.type == "time_signature":
                meters.append((tick / ppq, msg.numerator, msg.denominator))
            elif msg.type == "note_on" and msg.velocity > 0:
                active.setdefault(msg.note, []).append((tick, msg.velocity))
            elif msg.type in ("note_on", "note_off") and active.get(msg.note):
                on, vel = active[msg.note].pop(0)
                tracks.setdefault(track.name, []).append((on / ppq, tick / ppq, int(msg.note), int(vel)))
    ticks = np.array(sorted(tempi), float)
    spq = np.array([tempi[int(t)] for t in ticks]) / 1e6            # 每四分音符幾秒
    at = np.r_[0.0, np.cumsum(np.diff(ticks / ppq) * spq[:-1])]

    def seconds(q):
        i = np.searchsorted(ticks / ppq, q, side="right") - 1
        return at[i] + (np.asarray(q) - ticks[i] / ppq) * spq[i]

    return tracks, sorted(meters) or [(0.0, 4, 4)], seconds


def bar_list(meters, end):
    """拍號事件 -> [(起點, 是不是 4/4)]，蓋到 end（四分音符）為止。"""
    bars, t, i = [], 0.0, 0
    num, den = 4, 4
    while t < end - 1e-6:
        while i < len(meters) and meters[i][0] <= t + 1e-6:
            _, num, den = meters[i]
            i += 1
        nxt = t + num * 4 / den
        if i < len(meters) and meters[i][0] < nxt - 1e-6:           # 小節中間換拍號：這一小節提早結束，不算 4/4
            bars.append((t, False))
            t = meters[i][0]
            continue
        bars.append((t, (num, den) == (BEATS_PER_BAR, 4)))
        t = nxt
    return bars


def read_labels(path, end):
    """CSV -> (和弦區間 [(s, e, (root, quality, bass))]、調性區間 [(s, e, (tonic, mode))])，單位四分音符。"""
    with open(path, newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: float(r["offset_qb"]))
    starts = [float(r["offset_qb"]) for r in rows]
    chords, keys = [], []
    for r, s, e in zip(rows, starts, [*starts[1:], max(end, starts[-1] + 1e-3)]):
        if e <= s:
            continue
        value = NONE if r["root"] == "N" else (parse_root(r["root"]), QUALITIES.index(QUALITY_MAP[r["quality"]]),
                                              parse_root(r["bass"]))
        chords.append((s, e, value))
        k = r["local_key"]
        if k != "N":
            keys.append((s, e, (parse_root(k[0].upper() + k[1:]), MODES.index("min" if k[0].islower() else "maj"))))
    return chords, keys


def read_song(midi_path, csv_path):
    """兩個 loader 共用：-> (tracks, 整首的 beat 格線, 4/4 段落 [[小節起點格, …]], 和弦區間, 調性區間, 秒數換算)。
    多數小節不是 4/4 的歌回傳 None（和原版 POP909 的規則相同）。"""
    tracks, meters, seconds = read_midi(midi_path)
    notes = [n for name in ("MELODY", "BRIDGE", "PIANO") for n in tracks.get(name, [])]
    if not notes:
        return None
    bars = bar_list(meters, max(n[1] for n in notes))
    if not bars or sum(ok for _, ok in bars) * 2 < len(bars):
        return None
    total = math.ceil(max(bars[-1][0] + BEATS_PER_BAR, max(n[1] for n in notes))) + 1
    beat_times = np.arange(total + 1, dtype=float)
    segments, cur = [], []
    for start, ok in bars:
        step = int(round(start * STEPS_PER_BEAT))
        if ok and abs(start * STEPS_PER_BEAT - step) < 1e-6:        # 起點要落在 16 分格上
            cur.append(step)
        elif cur:
            segments.append(cur)
            cur = []
    if cur:
        segments.append(cur)
    chords, keys = read_labels(csv_path, float(total))
    if not keys:
        return None
    return tracks, beat_times, segments, chords, keys, seconds


def load_song_cl(midi_path, csv_path):
    """和 POPloader_v5a3.load_song 同樣的輸出格式。"""
    song = read_song(midi_path, csv_path)
    if song is None:
        return []
    tracks, beat_times, segments, chords, keys, seconds = song
    grid = tracks_to_grid(tracks, beat_times)
    edges = np.arange(len(grid) + 1) / STEPS_PER_BEAT               # 四分音符
    mid = (edges[:-1] + edges[1:]) / 2
    now = chord_at_cells(chords, edges)
    cells = np.concatenate([now[:, :2], np.array(label_at(keys, mid), np.int64), now[:, 2:]], 1)
    pairs = [(s, e, v[:2]) for s, e, v in chords]                   # 每小節版（--chord-path bar）只看根音與性質
    sec = seconds(edges)
    out = []
    for steps in segments:
        conds = []
        for step in steps:
            a, b = step / STEPS_PER_BEAT, step / STEPS_PER_BEAT + BEATS_PER_BAR
            chord = longest_overlap(pairs, a, b, (NO_ROOT, 0))
            key = longest_overlap(keys, a, b, None) or label_at(keys, [(a + b) / 2])[0]
            conds.append([*chord, *key])
        out.append({"tokens": np.stack([grid[s:s + STEPS_PER_BAR] for s in steps]), "chord": np.array(conds),
                    "cell": np.stack([cells[s:s + STEPS_PER_BAR] for s in steps]),
                    "edges": np.stack([sec[s:s + STEPS_PER_BAR + 1] for s in steps])})
    return out


def _selftest():
    from dataloader.POPloader_v5a3 import DATA_ROOT, default_root, load_all, song_split, split_parts
    ok = True

    def check(name, cond):
        nonlocal ok
        ok &= bool(cond)
        print(f"  {'✓' if cond else '✗'} {name}")

    check("性質對照的結果都在詞彙表裡", set(QUALITY_MAP.values()) <= set(QUALITIES))
    check("拍號切小節：4/4、2/4、4/4", [(t, f) for t, f in bar_list([(0, 4, 4), (8, 2, 4), (10, 4, 4)], 14)]
          == [(0, True), (4, True), (8, False), (10, True)])
    root = default_root("pop909_cl")
    files = list_songs(root)
    check(f"找到 {len(files)} 首（README：906）", len(files) == 906)

    marks, hit, n, low = [], 0, 0, 0
    for sid, m, c in files[::30]:
        mid = mido.MidiFile(m)
        t, at = 0, []
        for msg in mid.tracks[0]:
            t += msg.time
            if msg.type == "marker":
                at.append(t / mid.ticks_per_beat)
        chords, _ = read_labels(c, 1e4)
        onsets = np.array([s for s, _, _ in chords])
        marks.append(np.mean([np.abs(onsets - x).min() < 0.01 for x in at]))
        sounding = read_midi(m)[0].get("CHORDS", [])
        for s, e, (r, q, b) in chords:
            x = s + min(0.25, (e - s) / 2)
            pcs = sorted(p for a, z, p, _ in sounding if a <= x < z)
            if r != NO_ROOT and pcs:
                n += 1
                hit += r in {p % 12 for p in pcs}
                low += pcs[0] % 12 == b
    check(f"CSV 和弦起點對得上 MIDI marker：{np.mean(marks):.2%}", np.mean(marks) > 0.98)
    check(f"CSV 根音在 CHORDS 軌實際發聲的音裡 {hit / n:.2%}、低音是最低音 {low / n:.2%}", hit / n > 0.98 and low / n > 0.98)

    songs, orig = load_all(dataset="pop909_cl"), load_all(DATA_ROOT)
    use = {s for s, v in songs.items() if v}
    segs = [g for v in songs.values() for g in v]
    n_bars = sum(len(g["tokens"]) for g in segs)
    print(f"    可用（多數小節 4/4）{len(use)} 首、{len(segs)} 段、{n_bars} 小節；原版 {sum(bool(v) for v in orig.values())} 首、"
          f"{sum(len(g['tokens']) for v in orig.values() for g in v)} 小節")
    cell = np.concatenate([g["cell"] for g in segs])
    check("和弦欄位範圍正確", cell[..., 0].max() <= 12 and cell[..., 1].max() < len(QUALITIES) and cell[..., 2].max() < 12
          and set(np.unique(cell[..., 3])) <= {0, 1} and cell[..., 4].max() <= 12)
    tok = np.concatenate([g["tokens"] for g in segs])
    mel, chord_tone = tok[..., 0].reshape(-1), cell.reshape(-1, 5)
    from src.eval_utils import CHORD_TONES
    on = (mel < 128) & (chord_tone[:, 1] > 0)
    rate = np.mean([(int(p) - r) % 12 in CHORD_TONES[QUALITIES[q]] for p, r, q in
                    zip(mel[on][::5], chord_tone[on][::5, 0], chord_tone[on][::5, 1])])
    check(f"旋律起音落在當格和弦音上 {rate:.1%}（原版逐格約 0.65）", rate > 0.6)
    check("時間對得上：每格 0.15 秒", all(np.allclose(np.diff(g["edges"], axis=1), 0.15, atol=1e-3) for g in segs[::20]))
    multi = np.mean((cell[..., :2] != cell[:, :1, :2]).any((1, 2)))
    print(f"    多和弦小節 {multi:.1%}；低音 ≠ 根音的格 {np.mean(cell[..., 4] != cell[..., 0]):.1%}；小調格 {cell[..., 3].mean():.1%}")

    base, new = song_split(orig), split_parts(songs, 0, "pop909_cl")
    check("val／test 都是原版同一組歌的子集", set(new["val"]) <= set(base["val"]) and set(new["test"]) <= set(base["test"]))
    check("可用的歌每首剛好分到一組", sorted(new["train"] + new["val"] + new["test"]) == sorted(use))
    check("原版的切分和改動前相同", split_parts(orig, 0, "pop909") == base)
    print("    " + "、".join(f"{k} {len(v)} 首" for k, v in new.items()))
    print("全部通過" if ok else "有項目沒通過")
    return ok


if __name__ == "__main__":
    sys.exit(0 if _selftest() else 1)
