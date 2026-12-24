"""【V5A3】逐格和弦：每個 16 分格取「格中心所在」的和弦與調性（規格第 2 節，式 30）。

取代 V5A2 的 longest_overlap（每小節只留重疊最長的一個和弦）。兩種和弦路徑用同一種形狀，其餘程式不必分兩套：
    token  每格一個當下和弦
    bar    V5A2 的每小節和弦重複 16 格（回歸測試與 ablation 用），沒有低音

快取與切片時是 (小節, 16, 5) = [root, quality, tonic, mode, bass]；交給模型前用 finalize 攤平成 (T, 6)，
最後一欄是「這格換和弦」旗標，以視窗內的前一格判斷，所以切 n 填 m 的接縫也正確。

    python dataloader/chord_timeline_v5a3.py      # 自我檢查
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataloader.pop_common import NO_ROOT, STEPS_PER_BAR, STEPS_PER_BEAT, longest_overlap, parse_chord  # noqa: E402

N_CHORD = 6                                         # 模型輸入的欄數
ROOT_, QUAL, TONIC, MODE, BASS_, ONSET = range(N_CHORD)
PATHS = ("bar", "token")
_DEGREE = {1: 0, 2: 2, 3: 4, 4: 5, 5: 7, 6: 9, 7: 11, 9: 14, 11: 17, 13: 21}


def parse_chord_bass(label):
    """'C#:min7/b7' -> (root, quality, bass)。斜線後是相對根音的級數；沒有斜線時低音 = 根音；N -> (12, 0, 12)。"""
    root, quality = parse_chord(label)
    if root == NO_ROOT:
        return root, quality, NO_ROOT
    _, _, deg = label.partition("/")
    if not deg:
        return root, quality, root
    step = _DEGREE[int(deg.lstrip("#b"))] + deg.count("#") - deg.count("b")
    return root, quality, (root + step) % 12


def cell_edges(beat_times):
    """(拍數,) 拍點 -> (4·(拍數−1) + 1,) 格起點；每拍等分 4 格（式 29）。"""
    n = len(beat_times)
    return np.interp(np.arange((n - 1) * STEPS_PER_BEAT + 1) / STEPS_PER_BEAT, np.arange(n), beat_times)


def label_at(intervals, t, default=None):
    """每個時間點 t 所在區間的標籤；不在任何區間時給 default（None = 取時間上最近的區間）。intervals 依時間排序。"""
    starts = np.array([s for s, _, _ in intervals])
    out = []
    for x, i in zip(t, np.searchsorted(starts, t, side="right") - 1):
        if i >= 0 and x < intervals[i][1]:
            out.append(intervals[i][2])
        elif default is not None:
            out.append(default)
        else:
            out.append(min(intervals, key=lambda k: max(k[0] - x, x - k[1]))[2])
    return out


def chord_at_cells(chords, edges):
    """chords：[(start, end, (root, quality, bass))]；edges (T+1,) 格起點 -> (T, 3)。不在任何區間 -> N。"""
    mid = (edges[:-1] + edges[1:]) / 2
    return np.array(label_at(chords, mid, (NO_ROOT, 0, NO_ROOT)), np.int64).reshape(-1, 3)


def chord_onset_flags(c):
    """(T, ≥5) -> (T,)：和前一格的根音、性質或低音不同 = 1；第 0 格 = 1。調性改變不算換和弦。"""
    v = c[:, [ROOT_, QUAL, BASS_]]
    return np.r_[1, (v[1:] != v[:-1]).any(1)].astype(np.int64)


def repeat_bars(chord):
    """V5A2 的 (bars, 4) -> (bars, 16, 5)。低音沒有資訊，一律填「無」。"""
    chord = np.asarray(chord)
    c = np.concatenate([chord, np.full((len(chord), 1), NO_ROOT, chord.dtype)], 1)
    return np.repeat(c[:, None], STEPS_PER_BAR, 1)


def seg_chord(seg, path):
    """一段歌的和弦 (bars, 16, 5)。"""
    assert path in PATHS, path
    return seg["cell"] if path == "token" else repeat_bars(seg["chord"])


def finalize(chord):
    """視窗的 (n_bars, 16, 5) -> 模型輸入 (T, 6)。"""
    c = np.asarray(chord).reshape(-1, 5).astype(np.int64)
    return np.concatenate([c, chord_onset_flags(c)[:, None]], 1)


def transpose_chord(chord, k):
    """(..., 4 或 5) 移調 k 半音：root、tonic、bass 一起 +k (mod 12)；無和弦、quality、mode 不變。"""
    c = np.array(chord)
    for i in (ROOT_, BASS_)[:c.shape[-1] - 3]:
        c[..., i] = np.where(c[..., i] != NO_ROOT, (c[..., i] + k) % 12, NO_ROOT)
    c[..., TONIC] = (c[..., TONIC] + k) % 12
    return c


def multi_chord_bars(chord):
    """(T, ≥2) -> (T,) bool：這格所在的小節有沒有兩個以上不同的和弦（根音＋性質）。"""
    v = np.asarray(chord)[:, :2].reshape(-1, STEPS_PER_BAR, 2)
    return np.repeat((v != v[:, :1]).any((1, 2)), STEPS_PER_BAR)


def _selftest():
    ok = True

    def check(name, cond):
        nonlocal ok
        ok &= bool(cond)
        print(f"  {'✓' if cond else '✗'} {name}")

    check("轉位低音：C/3 = E、C#:min7/b7 = B、沒有斜線 = 根音",
          parse_chord_bass("C:maj/3")[2] == 4 and parse_chord_bass("C#:min7/b7")[2] == 11 and parse_chord_bass("G:7")[2] == 7)
    edges = cell_edges(np.arange(9) * 0.5)                      # 兩小節，每拍 0.5 秒
    c, g = parse_chord_bass("C:maj"), parse_chord_bass("G:7/3")
    cells = chord_at_cells([(0.0, 1.0, c), (1.0, 4.0, g)], edges)
    check("同一小節兩個和弦：前 8 格與後 8 格不同", (cells[:8] == c).all() and (cells[8:] == g).all())
    check("標註邊界有 ±20 ms 誤差時結果不變",
          np.array_equal(chord_at_cells([(0.0, 1.02, c), (1.02, 4.0, g)], edges), cells)
          and np.array_equal(chord_at_cells([(0.0, 0.98, c), (0.98, 4.0, g)], edges), cells))
    check("第二小節只有一個和弦：和 longest_overlap 相同",
          (cells[16:, :2] == longest_overlap([(0.0, 1.0, c[:2]), (1.0, 4.0, g[:2])], 2.0, 4.0, None)).all())
    check("沒有標註的地方是 N", (chord_at_cells([(0.0, 1.0, c)], edges)[8:] == (NO_ROOT, 0, NO_ROOT)).all())
    full = np.concatenate([cells[:, :2], np.zeros((32, 2), int), cells[:, 2:]], 1).reshape(2, 16, 5)
    f = finalize(full)
    check("換和弦旗標只在第 0、8 格", np.flatnonzero(f[:, ONSET]).tolist() == [0, 8])
    check("只有第一小節是多和弦小節", multi_chord_bars(f).tolist() == [True] * 16 + [False] * 16)
    t = transpose_chord(full, 3)
    check("移調 +3 再 −3 還原；低音跟著移；N 不動", np.array_equal(transpose_chord(t, -3), full) and t[0, 8, BASS_] == 2
          and (transpose_chord(repeat_bars(np.array([[NO_ROOT, 0, 0, 0]])), 5)[..., [ROOT_, BASS_]] == NO_ROOT).all())
    print("全部通過" if ok else "有項目沒通過")
    return ok


if __name__ == "__main__":
    sys.exit(0 if _selftest() else 1)
