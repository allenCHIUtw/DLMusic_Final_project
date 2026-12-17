"""評估共用指標與以歌曲為單位的 Bootstrap 信賴區間工具（自原版 validate 抽出）。

僅包含純 NumPy 計算與音樂和弦音表，不依賴任何 v1/v2 模型類別。
"""
import numpy as np

from dataloader.pop_common import HOLD

# 每種和弦品質對應的組成音半音音程（相對於根音 0）
CHORD_TONES = {
    "maj": (0, 4, 7), "min": (0, 3, 7), "dim": (0, 3, 6), "aug": (0, 4, 8),
    "sus2": (0, 2, 7), "sus4": (0, 5, 7), "7": (0, 4, 7, 10), "maj7": (0, 4, 7, 11),
    "min7": (0, 3, 7, 10), "sus4(b7)": (0, 5, 7, 10), "maj6": (0, 4, 7, 9),
    "min6": (0, 3, 7, 9), "hdim7": (0, 3, 6, 10), "dim7": (0, 3, 6, 9),
    "minmaj7": (0, 3, 7, 11),
}


def seam_jumps(seq, mask):
    """計算遮罩區左右兩側接縫處最近起音的音程跳進總和（半音）與有效接縫數。"""
    onset = seq < HOLD
    inside = np.flatnonzero(onset & mask)
    start, end = np.flatnonzero(mask)[[0, -1]]
    before, after = np.flatnonzero(onset[:start]), np.flatnonzero(onset[end + 1:]) + end + 1
    pairs = []
    if len(inside):
        if len(before):
            pairs.append((before[-1], inside[0]))
        if len(after):
            pairs.append((inside[-1], after[0]))
    return sum(abs(int(seq[i]) - int(seq[j])) for i, j in pairs), len(pairs)


def mean(row):
    """由 `(N, 2)` 的 (分子, 分母) 陣列計算加權平均。"""
    num, den = row.sum(0)
    return float(num / den) if den else float("nan")


def per_song(row, songs, ids):
    """將視窗層級的 `(N, 2)` 統計加總成 `(len(ids), 2)` 歌曲層級統計。"""
    out, index = np.zeros((len(ids), 2)), {s: i for i, s in enumerate(ids)}
    np.add.at(out, [index[s] for s in songs], row)
    return out


def diff_ci(a, songs_a, b, songs_b, extra=None, n_boot=2000):
    """計算 `mean(a) - mean(b)` 的點估計與以歌曲為單位重抽的 95% bootstrap 信賴區間。

    若提供 `extra=(a2, b2)`，則計算差異中的差異 `(mean(a)-mean(b)) - (mean(a2)-mean(b2))`
    （例如 H2 的交互作用檢定）。
    """
    ids = sorted(set(songs_a) | set(songs_b))
    terms = [(1, per_song(a, songs_a, ids)), (-1, per_song(b, songs_b, ids))]
    if extra:
        terms += [(-1, per_song(extra[0], songs_a, ids)), (1, per_song(extra[1], songs_b, ids))]
    draws = np.random.default_rng(0).integers(len(ids), size=(n_boot, len(ids)))

    def stat(pick):
        total = 0.0
        for sign, v in terms:
            s = v[pick].sum(-2)
            total = total + sign * s[..., 0] / s[..., 1]
        return total

    with np.errstate(invalid="ignore", divide="ignore"):
        lo, hi = np.nanpercentile(stat(draws), [2.5, 97.5])
        return {"diff": float(stat(np.arange(len(ids)))), "ci95": [float(lo), float(hi)]}
