"""【V5A3】自由速度變形與頭尾對齊（文件 10.4、10.5；圖式 22、23）。

所有哼唱（偽哼唱、HumTrans 真人、使用者錄音）最後都變成同一種格式：
    B 段（16m 格）切成 J = 16·m·K 小段，每段 (音高, 起音)，無聲為 nan；第 j 段（0 起算）的位置 u_j = (j + 0.5) / K 格

自由速度變形：第 i 顆音 ℓ'_i = ℓ_i · exp(η (r_i + ε_i))，r_i = ρ r_{i−1} + ξ_i；音前以機率 η·p_pause 插入停頓
頭尾對齊：剪掉頭尾無聲，剩下的拉到 16m 格。訓練與推論走同一套。

Condition 決定「哼唱和 B 怎麼對」（訓練用 free，其餘是 F1 診斷）：
    aligned      不變形、不剪：V5A1 的逐格對齊（理想上限）
    shift:k      整段晚 k 格（k 可為負）
    speed:f      用 f 倍速度哼，起點對、長度不對
    free:η       變形強度 η ＋ 頭尾對齊（V5A3 的設定；free:0 = 只有頭尾對齊）
    raw:η        變形強度 η，但不做頭尾對齊（看頭尾對齊本身有沒有用）

⚠ WarpParams 的預設值是「掃描用的暫定值」，不是從真人量到的；F5 錄音完成後用 --warp-fit 的 JSON 取代。

    python dataloader/hum_warp_v5a3.py       # 自我檢查
"""
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataloader.hum_degrade_v5a3 import token_notes  # noqa: E402

N_SUB = 5           # 每小段取幾個取樣點（中位數、過半有聲才算有聲）


@dataclass
class WarpParams:
    """暫定值（待 F5 真人錄音校正）。標準差是 log 長度的標準差：0.2 ≈ ±22%。"""
    rho: float = 0.8            # 速度變化的延續性
    sd_tempo: float = 0.2       # r_i 的標準差（穩態）
    sd_note: float = 0.2        # ε_i 的標準差
    p_pause: float = 0.1        # 每顆音前插入停頓的機率（再乘 η）
    pause_lo: float = 1.0       # 停頓長度（16 分格）
    pause_hi: float = 4.0

    @classmethod
    def load(cls, path=None):
        return cls(**json.loads(Path(path).read_text(encoding="utf-8"))) if path else cls()

    def dict(self):
        return asdict(self)


def parse_cond(text):
    """"free:0.5" -> ("free", 0.5)"""
    kind, _, val = str(text).partition(":")
    if kind not in ("aligned", "shift", "speed", "free", "raw") or (kind != "aligned" and not val):
        raise ValueError(f"不認得的哼唱條件：{text}")
    val = float(val) if val else 0.0
    if kind == "speed" and val <= 0:
        raise ValueError("speed 必須大於 0")
    return kind, val


class TimeMap:
    """分段線性的時間對應：原始時間（格）<-> 變形後時間（格）。停頓是沒有原始時間的片段。"""

    def __init__(self, pieces):
        """pieces：[(a, b, 變形後長度)]，依序蓋滿原始時間；a == b 表示停頓。"""
        self.a, self.b, self.d = (np.array(v, float) for v in zip(*pieces))
        self.end = np.cumsum(self.d)
        self.start = self.end - self.d
        self.real = np.flatnonzero(self.b > self.a)

    def forward(self, s, right=False):
        """原始時間 s 變形後在哪裡。s 剛好在交界時：right=False 算後一段的開頭，True 算前一段的結尾。"""
        r, s = self.real, np.asarray(s, float)
        if right:
            k = np.searchsorted(self.b[r], s, side="left")
        else:
            k = np.searchsorted(self.a[r], s, side="right") - 1
        k = r[np.clip(k, 0, len(r) - 1)]
        return self.start[k] + (s - self.a[k]) / (self.b[k] - self.a[k]) * self.d[k]

    def inverse(self, x):
        """變形後時間 x 對應的原始時間；停頓或超出範圍為 nan。"""
        x = np.asarray(x, float)
        k = np.clip(np.searchsorted(self.end, x, side="right"), 0, len(self.a) - 1)
        out = self.a[k] + (x - self.start[k]) / np.maximum(self.d[k], 1e-12) * (self.b[k] - self.a[k])
        return np.where((x < 0) | (x >= self.end[-1]) | (self.b[k] <= self.a[k]), np.nan, out)


def free_map(notes, L, eta, params, rng):
    """式 (23)。notes：token_notes() 的 [[起, 訖, 音高, 有起音]]，L 格。亂數用量和 η 無關，不同 η 可成對比較。"""
    segs, t = [], 0
    for a, b, _, has in notes:
        if a > t:
            segs.append((t, a, False))
        segs.append((a, b, has))
        t = b
    if t < L:
        segs.append((t, L, False))
    r = params.sd_tempo * rng.standard_normal()
    keep = np.sqrt(max(0.0, 1 - params.rho ** 2))
    pieces = []
    for i, (a, b, is_note) in enumerate(segs):
        xi, eps, u = rng.standard_normal(), rng.standard_normal(), rng.random()
        pause = rng.uniform(params.pause_lo, params.pause_hi)
        if i:
            r = params.rho * r + params.sd_tempo * keep * xi
        if is_note and i and u < eta * params.p_pause:
            pieces.append((a, a, pause))
        pieces.append((a, b, (b - a) * float(np.exp(eta * (r + params.sd_note * eps)))))
    return TimeMap(pieces)


def resample(pitch, onset, R, tmap, s0, s1, J):
    """來源（每格 R 個值）經 tmap 變形後，取 [s0, s1) 切成 J 小段 -> (pitch (J,), onset (J,))。"""
    n = len(pitch)
    width = (s1 - s0) / J
    x = s0 + (np.arange(J)[:, None] + (np.arange(N_SUB) + 0.5) / N_SUB) * width
    src = tmap.inverse(x)
    ok = np.isfinite(src)
    idx = np.clip(np.floor(np.where(ok, src, 0) * R + 1e-9).astype(int), 0, n - 1)
    val = np.where(ok, pitch[idx], np.nan)
    voiced = np.isfinite(val).sum(1) * 2 > N_SUB
    out = np.full(J, np.nan)
    if voiced.any():
        # 取「排在中間的值」而不是平均，橫跨兩顆音時才不會出現不存在的音高
        v = np.sort(val[voiced], axis=1)                        # nan 排在最後
        out[voiced] = v[np.arange(len(v)), (np.isfinite(v).sum(1) - 1) // 2]
    on = np.zeros(J, bool)
    cells = np.flatnonzero(onset)
    if len(cells):
        j = np.floor((tmap.forward(cells / R) - s0) / width + 0.5).astype(int)
        j = j[(j >= 0) & (j < J)]
        on[j] = True
    return out, on & voiced


def voiced_span(pitch, R, tmap):
    """變形後第一個與最後一個有聲位置（格）；全無聲回傳 None。"""
    v = np.flatnonzero(np.isfinite(pitch))
    if not len(v):
        return None
    return float(tmap.forward(v[0] / R)), float(tmap.forward((v[-1] + 1) / R, right=True))


def make_hum(pitch, onset, notes, n_steps, K=1, R=1, cond="aligned", params=None, rng=None):
    """哼唱來源 (n_steps·R,) -> B 段的 J = n_steps·K 小段 (pitch, onset)。cond 見檔頭說明。"""
    kind, val = cond if isinstance(cond, tuple) else parse_cond(cond)
    pitch, onset = np.asarray(pitch, float), np.asarray(onset, bool)
    params = params or WarpParams()
    J = n_steps * K
    if kind in ("free", "raw"):
        tmap = free_map(notes, n_steps, val, params, rng if rng is not None else np.random.default_rng())
    else:
        tmap = TimeMap([(0, n_steps, n_steps)])
    s0, s1 = 0.0, float(n_steps)
    if kind == "free":
        span = voiced_span(pitch, R, tmap)
        if span is None or span[1] - span[0] < 1e-6:
            return np.full(J, np.nan), np.zeros(J, bool)
        s0, s1 = span
    elif kind == "shift":
        s0, s1 = -val, n_steps - val
    elif kind == "speed":
        s1 = n_steps * val
    return resample(pitch, onset, R, tmap, s0, s1, J)


# ---------------------------------------------------------------- 錄音（逐 frame）→ 小段

def drop_blips(voiced, hop, min_sec=0.08):
    """去掉太短的有聲片段（呼吸聲、碰撞聲），否則頭尾對齊會抓錯位置。"""
    out = np.asarray(voiced, bool).copy()
    edge = np.flatnonzero(np.diff(np.concatenate([[0], out.astype(int), [0]])))
    for a, b in zip(edge[::2], edge[1::2]):
        if (b - a) * hop < min_sec:
            out[a:b] = False
    return out


def frames_to_bins(f0m, voiced, times, edges, onset_times=(), K=1, jump=0.75):
    """逐 frame 音高 -> 小段 (pitch, onset)。edges (J+1,) 秒；K 只用來決定看多長的歷史。

    起音：無聲變有聲；或和「目前這顆音」差 jump 半音以上且連續兩段都這樣（K > 1 時，避免滑音被切碎）；
    或能量起音。和上一個起音至少要隔 K/2 段。
    """
    J = len(edges) - 1
    f0m, voiced = np.asarray(f0m, float), np.asarray(voiced, bool)
    pitch = np.full(J, np.nan)
    lo, hi = np.searchsorted(times, edges[:-1]), np.searchsorted(times, edges[1:])
    for j in range(J):
        a, b = lo[j], hi[j]
        if b <= a:                                  # 小段比 frame 還短：取最近的 frame
            a = int(np.clip(np.searchsorted(times, (edges[j] + edges[j + 1]) / 2), 0, len(times) - 1))
            b = a + 1
        v = voiced[a:b]
        if v.mean() >= 0.5:
            w = np.sort(f0m[a:b][v])                # 取中間的值、不平均：橫跨兩顆音時不會出現不存在的音高
            pitch[j] = w[(len(w) - 1) // 2]
    energy = np.zeros(J, bool)
    k = np.searchsorted(edges, np.asarray(onset_times, float), side="right") - 1
    energy[k[(k >= 0) & (k < J)]] = True
    onset, last = np.zeros(J, bool), -10 ** 6
    for j in range(J):
        if not np.isfinite(pitch[j]):
            continue
        if j == 0 or not np.isfinite(pitch[j - 1]):
            new = True
        else:
            ref = np.median(pitch[max(last, j - max(K, 1)):j])
            new = abs(pitch[j] - ref) >= jump
            if new and K > 1 and j + 1 < J and np.isfinite(pitch[j + 1]):
                new = abs(pitch[j + 1] - ref) >= jump
            new = (new or energy[j]) and j - last >= max(1, K // 2)     # 太近的算同一顆音（滑音）
        if new:
            onset[j], last = True, j
    return pitch, onset


def recording_to_bins(f0m, voiced, times, hop, n_steps, K=1, onset_times=(), start=None, end=None):
    """使用者錄音 -> 頭尾對齊後的 (pitch, onset, (s, e) 秒)。start / end 可先限定要用的錄音範圍。"""
    times = np.asarray(times, float)
    v = np.asarray(voiced, bool).copy()
    if start is not None:
        v &= times >= start
    if end is not None:
        v &= times < end
    v = drop_blips(v, hop)
    idx = np.flatnonzero(v)
    J = n_steps * K
    if not len(idx):
        return np.full(J, np.nan), np.zeros(J, bool), None
    s, e = float(times[idx[0]]), float(times[idx[-1]] + hop)
    pitch, onset = frames_to_bins(f0m, v, times, np.linspace(s, e, J + 1), onset_times, K)
    return pitch, onset, (s, e)


# ---------------------------------------------------------------- 自我檢查

def _selftest():
    ok = True

    def check(name, cond):
        nonlocal ok
        ok &= bool(cond)
        print(f"  {'✓' if cond else '✗'} {name}")

    H, N = 128, 129
    tok = np.array([N, N, N, N, 60, H, H, H, 62, H, 64, H, H, H, N, N, 67, H, H, H, 65, H, 64, H, 62, H, H, H, N, N, N, N])
    notes, L = token_notes(tok), len(tok)
    pitch, onset = np.full(L, np.nan), np.zeros(L, bool)
    for a, b, p, _ in notes:
        pitch[a:b], onset[a] = p, True
    P = WarpParams()
    same = lambda x, y: np.array_equal(np.nan_to_num(x[0], nan=-1), np.nan_to_num(y[0], nan=-1)) and np.array_equal(x[1], y[1])

    check("aligned、K=1 和輸入完全相同", same(make_hum(pitch, onset, notes, L), (pitch, onset)))
    p4, o4 = make_hum(pitch, onset, notes, L, K=4)
    check("K=4 長度是 4 倍、起音數不變", len(p4) == 4 * L and o4.sum() == onset.sum())
    ps, os_ = make_hum(pitch, onset, notes, L, cond="shift:3")
    check("shift:3 整段晚 3 格", np.array_equal(np.nan_to_num(ps[3:], nan=-1), np.nan_to_num(pitch[:-3], nan=-1))
          and np.array_equal(os_[3:], onset[:-3]))
    raw0 = make_hum(pitch, onset, notes, L, cond="raw:0", rng=np.random.default_rng(0))
    check("η = 0 不變形", same(raw0, (pitch, onset)))
    pf, _ = make_hum(pitch, onset, notes, L, K=4, cond="free:0", rng=np.random.default_rng(0))
    check("頭尾對齊後，第一段與最後一段都有聲", np.isfinite(pf[0]) and np.isfinite(pf[-1]))

    seqs = []
    for s in range(200):
        p, o = make_hum(pitch, onset, notes, L, K=4, cond="free:1", rng=np.random.default_rng(s))
        seqs.append([int(v) for v in p[o]])
    good = np.mean([q == [n[2] for n in notes] for q in seqs])
    check(f"η = 1、K=4 仍保留完整的音高順序（{good:.0%}）", good > 0.9)
    lost = [np.mean([make_hum(pitch, onset, notes, L, K=k, cond="free:1", rng=np.random.default_rng(s))[1].sum()
                     for s in range(200)]) for k in (1, 4)]
    check(f"K=4 保留的音不少於 K=1（平均 {lost[1]:.2f} 對 {lost[0]:.2f}，原本 {len(notes)}）", lost[1] >= lost[0])
    m = free_map(notes, L, 1.0, P, np.random.default_rng(1))
    s = np.linspace(0.1, L - 0.1, 50)
    check("時間對應可逆", np.allclose(m.inverse(m.forward(s)), s, atol=1e-6))

    # 錄音：以不同速度唱同一段，頭尾對齊後應相同
    outs = []
    for sec in (0.1, 0.17):
        t = np.arange(0, L * sec + 1.0, 0.01)
        cell = np.floor((t - 0.5) / sec + 1e-9).astype(int)
        inside = (cell >= 0) & (cell < L)
        f = np.where(inside, pitch[np.clip(cell, 0, L - 1)], np.nan)
        p, o, _ = recording_to_bins(np.nan_to_num(f), np.isfinite(f), t, 0.01, L, K=4)
        outs.append([int(round(v)) for v in p[o]])
    check("錄音快慢不同，得到的音符序列相同", outs[0] == outs[1] == [n[2] for n in notes])
    blip = np.zeros(100, bool)
    blip[3:6], blip[40:80] = True, True
    check("太短的雜音會被去掉", np.flatnonzero(drop_blips(blip, 0.01))[0] == 40)
    print("全部通過" if ok else "有項目沒通過")
    return ok


if __name__ == "__main__":
    sys.exit(0 if _selftest() else 1)
