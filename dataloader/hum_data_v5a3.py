"""【V5A3】HumTrans：真人誤差庫（訓練用）與真人哼唱評估集（只評估，不回傳梯度）。

誤差庫 ErrorBank 複製自 hum_data_v5a1.py，內容相同，讀 V5A1 已建好的 16 分格快取（~/.cache/humtrans_v35）。
評估集 HumTransFree 是新的：每格存 R = 4 小段，才能做頭尾對齊與細解析度；快取在 ~/.cache/humtrans_v5a2（和 V5A2 共用）。

評估時的兩種對齊
    aligned  用標註找位移（best_lag）後逐格對齊：理想上限
    free:0   從錄音剪出 B 段 → 剪頭尾無聲 → 拉到 B 的長度：只用到「這段錄音唱的是 B」這個資訊
    free:η   在真人哼唱上再加模擬的速度變形
限制：HumTrans 是照指定旋律、照速度哼的，不是自由哼唱；真正的測試仍需要 F5 錄音。

    python dataloader/hum_data_v5a3.py --build --splits VALID --jobs 8     # 建評估快取（pYIN 已快取時約一分鐘）
    python dataloader/hum_data_v5a3.py                                     # 檢查
"""
import argparse
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataloader.chord_timeline_v5a3 import N_CHORD  # noqa: E402
from dataloader.hum_degrade_v5a3 import token_notes  # noqa: E402
from dataloader.hum_draft_v5a3 import W_ALIGNED  # noqa: E402
from dataloader.hum_warp_v5a3 import WarpParams, frames_to_bins, make_hum, parse_cond  # noqa: E402
from dataloader.humtrans_audio_v5a3 import hum_grid, list_pairs  # noqa: E402
from dataloader.POPloader_v5a3 import HOLD, MASK_ID, MEL, STEPS_PER_BAR, pack_hum  # noqa: E402

CACHE = Path(os.environ.get("HUMTRANS_V5A1_CACHE", Path.home() / ".cache" / "humtrans_v35"))
FINE_CACHE = Path(os.environ.get("HUMTRANS_V5A2_CACHE", Path.home() / ".cache" / "humtrans_v5a2"))
R_FINE = 4


def load_records(split):
    """V5A1 的 16 分格快取（誤差庫用）；有多個時取最大的。"""
    cands = sorted((c for c in CACHE.glob(f"{split}_pyin*.pkl") if "_dh" not in c.name), key=lambda p: p.stat().st_size)
    if not cands:
        sys.exit(f"找不到 {CACHE}/{split}_pyin*.pkl：先跑 python dataloader/hum_data_v5a1.py --build --splits {split}")
    return pickle.loads(cands[-1].read_bytes())


def music_id(name):
    """HumTrans 命名 personID_musicID_segmentID_repetitionID[_U/D…] -> musicID"""
    return name.split("_")[1]


def exclude_songs(records, bank_records):
    """v5A1：評估用錄音排除和誤差庫同曲（musicID 相同）者；回傳 (保留, 排除段數)。"""
    banned = {music_id(r["name"]) for r in bank_records}
    keep = [r for r in records if music_id(r["name"]) not in banned]
    return keep, len(records) - len(keep)


# ---------------------------------------------------------------- (A) 真實誤差移植

def _units(rec, min_voiced=0.3):
    """一段錄音 -> [(note_len, dev, on, gap_dev, gap_on)]；有聲比例太低或對不上時回傳 []。"""
    tokens, pitch, onset = rec["tokens"], rec["pitch"], rec["onset"]
    notes = token_notes(tokens)
    if len(notes) < 2:
        return []
    ref = np.full(len(tokens), np.nan)
    for a, b, p, _ in notes:
        ref[a:b] = p
    both = np.isfinite(ref) & np.isfinite(pitch)
    if both.sum() < 4 or both.sum() < min_voiced * np.isfinite(ref).sum():
        return []
    off = np.median(pitch[both] - ref[both])          # 整段移調＋微調；模型只看中位數相減後的走向，所以先去掉
    units = []
    for i, (a, b, p, _) in enumerate(notes):
        nxt = notes[i + 1][0] if i + 1 < len(notes) else min(len(tokens), b + STEPS_PER_BAR)
        units.append((b - a, (pitch[a:b] - p - off).astype(np.float32), onset[a:b].copy(),
                      (pitch[b:nxt] - p - off).astype(np.float32), onset[b:nxt].copy()))
    return units


class ErrorBank:
    """HumTrans TRAIN 的逐音誤差庫；transplant() 的輸出格式和 simulate_hum 相同 (pitch, onset)。"""

    def __init__(self, records, lookahead=4, min_voiced=0.3):
        self.recs = [u for r in records if (u := _units(r, min_voiced))]
        self.lookahead = lookahead
        if not self.recs:
            raise ValueError("誤差庫是空的")

    def __len__(self):
        return len(self.recs)

    def stats(self):
        dev = np.concatenate([u[1] for r in self.recs for u in r])
        ok = np.isfinite(dev)
        return {"recordings": len(self.recs), "notes": sum(map(len, self.recs)),
                "voiced": float(ok.mean()), "dev_abs_median": float(np.median(np.abs(dev[ok]))),
                "octave_err": float(np.mean(np.abs(dev[ok]) > 6))}

    def transplant(self, tokens, rng, lead_pitch=None):
        L = len(tokens)
        pitch = np.full(L, np.nan)
        onset = np.zeros(L, bool)
        notes = token_notes(tokens, lead_pitch)
        rec, ptr = self.recs[int(rng.integers(len(self.recs)))], 0
        ptr = int(rng.integers(len(rec)))
        for i, (a, b, p, has) in enumerate(notes):
            if ptr >= len(rec):                       # 這段錄音用完：換一段
                rec, ptr = self.recs[int(rng.integers(len(self.recs)))], 0
            cand = rec[ptr:ptr + self.lookahead]
            j = int(np.argmin([abs(np.log(u[0] / (b - a))) for u in cand]))
            n_len, dev, on, gdev, gon = cand[j]
            ptr += j + 1
            n = b - a
            idx = np.minimum((np.arange(n) * n_len) // n, n_len - 1)      # 音符部分依長度伸縮
            pitch[a:b] = p + dev[idx]
            for k in np.flatnonzero(on):
                onset[a + min(n - 1, (k * n) // n_len)] = True
            if not has:                               # 遮罩開頭延續進來的音：沒有起音
                onset[a] = False
            end = notes[i + 1][0] if i + 1 < len(notes) else L
            g = min(end - b, len(gdev))               # 音符之後到下一個音之前：不伸縮，只截斷
            if g > 0:
                pitch[b:b + g] = p + gdev[:g]
                onset[b:b + g] |= gon[:g]
        onset &= np.isfinite(pitch)
        return pitch, onset


# ---------------------------------------------------------------- 真人評估集

def _fine_one(args):
    name, wav, mid = args
    try:
        g = hum_grid(wav, mid)
        L = len(g["tokens"])
        if not L:
            return None
        edges = np.interp(np.arange(L * R_FINE + 1) / R_FINE, np.arange(L + 1), g["edges"]) + g["lag"]
        from dataloader.humtrans_audio_v5a3 import extract_f0
        pitch, onset = frames_to_bins(g["f0m"], g["voiced"], g["times"], edges, extract_f0(wav)["onsets"], R_FINE)
        return {"name": name, "tokens": g["tokens"].astype(np.int16), "pitch": pitch.astype(np.float32), "onset": onset}
    except Exception as e:              # 少數壞檔：略過並計數
        return f"{name}: {e!r}"


def build_fine(split, jobs=8):
    with ProcessPoolExecutor(jobs) as ex:
        res = list(ex.map(_fine_one, list_pairs(split=split), chunksize=4))
    recs = sorted((r for r in res if isinstance(r, dict)), key=lambda r: r["name"])
    bad = [r for r in res if isinstance(r, str)]
    path = FINE_CACHE / f"{split}_pyin_r{R_FINE}.pkl"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(recs))
    tmp.replace(path)
    print(f"{split}: {len(recs)} 段寫入 {path}（失敗 {len(bad)} 段）", *bad[:3], sep="\n  ")


def load_fine(split):
    path = FINE_CACHE / f"{split}_pyin_r{R_FINE}.pkl"
    if not path.exists():
        sys.exit(f"找不到 {path}：先跑 python dataloader/hum_data_v5a3.py --build --splits {split}")
    return pickle.loads(path.read_bytes())


class HumTransFree(Dataset):
    """HumTrans 真人哼唱 → 遮罩旋律。前後文只有旋律，伴奏全是 MASK；沒有和弦（評估時 chord_on 要關）。"""

    def __init__(self, records, n_bars=8, mask_bars=(2, 4), seed=0, K=1, cond="free:0", warp=None,
                 weights=W_ALIGNED, min_voiced=0.5, limit=None):
        self.records, self.n_bars, self.seed, self.K = records, n_bars, seed, K
        self.T, self.cond = n_bars * STEPS_PER_BAR, parse_cond(cond)
        self.warp, self.weights = warp or WarpParams(), tuple(weights)
        self.items = []
        for r, rec in enumerate(records):
            full = len(rec["tokens"]) // STEPS_PER_BAR
            for bs in range(0, max(1, full - n_bars + 1), max(1, n_bars // 2)):
                avail, spans = min(n_bars, full - bs), []
                for m in mask_bars:
                    for a in range(0, avail - m + 1 if avail > m else 0):
                        t0, t1 = (bs + a) * STEPS_PER_BAR, (bs + a + m) * STEPS_PER_BAR
                        if ((rec["tokens"][t0:t1] < HOLD).any()
                                and np.isfinite(rec["pitch"][t0 * R_FINE:t1 * R_FINE]).mean() >= min_voiced):
                            spans.append((a, m))
                if spans:
                    self.items.append((r, bs, spans[np.random.default_rng((seed, r, bs)).integers(len(spans))]))
        if limit and limit < len(self.items):
            pick = np.sort(np.random.default_rng(seed).choice(len(self.items), limit, replace=False))
            self.items = [self.items[i] for i in pick]

    def __len__(self):
        return len(self.items)

    def songs_of(self):
        return [music_id(self.records[r]["name"]) for r, _, _ in self.items]

    def __getitem__(self, i):
        r, bs, (a, m) = self.items[i]
        rec, off = self.records[r], bs * STEPS_PER_BAR
        tok = rec["tokens"][off:off + self.T].astype(np.int64)
        lo, hi = a * STEPS_PER_BAR, (a + m) * STEPS_PER_BAR
        target = np.tile(np.array(MASK_ID, np.int64), (self.T, 1))
        target[:len(tok), MEL] = tok
        mask = np.zeros(self.T, bool)
        mask[lo:hi] = True
        x = target.copy()
        x[mask] = MASK_ID
        sl = slice((off + lo) * R_FINE, (off + hi) * R_FINE)
        pitch, onset = make_hum(rec["pitch"][sl], rec["onset"][sl], token_notes(tok[lo:hi]), hi - lo, self.K, R_FINE,
                                self.cond, self.warp, np.random.default_rng((self.seed, r, bs, 4)))
        chord = np.zeros((self.T, N_CHORD), np.int64)
        hum, draft, k = pack_hum(pitch, onset, self.T, self.K, x[:, MEL], lo, hi, chord, self.weights)
        return {"x": torch.from_numpy(x), "target": torch.from_numpy(target), "mask": torch.from_numpy(mask),
                "chord": torch.from_numpy(chord), "chord_ref": torch.from_numpy(chord), "hum": torch.from_numpy(hum), "draft": torch.from_numpy(draft),
                "k": torch.tensor(k)}


def make_humtrans_loader(records, batch_size=64, num_workers=2, **kw):
    return DataLoader(HumTransFree(records, **kw), batch_size, num_workers=num_workers)


def _selftest(split="VALID"):
    bank = ErrorBank(load_records("TRAIN"))
    print("誤差庫:", {k: round(v, 3) if isinstance(v, float) else v for k, v in bank.stats().items()})
    recs = load_fine(split)
    from dataloader.hum_draft_v5a3 import sounding
    for cond in ("aligned", "free:0", "free:1"):
        for K in (1, 4):
            ds = HumTransFree(recs, K=K, cond=cond, limit=300)
            hit = n = 0
            for i in range(len(ds)):
                s = ds[i]
                mk = s["mask"].numpy()
                ref = np.repeat(sounding(s["target"][:, MEL].numpy())[mk], K)
                d = s["draft"][:len(ref)].numpy()
                both = (ref >= 0) & (d >= 0)
                hit, n = hit + (ref[both] == d[both]).sum(), n + both.sum()
            print(f"  {split} {cond:8s} K={K}：{len(ds)} 視窗，自動對調後同格音高吻合率 {hit / n:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--splits", nargs="+", choices=["VALID", "TEST"], default=["VALID"])
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    if a.build:
        for s in a.splits:
            build_fine(s, a.jobs)
    else:
        _selftest()
