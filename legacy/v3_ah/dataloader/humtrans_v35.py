"""v3.5：讓真人哼唱（HumTrans TRAIN）真正進入訓練。

v3 的問題：訓練時的哼唱 100% 是 g(POP909 旋律; θ_g, σ)，HumTrans 只被壓縮成 14 個數字 θ_g，
模型從沒看過真人哼唱。v3.5 用兩種方式把真人哼唱放進訓練（模型架構完全不變，可直接和 v3 比）：

(A) 真實誤差移植 ErrorBank
    在 HumTrans TRAIN 上，把真人哼唱（pYIN → 16 分格）和它的 MIDI 標註逐音對齊，存下每個音的
        dev  音符格內的音高偏差（真人 − MIDI − 整段中位偏移），無聲為 nan
        on   音符格內偵測到的起音位置
        gap  音符之後到下一個音之前（MIDI 休止）的真人音高與起音：拖長、提早進、換氣
    訓練 POP909 時，以機率 --bank-p 用移植取代 g：從一段錄音的連續音符依序取（保留漂移等跨音符相關），
    每個目標音在接下來 K 個記錄裡挑長度最接近的一個，音符部分依長度伸縮，gap 部分不伸縮只截斷。
    → 雜訊的分布直接來自真人，不再依賴 g 的參數化假設。

(C) 真人哼唱樣本 HumTransInfilling
    HumTrans 的（真人哼唱, MIDI 旋律）本身就是配對。取 8 小節視窗，遮住 2 或 4 小節旋律，
    前後文只有旋律（MIDI 標註），伴奏三個 stream 全部是 MASK（未知），和弦關掉，哼唱 = 真人哼唱。
    只算旋律 stream 的 CE。視窗超出錄音的部分四個 stream 都是 MASK，不進 loss。
    → 哼唱編碼器與 cross-attention 直接從真人哼唱學。

切分：HumTrans 官方切分以旋律為單位（TRAIN 450／VALID 25／TEST 25 首，彼此沒有重疊）。
誤差庫與 (C) 只用 TRAIN；VALID 用來監看；TEST 只留給 src/real_hum_v3.py。

限制（與 v3 相同，報告要寫）：16 分格點取自 HumTrans MIDI 的 tempo，並用標註微調整體時間位移（best_lag），
也就是時間對齊用了標註；真實使用時沒有這個資訊。

    python dataloader/humtrans_v35.py --build --jobs 16            # 抽 TRAIN、VALID 的 pYIN 並格點化（約 50 分鐘）
    python dataloader/humtrans_v35.py --build --limit 200 --jobs 8  # 先小量試跑
    python dataloader/humtrans_v35.py                                # 自我檢查與統計
"""
import argparse
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataloader.hum_degrade_v3 import N_HUM_FEAT, hum_features, token_notes  # noqa: E402
from dataloader.humtrans_v3 import HUMTRANS_ROOT, hum_grid, list_pairs  # noqa: E402
from dataloader.POPloader_v3 import (HOLD, MASK_ID, MEL, STEPS_PER_BAR, POP909HumInfilling,  # noqa: E402
                                     _sounding)

CACHE = Path(os.environ.get("HUMTRANS_V35_CACHE", Path.home() / ".cache" / "humtrans_v35"))


# ---------------------------------------------------------------- 前處理快取

def _grid_one(args):
    name, wav, mid, f0 = args
    try:
        g = hum_grid(wav, mid, f0)
    except Exception as e:      # 少數壞檔：略過，最後統計
        return name, None, repr(e)
    if len(g["tokens"]) == 0:
        return name, None, "empty midi"
    return name, {"name": name, "tokens": g["tokens"].astype(np.int16), "pitch": g["pitch"].astype(np.float32),
                  "onset": g["onset"].astype(bool)}, None


def build_cache(split, f0="pyin", jobs=16, limit=None, root=HUMTRANS_ROOT):
    pairs = list_pairs(root, split, limit)
    out, errors = [], []
    with ProcessPoolExecutor(jobs) as ex:
        futs = [ex.submit(_grid_one, (n, w, m, f0)) for n, w, m in pairs]
        for i, fu in enumerate(as_completed(futs), 1):
            name, rec, err = fu.result()
            (out.append(rec) if rec else errors.append((name, err)))
            if i % 500 == 0 or i == len(futs):
                print(f"  {split}: {i}/{len(futs)}", flush=True)
    out.sort(key=lambda r: r["name"])
    path = CACHE / f"{split}_{f0}{'' if limit is None else f'_n{limit}'}.pkl"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(out))
    tmp.replace(path)
    print(f"{split}: {len(out)} 段寫入 {path}（失敗 {len(errors)} 段）")
    return path


def load_records(split, f0="pyin", path=None):
    """讀 build_cache 的輸出；同一 split 有多個快取時取段數最多的那個。"""
    if path is None:
        cands = sorted(CACHE.glob(f"{split}_{f0}*.pkl"), key=lambda p: p.stat().st_size)
        if not cands:
            sys.exit(f"找不到 {CACHE}/{split}_{f0}*.pkl：先跑 python dataloader/humtrans_v35.py --build")
        path = cands[-1]
    return pickle.loads(Path(path).read_bytes())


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
    off = np.median(pitch[both] - ref[both])          # 式 (8) δ_r：整段中位偏移；模型只看去中位數後的走向，所以先扣除
    units = []
    for i, (a, b, p, _) in enumerate(notes):
        nxt = notes[i + 1][0] if i + 1 < len(notes) else min(len(tokens), b + STEPS_PER_BAR)
        # 式 (8)：u_j = (音符長度, 音符內偏差 e_j, 起音遮罩, 音尾 gap 偏差 e_j^gap, gap 起音遮罩)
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
        """(A) 誤差移植（對應圖二 式 (9)）：從誤差庫隨機取一段錄音並依序挑選最接近音長的誤差片段貼到目標旋律。

        Args:
            tokens: `(L,)` 遮罩區目標旋律 16 分格 token。
            rng: NumPy 亂數生成器。
            lead_pitch: 遮罩前最後一個仍在響的旋律音高（若遮罩開頭為 HOLD 時使用）。

        Returns:
            `(pitch, onset)`，格式與 `simulate_hum` 完全相同：
            - `pitch`: `(L,)` float，MIDI 音高（無聲為 NaN）
            - `onset`: `(L,)` bool，起音位置
        """
        L = len(tokens)
        pitch = np.full(L, np.nan)
        onset = np.zeros(L, bool)
        notes = token_notes(tokens, lead_pitch)
        rec, ptr = self.recs[int(rng.integers(len(self.recs)))], 0
        ptr = int(rng.integers(len(rec)))
        for i, (a, b, p, has) in enumerate(notes):
            if ptr >= len(rec):                       # 這段錄音用完：換一段以保留新的連續漂移片段
                rec, ptr = self.recs[int(rng.integers(len(self.recs)))], 0
            cand = rec[ptr:ptr + self.lookahead]      # 在接下來 K (=4) 個音符記錄中候選
            # 式 (9)：挑 log(記錄音長 / 目標音長) 最接近的誤差記錄
            j = int(np.argmin([abs(np.log(u[0] / (b - a))) for u in cand]))
            n_len, dev, on, gdev, gon = cand[j]
            ptr += j + 1
            n = b - a
            idx = np.minimum((np.arange(n) * n_len) // n, n_len - 1)      # 音符主體依長度線性伸縮
            pitch[a:b] = p + dev[idx]
            for k in np.flatnonzero(on):
                onset[a + min(n - 1, (k * n) // n_len)] = True
            if not has:                               # 遮罩開頭延續進來的音：不應標記新起音
                onset[a] = False
            end = notes[i + 1][0] if i + 1 < len(notes) else L
            g = min(end - b, len(gdev))               # 音符之後到下一個音之間的休止 gap：不伸縮，直接截斷（保留拖長／換氣）
            if g > 0:
                pitch[b:b + g] = p + gdev[:g]
                onset[b:b + g] |= gon[:g]
        onset &= np.isfinite(pitch)
        return pitch, onset


class POP909HumInfillingV35(POP909HumInfilling):
    """POP909 視窗；哼唱以機率 bank_p 改用真實誤差移植，其餘沿用 v3 的 g(·; θ_g, σ)。

    aug：dataloader.augment_v35.MidiAugment，只在 split="train" 生效（v3_AH）；
    增強在模擬哼唱之前做，所以 g(·) 與誤差移植都作用在移調後的旋律上。
    """

    def __init__(self, *a, bank=None, bank_p=0.0, aug=None, **kw):
        super().__init__(*a, **kw)
        self.bank, self.bank_p = bank, bank_p
        self.aug = aug if (aug is not None and aug.active and self.train) else None
        self.seg_index = {id(seg): j for sid in self.song_ids for j, seg in enumerate(self.songs[sid])}
        self._last_aug = (0, 1.0)

    def _window(self, i):
        tokens, chord = super()._window(i)
        self._last_aug = (0, 1.0)
        if self.aug is None:
            return tokens, chord
        sid, seg, b, _ = self.items[i]
        rng = np.random.default_rng(int(torch.randint(2**31, ()).item()))
        tokens, chord, k, s = self.aug.apply(sid, self.seg_index[id(seg)], b, self.n_bars, chord, rng)
        self._last_aug = (k, s)
        return tokens, chord

    def __getitem__(self, i):
        """組裝訓練／驗證樣本（對應圖二 式 (6)）：依機率 `bank_p` 選擇使用真實誤差移植 (A) 或退化模擬器 g。"""
        item = super().__getitem__(i)
        item["aug_k"] = torch.tensor(self._last_aug[0])
        item["aug_s"] = torch.tensor(self._last_aug[1], dtype=torch.float32)
        if self.bank is None or self.bank_p <= 0:
            item["hum_src"] = torch.tensor(0)        # 0 代表哼唱來自模擬器 g
            return item
        sid, _, b, span = self.items[i]
        rng = (np.random.default_rng(int(torch.randint(2**31, ()).item())) if span is None
               else np.random.default_rng((self.seed, int(sid), b, 2)))
        if rng.random() >= self.bank_p:
            item["hum_src"] = torch.tensor(0)
            return item
        mask = item["mask"].numpy()
        mel = item["target"][:, MEL].numpy()
        lo = int(np.flatnonzero(mask)[0])
        # 式 (6)：以機率 p = bank_p 使用誤差移植 (A) 產生哼唱特徵
        pitch, onset = self.bank.transplant(mel[mask], rng, lead_pitch=_sounding(mel[:lo]))
        hum = np.zeros((len(mask), N_HUM_FEAT), np.float32)
        hum[mask] = hum_features(pitch, onset)
        item["hum"] = torch.from_numpy(hum)
        item["hum_src"] = torch.tensor(1)            # 1 代表哼唱來自 ErrorBank 真實誤差移植
        return item


def make_pop_loader(split, bank=None, bank_p=0.0, aug=None, batch_size=64, num_workers=4, **kw):
    ds = POP909HumInfillingV35(split, bank=bank, bank_p=bank_p, aug=aug, **kw)
    return DataLoader(ds, batch_size, shuffle=ds.train, drop_last=ds.train,
                      num_workers=num_workers, pin_memory=True, persistent_workers=num_workers > 0)


# ---------------------------------------------------------------- (C) 真人哼唱樣本

class HumTransInfilling(Dataset):
    """HumTrans 錄音 -> 遮罩旋律補全樣本；欄位與 POP909HumInfilling 相同（chord 全 0，訓練時 chord_on = False）。"""

    def __init__(self, records, n_bars=8, mask_bars=(2, 4), train=True, seed=0, min_voiced=0.5):
        self.records, self.n_bars, self.train, self.seed = records, n_bars, train, seed
        self.T = n_bars * STEPS_PER_BAR
        self.items = []         # (錄音 index, 起始小節, spans)
        for r, rec in enumerate(records):
            full = len(rec["tokens"]) // STEPS_PER_BAR
            for bs in range(0, max(1, full - n_bars + 1), max(1, n_bars // 2)):
                avail = min(n_bars, full - bs)
                tok = rec["tokens"][bs * STEPS_PER_BAR:(bs + avail) * STEPS_PER_BAR]
                pit = rec["pitch"][bs * STEPS_PER_BAR:(bs + avail) * STEPS_PER_BAR]
                spans = []
                for m in mask_bars:
                    for a in range(0, avail - m + 1):
                        if avail - m < 1:             # 至少留 1 小節旋律前後文，否則調性無從判斷
                            continue
                        sl = slice(a * STEPS_PER_BAR, (a + m) * STEPS_PER_BAR)
                        if (tok[sl] < HOLD).any() and np.isfinite(pit[sl]).mean() >= min_voiced:
                            spans.append((a, m))
                if spans:
                    self.items.append((r, bs, spans))
        if not train:           # 驗證：每個視窗固定一個遮罩
            self.items = [(r, bs, [s[np.random.default_rng((seed, r, bs)).integers(len(s))]])
                          for r, bs, s in self.items]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        r, bs, spans = self.items[i]
        rec = self.records[r]
        rng = np.random.default_rng(int(torch.randint(2**31, ()).item())) if self.train else None
        a, m = spans[int(rng.integers(len(spans)))] if self.train else spans[0]
        lo = bs * STEPS_PER_BAR
        tok = rec["tokens"][lo:lo + self.T].astype(np.int64)
        n = len(tok)
        mask = np.zeros(self.T, bool)
        mask[a * STEPS_PER_BAR:(a + m) * STEPS_PER_BAR] = True
        target = np.tile(np.array(MASK_ID, np.int64), (self.T, 1))
        target[:n, MEL] = tok
        x = target.copy()
        x[mask] = MASK_ID
        hum = np.zeros((self.T, N_HUM_FEAT), np.float32)
        sl = slice(lo + a * STEPS_PER_BAR, lo + (a + m) * STEPS_PER_BAR)
        hum[mask] = hum_features(rec["pitch"][sl], rec["onset"][sl])
        return {"x": torch.from_numpy(x), "target": torch.from_numpy(target), "mask": torch.from_numpy(mask),
                "chord": torch.zeros(self.n_bars, 4, dtype=torch.long), "hum": torch.from_numpy(hum)}


def make_humtrans_loader(records, train=True, batch_size=32, num_workers=2, **kw):
    ds = HumTransInfilling(records, train=train, **kw)
    return DataLoader(ds, batch_size, shuffle=train, drop_last=train, num_workers=num_workers,
                      pin_memory=True, persistent_workers=num_workers > 0)


# ---------------------------------------------------------------- 檢查

def _selftest(split="TRAIN"):
    from dataloader.hum_degrade_v3 import load_theta, simulate_hum
    recs = load_records(split)
    print(f"{split}: {len(recs)} 段錄音，中位長度 {np.median([len(r['tokens']) for r in recs]):.0f} 格")
    bank = ErrorBank(recs)
    print("誤差庫:", {k: round(v, 3) if isinstance(v, float) else v for k, v in bank.stats().items()})

    # 移植結果 vs g(θ_fit, σ*)：在 HumTrans 自己的旋律上比較逐格統計，真人一欄是目標
    fit = ROOT / "runs" / "hum_fit_v3" / "fit.json"
    theta = load_theta(fit if fit.exists() else None)
    rng = np.random.default_rng(0)
    rows = {"真人": [], "移植": [], "g(θ,σ*=1.15)": []}
    held = recs[::max(1, len(recs) // 200)][:200]
    for rec in held:
        tok = rec["tokens"]
        rows["真人"].append((rec["pitch"], rec["onset"]))
        rows["移植"].append(bank.transplant(tok, rng))
        rows["g(θ,σ*=1.15)"].append(simulate_hum(tok, theta, 1.15, rng))
    print(f"  {'':14s}{'有聲':>8s}{'起音/音':>9s}{'|Δ相鄰|>.5':>11s}")
    n_notes = sum(len(token_notes(r["tokens"])) for r in held)
    for k, v in rows.items():
        voiced = np.mean(np.concatenate([np.isfinite(p) for p, _ in v]))
        ons = sum(int(o.sum()) for _, o in v) / n_notes
        wob = np.nanmean(np.concatenate([np.abs(np.diff(p)) > 0.5 for p, _ in v]))
        print(f"  {k:14s}{voiced:8.3f}{ons:9.3f}{wob:11.3f}")
    print("  （移植在同一批錄音上會偏樂觀，因為誤差庫含這些錄音；這裡只是確認格式與量級）")

    ds = HumTransInfilling(recs[:300], train=True)
    item = ds[0]
    print(f"(C) 樣本：{len(ds)} 個視窗；x {tuple(item['x'].shape)}，遮罩 {int(item['mask'].sum())} 格，"
          f"哼唱有聲 {item['hum'][item['mask'], 1].mean():.2f}")
    assert (item["x"][item["mask"]] == torch.tensor(MASK_ID)).all()
    assert (item["x"][:, 1:] == torch.tensor(MASK_ID[1:])).all(), "伴奏 stream 應全為 MASK"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--splits", nargs="+", default=["TRAIN", "VALID"])
    ap.add_argument("--f0", default="pyin", choices=["pyin", "crepe"])
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    if a.build:
        for s in a.splits:
            assert s != "TEST", "TEST 只留給 real_hum_v3.py"
            build_cache(s, a.f0, a.jobs, a.limit)
    else:
        _selftest()
