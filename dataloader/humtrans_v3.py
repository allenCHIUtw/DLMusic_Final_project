"""v3 HumTrans 讀取：真人哼唱 → pYIN / CREPE → 量化到 16 分格點 → h̃（圖 (A) 紫色虛線區）。

HumTrans 的錄音和 MIDI 已同步（資料夾名稱 wav_data_sync_with_midi），所以 16 分格點直接取自 MIDI
的 tempo；再用 analysis/f0_utils.py 的 best_lag 微調整體時間位移。MIDI 只用來決定格點與擬合 θ_g，
送進模型的 h̃ 只來自音訊。HumTrans 和 POP909 不同曲，沒有 (h, x_M) 配對（(E)①）。

    python dataloader/humtrans_v3.py --limit 3     # 印出幾段哼唱的格點化結果
"""
import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import mido
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataloader.hum_degrade_v3 import quantize_f0, token_notes  # noqa: E402
from dataloader.pop_common import HOLD, REST, STEPS_PER_BEAT, notes_to_grid  # noqa: E402

# 預設資料根目錄：優先讀環境變數 HUMTRANS_ROOT，未設定時回退到專案目錄下的 data/HumTrans
HUMTRANS_ROOT = Path(os.environ.get("HUMTRANS_ROOT", ROOT / "data" / "HumTrans"))
F0_CACHE = Path.home() / ".cache" / "hum_f0_v3"
SR = 16000
HOP = 160           # 10 ms（16000 Hz 下每 160 點取一幀）
VOICED_TH = 0.25    # pYIN 有聲機率門檻：20 段 TRAIN 上音符內外分得最開（預設 0.5 會漏掉約四成男聲音符）


def list_pairs(root=HUMTRANS_ROOT, split="TEST", limit=None, seed=0):
    """官方切分中的 (名稱, wav, mid)；limit 時以固定種子抽樣。"""
    root = Path(root)
    split_file = root / "train_valid_test_keys.json"
    if not split_file.exists():
        raise FileNotFoundError(
            f"找不到 HumTrans 切分檔：{split_file}（可用 --humtrans / --root 或環境變數 HUMTRANS_ROOT 指定）"
        )
    keys = json.loads(split_file.read_text(encoding="utf-8"))[split]
    pairs = [(k, root / "wav_data_sync_with_midi" / f"{k}.wav", root / "midi_data" / f"{k}.mid") for k in keys]
    pairs = [p for p in pairs if p[1].exists() and p[2].exists()]
    if limit and limit < len(pairs):
        pick = np.sort(np.random.default_rng(seed).choice(len(pairs), limit, replace=False))
        pairs = [pairs[i] for i in pick]
    return pairs


def load_audio(path):
    import librosa
    y, _ = librosa.load(path, sr=SR, mono=True)
    return y


def extract_f0(wav, method="pyin", device=None):
    """回傳 dict：f0（Hz，每個 frame 的最佳估計）、voiced_prob、hop（秒）、onsets（能量起音，秒）。結果快取。

    有聲與否由呼叫端用 voiced_prob > VOICED_TH 決定。
    """
    cache = F0_CACHE / method / f"{Path(wav).stem}.npz"
    if cache.exists():
        z = np.load(cache)
        return {k: z[k] for k in z.files} | {"hop": float(z["hop"])}
    import librosa
    y = load_audio(wav)
    if method == "pyin":
        f0, _, prob = librosa.pyin(y, fmin=65.0, fmax=1000.0, sr=SR, frame_length=1024, hop_length=HOP,
                                    fill_na=None)      # 保留每個 frame 的最佳估計，有聲與否由 VOICED_TH 決定
        f0 = np.where(prob > 0, f0, np.nan)
    elif method == "crepe":
        from analysis.f0_utils import extract_f0 as crepe_f0
        f0, prob, _ = crepe_f0(wav, device or "cpu", model="full", hop=HOP / SR, fmin=65.0, fmax=1000.0)
        n = min(len(f0), int(np.ceil(len(y) / HOP)) + 1)
        f0, prob = f0[:n], prob[:n]
        f0 = np.where(prob > 0, f0, np.nan)
    else:
        raise ValueError(method)
    onsets = librosa.onset.onset_detect(y=y, sr=SR, hop_length=HOP, units="time")
    out = {"f0": f0.astype(np.float32), "voiced_prob": np.nan_to_num(prob).astype(np.float32),
           "hop": HOP / SR, "onsets": np.asarray(onsets, np.float32)}
    cache.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=cache.parent, suffix=".npz")
    os.close(fd)
    np.savez(tmp, **out)
    os.replace(tmp, cache)
    return out


def midi_grid(path):
    """HumTrans MIDI -> (notes [(on 秒, off 秒, pitch)], 16 分格 token (S,), 格邊界秒數 (S+1,))。"""
    mid = mido.MidiFile(path)
    tempi, notes = [(0, 500_000)], []
    for track in mid.tracks:
        tick, active = 0, {}
        for msg in track:
            tick += msg.time
            if msg.type == "set_tempo":
                tempi.append((tick, msg.tempo))
            elif msg.type == "note_on" and msg.velocity > 0:
                active.setdefault(msg.note, []).append(tick)
            elif msg.type in ("note_on", "note_off") and active.get(msg.note):
                notes.append((active[msg.note].pop(0), tick, msg.note))
    if not notes:
        return [], np.zeros(0, np.int64), np.zeros(1)
    tempi = dict(sorted(tempi))
    tpb = mid.ticks_per_beat
    end_tick = max(n[1] for n in notes)
    n_beats = int(np.ceil(end_tick / tpb)) + 1
    marks = sorted(tempi)
    ticks = np.array(marks + [max(end_tick, n_beats * tpb) + 1], float)
    spt = np.array([tempi[t] for t in marks]) / 1e6 / tpb
    secs = np.concatenate([[0.0], np.cumsum(np.diff(ticks) * spt)])
    to_sec = lambda t: np.interp(t, ticks, secs)
    beat_times = to_sec(np.arange(n_beats + 1) * tpb)
    notes_sec = sorted((float(to_sec(a)), float(to_sec(b)), int(p)) for a, b, p in notes)
    tokens = notes_to_grid(notes_sec, beat_times)
    edges = to_sec(np.arange(len(tokens) + 1) * tpb / STEPS_PER_BEAT)
    return notes_sec, tokens, edges


def clean_grid(tokens):
    """MIDI token -> (pitch (S,)，休止為 nan；onset (S,))，和 simulate_hum 的輸出格式相同。"""
    pitch = np.full(len(tokens), np.nan)
    onset = np.zeros(len(tokens), bool)
    for a, b, p, has in token_notes(tokens):
        pitch[a:b] = p
        onset[a] = has
    return pitch, onset


def hum_grid(wav, midi, method="pyin", max_lag=1.5):
    """將單段真人哼唱音訊與其同步 MIDI 轉為 16 分格點特徵。

    流程：讀取 MIDI 16 分格點時間邊界 -> pYIN/CREPE 抽 F0 -> 以 `best_lag` 微調時間位移 ->
    量化成逐 16 分格的 `(pitch, onset)`（格式與 `simulate_hum` 完全對齊）。
    """
    from analysis.f0_utils import best_lag, hz_to_midi
    notes, tokens, edges = midi_grid(midi)
    f = extract_f0(wav, method)
    times = np.arange(len(f["f0"])) * f["hop"]
    f0m = hz_to_midi(np.nan_to_num(f["f0"]))
    voiced = (f["voiced_prob"] > VOICED_TH) & np.isfinite(f0m)
    lag = best_lag(times, f0m, voiced, notes, max_lag, f["hop"]) if notes else 0.0
    pitch, onset = quantize_f0(np.nan_to_num(f0m), voiced, times, edges + lag, onset_times=f["onsets"])
    return {"pitch": pitch, "onset": onset, "tokens": tokens, "edges": edges, "lag": lag, "notes": notes,
            "f0m": f0m, "voiced": voiced, "times": times}


def best_segment(tokens, pitch, n_steps):
    """在一段哼唱中找 n_steps 格、從拍點開始、MIDI 起音最多且哼唱有聲比例高的區段起點；太短回傳 None。"""
    if len(tokens) < n_steps:
        return None
    best, score = None, -1.0
    for s in range(0, len(tokens) - n_steps + 1, STEPS_PER_BEAT):
        seg = tokens[s:s + n_steps]
        sc = (seg < HOLD).sum() + 4 * np.isfinite(pitch[s:s + n_steps]).mean()
        if (seg < HOLD).sum() >= 3 and sc > score:
            best, score = s, sc
    return best


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="TEST")
    ap.add_argument("--limit", type=int, default=3)
    ap.add_argument("--f0", default="pyin", choices=["pyin", "crepe"])
    a = ap.parse_args()
    for name, wav, mid in list_pairs(split=a.split, limit=a.limit):
        g = hum_grid(wav, mid, a.f0)
        names = {HOLD: "--", REST: " ."}
        print(f"{name}: {len(g['tokens'])} 格，lag {g['lag']:+.2f}s，有聲 {np.isfinite(g['pitch']).mean():.0%}")
        print("  MIDI:", " ".join(names.get(t, f"{t:2d}") for t in g["tokens"][:32]))
        print("  hum :", " ".join(" ." if not np.isfinite(p) else (f"{p:4.1f}"[-4:] if o else " ~~ ")
                                  for p, o in zip(g["pitch"][:32], g["onset"][:32])))
