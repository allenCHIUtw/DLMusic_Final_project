"""【V5A3】推論：選一首 POP909 歌，切 n 小節、填 m 小節，用自由哼唱決定新旋律（圖 (B)）。

哼唱不必跟節拍器：剪掉頭尾無聲後，拉成 m 小節的長度。m 由使用者指定，預設 m = n。

    python src/infer_v5a3.py runs/<run> --song 050 --bar 20 --cut 4                       # 沒有錄音：用原旋律模擬自由哼唱
    python src/infer_v5a3.py runs/<run> --song 050 --bar 20 --cut 4 --hum my_hum.wav       # 自己的錄音
    python src/infer_v5a3.py runs/<run> --song 050 --bar 20 --cut 2 --fill 4 --hum my_hum.wav --chord off
    python src/infer_v5a3.py runs/<run> --song 050 --bar 20 --cut 2 --fill 2 --chord "C:maj,G:7/3 A:min"
                                        # 小節用空白隔開；一小節內多個和弦用逗號隔開、平均分（1、2 或 4 個），要 token 模型
    python src/infer_v5a3.py runs/<--arch v5a1 的 run> … --hum my_hum.wav --hum-start 1.2     # 跟著節拍哼，B 段從錄音第 1.2 秒開始

哼唱怎麼放（--hum-timing，預設照 checkpoint）：free 剪頭尾再拉成 m 小節；aligned 照原曲節拍逐格放，只能 m = n。

輸出（--out，預設 runs/infer_v5a3/<歌>_<小節>）
    result.png     matplotlib：哼唱音高、原曲與補全的鋼琴捲簾、照抄的 attention 與閘門（照抄模型才有）
    *.wav、*.mid   原曲片段、挖空、補全（有哼唱／無哼唱）、規則法
    full_song.mid  接好的整首（N − n + m 小節）

限制：整首 MIDI 是由 token 還原，只含 4/4 的小節，伴奏的八度與音色和原始 MIDI 不同；變速也以中位數 BPM 代替。
checkpoint 也可以給 V5A1、V5A2（和弦自動用每小節一個），方便比較；它們的 --hum-timing 預設是 free。
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataloader.chord_timeline_v5a3 import finalize, parse_chord_bass, repeat_bars, seg_chord  # noqa: E402
from dataloader.hum_degrade_v5a3 import DEFAULT_THETA, simulate_hum, token_notes  # noqa: E402
from dataloader.hum_draft_v5a3 import W_ALIGNED, base_draft, paste_tokens  # noqa: E402
from dataloader.hum_warp_v5a3 import WarpParams, frames_to_bins, make_hum, recording_to_bins  # noqa: E402
from dataloader.POPloader_v5a3 import (HOLD, MASK_ID, MEL, NO_HARM, NO_VEL, REST, STEPS_PER_BAR,  # noqa: E402
                                       STEPS_PER_BEAT, default_root, load_all, pack_hum, splice)
from dataloader.pop_common import MODES, NO_ROOT, QUALITIES  # noqa: E402
from models.hum_chord_transformer_v5a3 import load_model  # noqa: E402
from src.generate_v5a3 import SR, infill, line_notes, parts_of, render, setup_plt, write_midi, write_wav  # noqa: E402

# ---- 和弦記號格式化常數（供選用 --html 試聽頁顯示級數與絕對和弦名） ----
NOTE_NAMES = ("C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
DEGREE_NAMES = ("I", "bII", "II", "bIII", "III", "IV", "#IV", "V", "bVI", "VI", "bVII", "VII")
MINOR_QUALITIES = {"min", "dim", "min7", "min6", "hdim7", "dim7", "minmaj7"}
QUALITY_SUFFIX = {
    "N": "N", "maj": "", "min": "m", "dim": "dim", "aug": "aug",
    "sus2": "sus2", "sus4": "sus4", "7": "7", "maj7": "maj7", "min7": "m7",
    "sus4(b7)": "7sus4", "maj6": "6", "min6": "m6", "hdim7": "m7b5",
    "dim7": "dim7", "minmaj7": "mM7",
}

N_BARS = 16
EMPTY = (REST, REST, NO_HARM, NO_VEL)


class EditError(ValueError):
    """使用者可以自行修正的輸入問題。"""


def song_bpm(sid, root):
    path = Path(root) / sid / "beat_midi.txt"
    if not path.exists():
        return 100.0                                    # POP909-CL 沒有原曲速度，每首固定 0.6 秒一拍
    beats = np.loadtxt(path)[:, 0]
    return float(np.clip(60 / np.median(np.diff(beats)), 30, 300))


def read_recording(wav):
    """錄音 -> 逐 frame 音高 dict（times、f0m、voiced、onsets、hop）。"""
    from dataloader.humtrans_audio_v5a3 import VOICED_TH, extract_f0
    f = extract_f0(str(wav), cache=False)
    with np.errstate(divide="ignore", invalid="ignore"):
        f0m = 69 + 12 * np.log2(np.nan_to_num(f["f0"]) / 440.0)
    voiced = (f["voiced_prob"] > VOICED_TH) & np.isfinite(f0m)
    return {"times": np.arange(len(f0m)) * f["hop"], "f0m": np.where(np.isfinite(f0m), f0m, 0.0), "voiced": voiced,
            "onsets": f["onsets"], "hop": f["hop"]}


def parse_fill(text, m, key, path):
    """"C:maj,G:7 A:min" -> (m, 16, 5)。key = (tonic, mode)。"""
    bars = [b.split(",") for b in text.split()]
    if len(bars) != m:
        raise EditError(f"和弦要剛好 {m} 小節（用空白隔開），現在有 {len(bars)} 小節")
    if any(len(b) not in (1, 2, 4) for b in bars):
        raise EditError("一小節只能放 1、2 或 4 個和弦")
    if path == "bar" and any(len(b) > 1 for b in bars):
        raise EditError("這個模型每小節只能用一個和弦")
    try:
        cells = np.array([[(*c[:2], *key, c[2]) for c in map(parse_chord_bass, b) for _ in range(STEPS_PER_BAR // len(b))] for b in bars])
    except (ValueError, KeyError, IndexError):
        raise EditError("有看不懂的和弦；寫法例：C:maj A:min G:7/3（N = 沒有和弦）") from None
    return repeat_bars(cells[:, 0, :4]) if path == "bar" else cells


class Editor:
    """載入一次模型，可以重複編輯；infer 和 demo 共用。"""

    def __init__(self, checkpoint, data_root=None, device=None, dataset=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.ck = load_model(checkpoint, self.device)
        self.dataset = dataset or self.ck.get("dataset", "pop909")     # 預設和訓練資料相同
        self.root = data_root or default_root(self.dataset)
        self.songs = load_all(self.root, self.dataset)
        self.weights = self.ck.get("weights", W_ALIGNED)
        self.version = self.ck.get("version", "?") + (f" {self.ck['stage']}" if "stage" in self.ck else "")
        self.K = self.model.hum_k
        self.chord_path = self.ck.get("chord_path", "bar")           # V5A1、V5A2 都是每小節一個
        self.hum_timing = self.ck.get("hum_timing", "free")
        self.trained_bars = self.ck.get("mask_bars", [2, 4])

    def song(self, sid):
        sid = str(sid).zfill(3)
        if not self.songs.get(sid):
            raise EditError(f"找不到歌曲 {sid}，或整首不是 4/4")
        return sid, self.songs[sid]

    def locate(self, sid, bar):
        """全曲第 bar 個 4/4 小節 -> (段落 index, 段內小節)"""
        for j, seg in enumerate(self.songs[sid]):
            if 0 <= bar < len(seg["tokens"]):
                return j, bar
            bar -= len(seg["tokens"])
        raise EditError("小節編號超出這首歌的長度")

    def edit(self, song, bar, n, m=None, recording=None, rec_range=(None, None), eta=0.5, chord="keep",
             temperature=0.2, rounds=10, seed=0, sigma=0.0, hum_timing=None):
        """回傳 dict（視窗、補全結果、哼唱、畫圖用資料）。recording：read_recording 的輸出；None = 模擬哼唱。
        sigma：模擬哼唱的走音強度（V5A1 的退化 g，含隨機移調）；0 = 只有速度變形，音高完全正確。"""
        sid, segs = self.song(song)
        m = n if m is None else m
        j, s = self.locate(sid, bar)
        seg = segs[j]
        timing = hum_timing or self.hum_timing
        if timing == "aligned" and m != n:
            raise EditError("逐格對齊（aligned）只能切幾小節就填幾小節")
        tokens, chords = seg["tokens"], seg_chord(seg, self.chord_path)
        fill, chord_on, fill_text = None, True, "重複原本的和弦"
        if chord == "off":
            chord_on, fill_text = False, "不給和弦"
        elif chord != "keep":
            fill, fill_text = parse_fill(chord, m, chords[min(s, len(chords) - 1), 0, 2:4], self.chord_path), chord
        try:
            win, wch, a, l, r = splice(tokens, chords, s, n, m, N_BARS, fill)
        except ValueError as e:
            raise EditError(str(e)) from None
        wch = finalize(wch)
        lo, hi = a * STEPS_PER_BAR, (a + m) * STEPS_PER_BAR
        L, x = hi - lo, win.reshape(-1, 4).astype(np.int64)

        rng, span, warn = np.random.default_rng(seed), None, []
        if recording is not None and timing == "aligned":
            if rec_range[0] is None:
                raise EditError("逐格對齊要知道 B 段從錄音第幾秒開始，請給 --hum-start；自由哼唱請改用 --hum-timing free")
            cells = np.r_[seg["edges"][s:s + m, :-1].reshape(-1), seg["edges"][s + m - 1, -1]]       # 原曲這幾小節的格起點
            cells = rec_range[0] + cells - cells[0]
            end = rec_range[1] if rec_range[1] is not None else np.inf
            voiced = recording["voiced"] & (recording["times"] < end)
            hums = {K: frames_to_bins(recording["f0m"], voiced, recording["times"],
                                      np.interp(np.arange(L * K + 1) / K, np.arange(L + 1), cells), recording["onsets"], K)
                    for K in {1, self.K}}
            if not np.isfinite(hums[1][0]).any():
                raise EditError("指定的範圍裡找不到穩定的音高，請確認 --hum-start")
            span, source = (float(cells[0]), float(cells[-1])), "你的哼唱（逐格對齊）"
            if span[1] > recording["times"][-1] + 0.25:
                warn.append(f"錄音在 {recording['times'][-1]:.1f} 秒就結束，B 段需要到 {span[1]:.1f} 秒；後面當作沒有哼唱")
        elif recording is not None:
            hums = {}
            for K in {1, self.K}:
                p, o, span = recording_to_bins(recording["f0m"], recording["voiced"], recording["times"], recording["hop"],
                                               L, K, recording["onsets"], *rec_range)
                hums[K] = (p, o)
            if span is None:
                raise EditError("錄音裡找不到穩定的音高：可能太小聲、太短，或背景噪音太大")
            source = "你的哼唱"
            if span[1] - span[0] < 0.25 * m:
                warn.append(f"哼唱只有 {span[1] - span[0]:.1f} 秒，要填 {m} 小節可能太短")
        else:
            mel = tokens[s:s + m, :, MEL].reshape(-1).astype(np.int64)
            if len(mel) < L or not (mel < HOLD).any():
                raise EditError("這裡沒有足夠的原旋律可以模擬哼唱，請換一個小節或改用錄音")
            notes = token_notes(mel)
            pitch, onset = np.full(L, np.nan), np.zeros(L, bool)
            if sigma > 0:
                pitch, onset = simulate_hum(mel, self.ck.get("theta") or DEFAULT_THETA, sigma, rng)
            else:
                for b, e, q, _ in notes:
                    pitch[b:e], onset[b] = q, True
            warp = WarpParams(**self.ck["warp"]) if "warp" in self.ck else WarpParams()
            hums = {K: make_hum(pitch, onset, notes, L, K, 1, ("free", eta) if timing == "free" else "aligned", warp, np.random.default_rng(seed))
                    for K in {1, self.K}}
            source = (f"模擬的自由哼唱（原旋律，速度變形 {eta:g}" if timing == "free" else "模擬的逐格對齊哼唱（原旋律") + (f"，走音 {sigma:g}）" if sigma > 0 else "，音高無誤差）")
        if m not in self.trained_bars:
            warn.append(f"這個模型訓練時只看過填 {', '.join(map(str, self.trained_bars))} 小節；填 {m} 小節的品質沒有保證")

        hum, draft, k = pack_hum(*hums[self.K], len(x), self.K, x[:, MEL], lo, hi, wch, self.weights)
        d, p = draft[:L * self.K], hums[self.K][0]
        both = (d >= 0) & np.isfinite(p)
        shift = int(round(float(np.median(d[both] - p[both])))) if both.any() else 0     # 實際移了幾個半音
        mask = np.zeros(len(x), bool)
        mask[lo:hi] = True
        batch = {key: torch.from_numpy(np.array(v))[None].to(self.device) for key, v in
                 dict(x=x, mask=mask, chord=wch, hum=hum, draft=draft).items()}
        gen = torch.Generator(self.device)
        out = {}
        for name, h in (("fill", True), ("nohum", False)):
            gen.manual_seed(seed)
            out[name] = infill(self.model, batch, chord_on, h, temperature, gen, rounds)[0].cpu().numpy()
        info = {}
        if self.model.copy is not None:
            with torch.no_grad():
                _, info = self.model(*(batch[q] for q in ("x", "mask", "chord", "hum", "draft")),
                                     torch.tensor([chord_on], device=self.device), aux=True)
            info = {"attn": info["attn"][0, lo:hi].float().cpu().numpy(), "g": info["g"][0, lo:hi].float().cpu().numpy()}
        rule = out["nohum"].copy()                      # 規則法只有旋律，伴奏借用「無哼唱」的結果，只供試聽
        rule[lo:hi, MEL] = paste_tokens(*hums[1], k)
        cut = x.copy()
        cut[lo:hi] = EMPTY
        whole = np.concatenate([np.concatenate([t["tokens"][:s], out["fill"][lo:hi].reshape(m, STEPS_PER_BAR, 4),
                                                t["tokens"][s + n:]]) if i == j else t["tokens"] for i, t in enumerate(segs)])
        orig = tokens[s - l:s + n + r].reshape(-1, 4)
        return {"song": sid, "bar": bar, "n": n, "m": m, "shift": shift, "bpm": song_bpm(sid, self.root), "source": source,
                "chord": fill_text, "chord_seq": wch, "chord_on": chord_on, "warn": warn, "lo": lo, "hi": hi,
                "left": l, "right": r, "original": orig, "cut": cut, "fill": out["fill"], "nohum": out["nohum"],
                "rule": rule, "whole": whole.reshape(-1, 4), "hum": hums[self.K], "draft": draft[:L * self.K],
                "K": self.K, "recording": recording, "span": span, "version": self.version, **info}

    # ------------------------------------------------------------ 輸出

    def save(self, res, out, context=2, html=False):
        """寫出 WAV、MIDI、result.png；若 `html=True` 額外產生互動式 `index.html` 試聽頁。"""
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        pad = context * STEPS_PER_BAR
        a = max(0, res["lo"] - pad)
        cutL = res["n"] * STEPS_PER_BAR
        clips = [("原曲", "original", res["original"][a:min(res["lo"] + cutL + pad, len(res["original"]))]),
                 ("挖空", "cut", res["cut"][a:res["hi"] + pad]),
                 ("補全：哼唱", "fill", res["fill"][a:res["hi"] + pad]),
                 ("補全：不用哼唱（對照）", "nohum", res["nohum"][a:res["hi"] + pad]),
                 ("規則法：貼上＋自動對調（伴奏借自上一項）", "rule", res["rule"][a:res["hi"] + pad])]
        files = []
        for label, name, seq in clips:
            parts = parts_of(seq)
            write_midi(out / f"{name}.mid", parts, res["bpm"])
            write_wav(out / f"{name}.wav", render(parts, res["bpm"], len(seq)))
            files.append((label, name))
        write_midi(out / "full_song.mid", parts_of(res["whole"]), res["bpm"])
        plot_result(res, out / "result.png", context)
        (out / "info.json").write_text(json.dumps(
            {k: res[k] for k in ("song", "bar", "n", "m", "shift", "bpm", "source", "chord", "warn", "version")},
            ensure_ascii=False, indent=1), encoding="utf-8")
        if html:
            write_index_html(res, clips, out / "index.html", context)
        return files


def _roll(ax, notes, off, color, label, **kw):
    for i, (t, d, p, _) in enumerate(notes):
        ax.barh(p, d / STEPS_PER_BAR, left=(t + off) / STEPS_PER_BAR, height=0.8, color=color, label=label if i == 0 else None, **kw)


def plot_result(res, path, context=2):
    plt = setup_plt()
    lo, hi, K = res["lo"], res["hi"], res["K"]
    has_attn = "attn" in res
    fig, axes = plt.subplots(3 + has_attn, 1, figsize=(12, 9 + 3 * has_attn),
                             gridspec_kw={"height_ratios": [1.1, 1.2, 1.5] + [1.3] * has_attn})
    # 1. 哼唱
    ax, rec = axes[0], res["recording"]
    if rec is not None:
        ax.plot(rec["times"], np.where(rec["voiced"], rec["f0m"], np.nan), color="#d98200", lw=1.5)
        ax.axvspan(*res["span"], color="#d98200", alpha=0.1)
        ax.set_xlabel("錄音時間（秒）；淺色區 = 剪掉頭尾無聲後拿來用的部分")
        ax.set_ylabel("MIDI 音高")
    else:
        p, o = res["hum"]
        u = (np.arange(len(p)) + 0.5) / K / STEPS_PER_BAR
        ax.plot(u, p, color="#d98200", lw=2)
        ax.plot(u[o], p[o], "o", color="#d98200", ms=4)
        ax.set_xlabel("頭尾對齊後的位置（小節）；圓點 = 起音")
        ax.set_ylabel("MIDI 音高")
    ax.set_title(f"① {res['source']}", loc="left", fontsize=10)
    # 2. 原曲、3. 補全
    pad = context * STEPS_PER_BAR
    for ax, seq, end, title in ((axes[1], res["original"], lo + res["n"] * STEPS_PER_BAR, f"② 原曲（切掉 {res['n']} 小節）"),
                                (axes[2], res["fill"], hi, f"③ 補全（填入 {res['m']} 小節），哼唱自動移調 {res['shift']:+d} 半音")):
        a, b = max(0, lo - pad), min(len(seq), end + pad)
        parts = parts_of(seq[a:b])
        _roll(ax, parts[2][1], a - lo, "#c5cbd3", "和聲")
        _roll(ax, parts[1][1], a - lo, "#8fa3b8", "低音")
        _roll(ax, parts[0][1], a - lo, "#1f6fb4", "旋律")
        ax.axvspan(0, (end - lo) / STEPS_PER_BAR, color="#c0392b", alpha=0.07)
        ax.set_xlim((a - lo) / STEPS_PER_BAR, (b - lo) / STEPS_PER_BAR)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_ylabel("MIDI 音高")
        ax.set_xlabel("小節（0 = 切口）")
        if ax is axes[2]:
            d = res["draft"].astype(float)
            d[d < 0] = np.nan
            ax.plot((np.arange(len(d)) + 0.5) / K / STEPS_PER_BAR, d, color="#d98200", lw=1.6, label="對調後的哼唱")
        ax.legend(fontsize=7, loc="upper right", ncol=4)
    if has_attn:
        ax = axes[3]
        A = res["attn"]
        ax.imshow(A.T, origin="lower", aspect="auto", cmap="magma", extent=(0, res["m"], 0, res["m"]),
                  vmax=max(1e-6, np.percentile(A, 99.5)))
        ax.grid(False)
        ax.set_xlabel("輸出位置（小節）")
        ax.set_ylabel("哼唱位置（小節）")
        ax.set_title("④ 照抄 attention（應大致沿對角線）；白線 = 閘門 g（右軸，0 = 照抄，1 = 模型自己決定）", loc="left", fontsize=10)
        ax2 = ax.twinx()
        ax2.plot((np.arange(len(res["g"])) + 0.5) / STEPS_PER_BAR, res["g"], color="w", lw=1.4)
        ax2.set_ylim(0, 1)
        ax2.grid(False)
        ax2.spines["right"].set_visible(True)
    fig.suptitle(f"歌曲 {res['song']}，第 {res['bar']} 小節起；{res['version']}；{res['chord']}", fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- 選用：互動式 HTML Piano Roll 試聽頁

def _fmt_cell_chord(row):
    """將逐格和弦 `[root, quality, tonic, mode, bass, ...]` 轉為「羅馬數字級數 (絕對和弦名)」。"""
    r, q, tonic = int(row[0]), int(row[1]), int(row[2])
    bs = int(row[4]) if len(row) >= 5 else r
    if r == NO_ROOT or q == 0:
        return "N"
    qn = QUALITIES[q]
    suf = QUALITY_SUFFIX.get(qn, qn)
    abs_l = NOTE_NAMES[r % 12] + suf + (f"/{NOTE_NAMES[bs % 12]}" if bs != r and bs != NO_ROOT else "")
    deg = DEGREE_NAMES[(r - tonic) % 12]
    if qn in MINOR_QUALITIES:
        deg = deg.lower()
    deg_suf = "" if qn in ("maj", "min") else (suf.removeprefix("m") if qn in MINOR_QUALITIES else suf)
    if qn == "hdim7":
        deg_suf = "m7b5"
    elif qn == "minmaj7":
        deg_suf = "M7"
    return f"{deg}{deg_suf} ({abs_l})"


def _chord_spans(chords_np):
    """將 `(T, >=4)` 逐格和弦壓縮成連續相同區段 `[[start_step, end_step, label], ...]`。"""
    spans = []
    for t, row in enumerate(chords_np):
        lbl = _fmt_cell_chord(row)
        if spans and spans[-1][2] == lbl:
            spans[-1][1] = t + 1
        else:
            spans.append([t, t + 1, lbl])
    return spans


def write_index_html(res, clips, path, context=2):
    """產生內含 HTML5 `<canvas>` Piano Roll、逐格級數和弦列與同步播放紅線的試聽網頁（`--html` 啟用）。"""
    import html as html_lib

    pad = context * STEPS_PER_BAR
    a = max(0, res["lo"] - pad)
    chord_seq = res["chord_seq"]
    chord_on = bool(res.get("chord_on", True))
    bpm = float(res["bpm"])
    mask_lo = res["lo"] - a
    mask_hi_fill = res["hi"] - a
    mask_hi_orig = mask_lo + res["n"] * STEPS_PER_BAR

    # 整理每一列（原曲、挖空、補全、無哼唱、規則法）的音符與和弦區段
    rolls, all_p = [], []
    for label, name, seq in clips:
        parts = {pn: [[int(s), int(l), int(p)] for s, l, p, _ in ns] for pn, ns, _ in parts_of(seq)}
        for ns in parts.values():
            all_p.extend(p for _, _, p in ns)
        m_hi = mask_hi_orig if name == "original" else mask_hi_fill
        c_end = min(len(chord_seq), a + len(seq))
        used = chord_on and name in ("original", "fill", "nohum")
        rolls.append({
            "label": label, "stem": name, "n_steps": int(len(seq)),
            "mask": [int(mask_lo), int(m_hi)], "bpm": bpm,
            "chord_used": bool(used), "chords": _chord_spans(chord_seq[a:c_end]),
            "parts": parts,
        })
    pmin, pmax = (max(24, min(all_p) - 2), min(108, max(all_p) + 2)) if all_p else (48, 84)
    for r in rolls:
        r["pmin"], r["pmax"] = int(pmin), int(pmax)

    # 整理標題調性文字（支援中途轉調）
    key_seen = []
    c_slice = chord_seq[a:min(len(chord_seq), res["hi"] + pad)]
    for row in c_slice:
        k = (int(row[2]) % 12, int(row[3]))
        if not key_seen or key_seen[-1] != k:
            key_seen.append(k)
    key_text = " → ".join(f"{NOTE_NAMES[t]} {MODES[m]}" for t, m in key_seen)

    items_html = "".join(
        f'<div class="item"><div class="row">'
        f'<span class="label">{html_lib.escape(r["label"])}</span>'
        f'<audio controls preload="none" src="{r["stem"]}.wav"></audio>'
        f'<a href="{r["stem"]}.mid">MIDI</a></div>'
        f'<canvas class="roll" data-idx="{i}" width="920" height="122" title="點擊可跳轉播放位置"></canvas></div>'
        for i, r in enumerate(rolls)
    )
    rolls_json = json.dumps(rolls, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    page = f"""<!doctype html><html lang="zh-Hant"><meta charset="utf-8">
<meta name="viewport" content="width=device-width"><title>V5A3 試聽（歌曲 {html_lib.escape(str(res['song']))}）</title>
<style>
body{{font-family:system-ui,-apple-system,sans-serif;max-width:960px;margin:2em auto;padding:0 1em;color:#0f172a}}
h1{{font-size:1.35em;margin-bottom:.3em}}
h2{{font-size:1.05em;margin:1.6em 0 .6em;padding-bottom:.25em;border-bottom:1px solid #e2e8f0}}
.legend{{display:flex;flex-wrap:wrap;gap:12px;align-items:center;font-size:.88em;margin:.8em 0 1em;color:#334155}}
.legend i{{display:inline-block;width:11px;height:11px;border-radius:2px;margin-right:4px;vertical-align:-1px}}
.legend .mask-swatch{{background:rgba(250,204,21,.35);border:1px dashed #ca8a04}}
.legend .hint{{color:#64748b;font-size:.92em}}
.item{{margin:.8em 0 1.2em}}
.row{{display:flex;align-items:center;gap:12px;flex-wrap:wrap;margin-bottom:4px}}
.label{{min-width:255px;font-weight:500;font-size:.94em}}
audio{{height:32px;flex:1;min-width:220px;max-width:460px}}
canvas.roll{{display:block;width:100%;height:122px;border-radius:4px;cursor:pointer}}
</style>
<h1>V5A3 試聽 — 歌曲 {html_lib.escape(str(res['song']))}</h1>
<p>來源：{html_lib.escape(res['source'])}｜版本：{html_lib.escape(res['version'])}｜{bpm:g} BPM｜<a href="result.png">查看 result.png</a>｜<a href="full_song.mid">下載接回整首 full_song.mid</a></p>
<div class="legend">
  <span><i style="background:#2563eb"></i>MELODY</span>
  <span><i style="background:#16a34a"></i>BASS</span>
  <span><i style="background:#ea580c"></i>HARM</span>
  <span><i class="mask-swatch"></i>遮罩補全區</span>
  <span class="hint">（頂端顯示逐格級數和弦；點擊音符圖可跳轉播放）</span>
</div>
<h2>歌曲 {html_lib.escape(str(res['song']))}（調性：{html_lib.escape(key_text)}），第 {res['bar']} 小節起切 {res['n']}、填 {res['m']}</h2>
{items_html}
<script>addEventListener("play",e=>document.querySelectorAll("audio").forEach(a=>a!==e.target&&a.pause()),true)</script>
<script>
// ---- 顏色與繪圖設定 ----
const ROLLS = {rolls_json};
const PART_COLOR = {{ MELODY: "#2563eb", BASS: "#16a34a", HARM: "#ea580c" }};
const PART_ORDER = ["HARM", "BASS", "MELODY"];
const STEPS_PER_BAR = {STEPS_PER_BAR};

// ---- 繪製單張 Piano Roll（逐格和弦列、小節線、遮罩區、四聲部音符、播放紅線） ----
function drawRoll(canvas, data, playStep) {{
  const dpr = window.devicePixelRatio || 1;
  const cssW = canvas.clientWidth || 920;
  const cssH = canvas.clientHeight || 122;
  if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {{
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
  }}
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const topPad = 24;
  const W = cssW, H = cssH - topPad;
  const nSteps = Math.max(1, data.n_steps);
  const pMin = data.pmin, pMax = Math.max(pMin + 1, data.pmax);
  const pSpan = pMax - pMin + 1;
  const xOf = (s) => (s / nSteps) * W;
  const yOf = (p) => topPad + H - ((p - pMin + 1) / pSpan) * H;
  const noteH = Math.max(2.5, H / pSpan);

  ctx.fillStyle = "#f8fafc"; ctx.fillRect(0, 0, W, cssH);
  ctx.fillStyle = "#f1f5f9"; ctx.fillRect(0, 0, W, topPad);

  const [m0, m1] = data.mask;
  if (m1 > m0) {{
    ctx.fillStyle = "rgba(250, 204, 21, 0.22)";
    ctx.fillRect(xOf(m0), 0, xOf(m1 - m0), cssH);
  }}

  ctx.strokeStyle = "#e2e8f0"; ctx.lineWidth = 1;
  for (let p = Math.ceil(pMin / 12) * 12; p <= pMax; p += 12) {{
    const y = Math.round(yOf(p) + noteH / 2) + 0.5;
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke();
  }}
  ctx.strokeStyle = "#cbd5e1";
  for (let s = STEPS_PER_BAR; s < nSteps; s += STEPS_PER_BAR) {{
    const x = Math.round(xOf(s)) + 0.5;
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, cssH); ctx.stroke();
  }}

  // 頂端逐格和弦區段（小節內換和弦會畫虛線分隔）
  ctx.strokeStyle = "#cbd5e1";
  ctx.beginPath(); ctx.moveTo(0, topPad + 0.5); ctx.lineTo(W, topPad + 0.5); ctx.stroke();
  ctx.textAlign = "left"; ctx.textBaseline = "middle";
  for (const [s0, s1, lbl] of data.chords) {{
    const inMask = (s0 >= m0 && s0 < m1);
    if (s0 > 0 && s0 % STEPS_PER_BAR !== 0) {{
      ctx.save(); ctx.strokeStyle = "rgba(148,163,184,0.6)"; ctx.setLineDash([2, 2]);
      ctx.beginPath(); ctx.moveTo(xOf(s0), 0); ctx.lineTo(xOf(s0), topPad); ctx.stroke(); ctx.restore();
    }}
    const show = (inMask && !data.chord_used) ? "—" : lbl;
    ctx.font = (inMask && data.chord_used) ? "600 10px system-ui,sans-serif" : "500 9.5px system-ui,sans-serif";
    ctx.fillStyle = (inMask && data.chord_used) ? "#92400e" : (inMask ? "#94a3b8" : "#475569");
    ctx.fillText(show, xOf(s0) + 3, topPad / 2 + 0.5);
  }}

  // 遮罩前後接縫虛線
  if (m1 > m0) {{
    ctx.save(); ctx.strokeStyle = "#ca8a04"; ctx.setLineDash([4, 3]); ctx.lineWidth = 1.25;
    for (const s of [m0, m1]) {{
      const x = xOf(s); ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, cssH); ctx.stroke();
    }}
    ctx.restore();
  }}

  for (const name of PART_ORDER) {{
    const notes = data.parts[name];
    if (!notes) continue;
    ctx.fillStyle = PART_COLOR[name] || "#334155";
    ctx.globalAlpha = name === "HARM" ? 0.65 : 0.9;
    for (const [s, len, p] of notes) {{
      if (p < pMin || p > pMax) continue;
      ctx.fillRect(xOf(s), yOf(p), Math.max(1.5, xOf(len) - 0.8), Math.max(2, noteH - 0.6));
    }}
  }}
  ctx.globalAlpha = 1.0;
  ctx.strokeStyle = "#cbd5e1"; ctx.lineWidth = 1;
  ctx.strokeRect(0.5, 0.5, W - 1, cssH - 1);

  if (playStep !== null && playStep >= 0 && playStep <= nSteps) {{
    const px = xOf(playStep);
    ctx.strokeStyle = "#ef4444"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(px, 0); ctx.lineTo(px, cssH); ctx.stroke();
  }}
}}

// ---- 綁定音訊播放進度與點擊跳轉 ----
document.querySelectorAll("canvas.roll").forEach((canvas) => {{
  const data = ROLLS[Number(canvas.dataset.idx)];
  const stepSec = 60 / data.bpm / 4;
  const audio = canvas.closest(".item").querySelector("audio");
  let rafId = null;
  const renderNow = () => {{
    const step = (!audio.paused || audio.currentTime > 0) ? (audio.currentTime / stepSec) : null;
    drawRoll(canvas, data, step);
  }};
  const tick = () => {{
    renderNow();
    if (!audio.paused && !audio.ended) rafId = requestAnimationFrame(tick);
  }};
  drawRoll(canvas, data, null);
  audio.addEventListener("play", () => {{ cancelAnimationFrame(rafId); tick(); }});
  audio.addEventListener("pause", () => {{ cancelAnimationFrame(rafId); renderNow(); }});
  audio.addEventListener("seeked", renderNow);
  audio.addEventListener("timeupdate", () => {{ if (audio.paused) renderNow(); }});
  audio.addEventListener("ended", () => {{ cancelAnimationFrame(rafId); drawRoll(canvas, data, null); }});
  canvas.addEventListener("click", (e) => {{
    const rect = canvas.getBoundingClientRect();
    const frac = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
    audio.currentTime = frac * data.n_steps * stepSec;
    renderNow();
  }});
}});
window.addEventListener("resize", () => {{
  document.querySelectorAll("canvas.roll").forEach((canvas) => {{
    const data = ROLLS[Number(canvas.dataset.idx)];
    const audio = canvas.closest(".item").querySelector("audio");
    const stepSec = 60 / data.bpm / 4;
    const step = (!audio.paused || audio.currentTime > 0) ? (audio.currentTime / stepSec) : null;
    drawRoll(canvas, data, step);
  }});
}});
</script></html>"""
    Path(path).write_text(page, encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--song", default="050")
    p.add_argument("--bar", type=int, default=20, help="從全曲第幾個 4/4 小節開始切（0 起算）")
    p.add_argument("--cut", type=int, default=4, metavar="n", help="切掉幾小節；0 = 純插入")
    p.add_argument("--fill", type=int, metavar="m", help="填入幾小節，預設和 --cut 相同")
    p.add_argument("--hum", type=Path, help="自由哼唱錄音；不給就用原旋律模擬")
    p.add_argument("--hum-start", type=float, help="只用錄音第幾秒之後；aligned 時 = B 段第一拍在錄音的第幾秒（必填）")
    p.add_argument("--hum-timing", choices=["free", "aligned"], help="預設照 checkpoint")
    p.add_argument("--hum-end", type=float, help="只用錄音第幾秒之前")
    p.add_argument("--eta", type=float, default=0.5, help="模擬哼唱的速度變形強度")
    p.add_argument("--sigma", type=float, default=0.0, help="模擬哼唱的走音強度（含隨機移調）；0 = 音高完全正確")
    p.add_argument("--chord", default="keep", help='keep = 重複原和弦；off = 不給和弦；或 "C:maj,G:7 A:min …"（空白隔小節、逗號隔小節內的和弦）')
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--rounds", type=int, default=10, help="MaskGIT 輪數；0 = 由左到右")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--context", type=int, default=2, help="試聽時前後各留幾小節")
    p.add_argument("--data-root", type=Path, help="不給就用 --dataset 的預設位置")
    p.add_argument("--dataset", choices=["pop909", "pop909_cl"], help="歌從哪個資料集讀；預設照 checkpoint")
    p.add_argument("--out", type=Path)
    p.add_argument("--html", action="store_true", help="額外產生含 Piano Roll 與逐格級數和弦的互動式試聽頁 index.html")
    a = p.parse_args()
    if a.hum and not a.hum.exists():
        sys.exit(f"找不到錄音 {a.hum}")
    ed = Editor(a.checkpoint, a.data_root, dataset=a.dataset)
    try:
        res = ed.edit(a.song, a.bar, a.cut, a.fill, read_recording(a.hum) if a.hum else None, (a.hum_start, a.hum_end),
                      a.eta, a.chord, a.temperature, a.rounds, a.seed, a.sigma, a.hum_timing)
    except EditError as e:
        sys.exit(f"無法編輯：{e}")
    out = a.out or ROOT / "runs" / "infer_v5a3" / f"song{res['song']}_bar{a.bar}_cut{res['n']}_fill{res['m']}"
    ed.save(res, out, a.context, html=a.html)
    print(f"歌曲 {res['song']}：第 {a.bar} 小節起切 {res['n']}、填 {res['m']}；{res['source']}；哼唱自動移調 {res['shift']:+d} 半音；{res['bpm']:.0f} BPM")
    if res["span"]:
        print(f"使用錄音的 {res['span'][0]:.2f}–{res['span'][1]:.2f} 秒")
    for w in res["warn"]:
        print("⚠", w)
    print(f"圖、音檔與整首 MIDI 在 {out}/")


if __name__ == "__main__":
    main()
