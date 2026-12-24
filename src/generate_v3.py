"""v3 生成與試聽：把補全結果渲染成 MIDI / WAV，並產生網頁播放器。

    python src/generate_v3.py runs/v3_rel_lam0.5_s0_thfit --n 4                   # 四種條件並排
    python src/generate_v3.py runs/v3_rel_lam0.5_s0_thfit runs/v3_rel_lam0_s0_thfit --conds both --n 4

每個片段：原曲、挖空、擬哼唱（以原曲旋律的音域播放，只當參考），以及每個模型在各條件下的補全。
補全由左到右逐格抽樣（和 v1 的 generate.py 相同）：已抽出的格會成為後面的上下文。
四個聲部：旋律（鋼琴音色、較響）、低音、和聲（音級集合以 G3–F#4 的密集排列彈出，延續到下一個和聲起音，
最多半小節），力度取自 vel stream。用瀏覽器打開 runs/listen_v3/index.html 即可播放。
"""
import argparse
import html
import json
import sys
from pathlib import Path

import mido
import numpy as np
import torch
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataloader.pop_common import MODES, NO_ROOT, QUALITIES  # noqa: E402
from dataloader.POPloader_v3 import (BASS, DATA_ROOT, HARM, HOLD, MEL, NO_HARM, NO_VEL, REST,  # noqa: E402
                                     STEPS_PER_BAR, STEPS_PER_BEAT, VEL, POP909HumInfilling, vel_center)
from models.hum_chord_transformer_v3 import load_model  # noqa: E402

SR = 22050
HARM_LOW = 55          # 和聲音級放在 G3–F#4
HARM_MAX_LEN = 8
CONDS = {"none": (False, False), "chord": (True, False), "hum": (False, True), "both": (True, True)}
COND_NAMES = {"none": "無條件", "chord": "和弦", "hum": "哼唱", "both": "和弦＋哼唱"}


@torch.no_grad()
def infill(model, x, mask, chord, hum, chord_on, hum_on, temperature=0.8, gen=None):
    """由左到右逐格自回歸抽樣填補遮罩區（每次迭代同時採樣批次中每筆資料的第 j 個遮罩格）。

    注意：訓練時遮罩區整段同時為 MASK，推論時採由左到右逐格填入並作為後續格點上下文，
    這是目前已知的 train/inference mismatch（詳見 docs/experiments_and_limitations.md）。

    硬性合法性約束：
    - 休止符 (REST) 之後不可直接接延音 (HOLD)
    - 若 mel/bass/harm 任一聲部有起音，力度 vel 不可抽到 NO_VEL；若全無起音，強制為 NO_VEL
    """
    model.eval()
    device = x.device
    seq = x.clone()
    pos = mask.cumsum(1) - 1
    for j in range(int(mask.sum(1).max())):
        sel = mask & (pos == j)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(seq, mask, chord, hum, chord_on, hum_on, select=sel)
        b, t = sel.nonzero(as_tuple=True)
        prev = seq[b, t - 1]
        out = []
        for k in (MEL, BASS, HARM):
            lg = logits[k].float() / temperature
            if k != HARM:
                # 若前一格為 REST，遮蔽 HOLD 避免產生孤立無頭延音
                lg[:, HOLD] = torch.where(prev[:, k] == REST, -torch.inf, lg[:, HOLD])
            out.append(torch.multinomial(lg.softmax(-1), 1, generator=gen).squeeze(1))
        onset = (out[0] < HOLD) | (out[1] < HOLD) | (out[2] != NO_HARM)
        lg = logits[VEL].float() / temperature
        lg[:, NO_VEL] = torch.where(onset, -torch.inf, lg[:, NO_VEL])
        v = torch.multinomial(lg.softmax(-1), 1, generator=gen).squeeze(1)
        seq[b, t] = torch.stack([*out, torch.where(onset, v, NO_VEL)], -1)
    return seq


# ---------------------------------------------------------------- token -> 音符

def line_notes(col, vel):
    """單音聲部 -> [(起始格, 長度, pitch, velocity)]"""
    notes, cur = [], None
    for t, tok in enumerate(list(col) + [REST]):
        if tok == HOLD:
            continue
        if cur is not None:
            notes.append((cur[0], t - cur[0], cur[1], cur[2]))
        cur = (t, int(tok), _vel(vel, t)) if tok < HOLD else None
    return notes


def harm_notes(col, vel):
    """將 12-bit 和聲音級序列解碼為密集排列（G3–F#4）的伴奏音符列表，長度延伸至下一個起音或半小節。"""
    onsets = [t for t, h in enumerate(col) if h != NO_HARM]
    notes = []
    for i, t in enumerate(onsets):
        end = min(onsets[i + 1] if i + 1 < len(onsets) else len(col), t + HARM_MAX_LEN)
        for pc in range(12):
            if col[t] >> pc & 1:
                notes.append((t, end - t, HARM_LOW + (pc - HARM_LOW) % 12, _vel(vel, t)))
    return notes


def _vel(vel, t):
    return int(vel_center(vel[t])) if t < len(vel) and vel[t] < NO_VEL else 80


def parts_of(seq, with_acc=True):
    """(T, 4) token -> [(名稱, notes, 音量比例)]"""
    seq = np.asarray(seq)
    v = seq[:, VEL]
    parts = [("MELODY", line_notes(seq[:, MEL], v), 1.0)]
    if with_acc:
        parts += [("BASS", line_notes(seq[:, BASS], v), 0.7), ("HARM", harm_notes(seq[:, HARM], v), 0.45)]
    return parts


def hum_notes(feat, ref_pitch):
    """擬哼唱特徵 (L, 3) -> 參考用的單音音符（以 ref_pitch 為中心，四捨五入到半音）。"""
    notes, cur = [], None
    for t, (rel, voiced, onset) in enumerate(list(feat) + [(0, 0, 0)]):
        p = int(round(ref_pitch + rel)) if voiced else None
        if cur and (p is None or onset or p != cur[2]):
            notes.append((cur[0], t - cur[0], cur[2], 90))
            cur = None
        if p is not None and cur is None:
            cur = [t, 0, p]
    return notes


# ---------------------------------------------------------------- 輸出

def write_midi(path, parts, bpm):
    """將多聲部音符列表匯出為多軌標準 MIDI 檔。"""
    mid = mido.MidiFile(ticks_per_beat=480)
    tick = 480 // STEPS_PER_BEAT
    for ch, (name, notes, scale) in enumerate(parts):
        track = mid.add_track(name)
        if ch == 0:
            track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm)))
        events = []
        for start, length, pitch, vel in notes:
            v = max(1, min(127, int(vel * scale)))
            events += [((start + length) * tick, 0, pitch), (start * tick, v, pitch)]
        now = 0
        for when, v, pitch in sorted(events):
            track.append(mido.Message("note_on", channel=ch, note=pitch, velocity=v, time=when - now))
            now = when
    mid.save(path)


def render(parts, bpm, n_steps):
    """加法合成（衰減泛音，像電鋼琴），回傳 float32 音訊。"""
    step = 60 / bpm / STEPS_PER_BEAT
    audio = np.zeros(int((n_steps * step + 1.0) * SR))
    for _, notes, scale in parts:
        for start, length, pitch, vel in notes:
            t = np.arange(int((length * step + 0.15) * SR)) / SR
            freq = 440 * 2 ** ((pitch - 69) / 12)
            tone = sum(0.5 ** h * np.sin(2 * np.pi * freq * (h + 1) * t) * np.exp(-(1.5 + h) * t)
                       for h in range(5) if freq * (h + 1) < SR / 2)
            tone *= np.minimum(t / 0.005, 1) * np.clip((t[-1] - t) / 0.15, 0, 1)
            s = int(start * step * SR)
            audio[s:s + len(t)] += tone * vel / 127 * scale
    return audio.astype(np.float32)


def write_wav(path, audio):
    audio = audio * 0.9 / max(np.abs(audio).max(), 1e-9)
    wavfile.write(path, SR, (audio * 32767).astype(np.int16))


# ---------------------------------------------------------------- Piano Roll 視覺化資料

NOTE_NAMES = ("C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
DEGREE_NAMES = ("I", "bII", "II", "bIII", "III", "IV", "#IV", "V", "bVI", "VI", "bVII", "VII")
MINOR_QUALITIES = {"min", "dim", "min7", "min6", "hdim7", "dim7", "minmaj7"}
QUALITY_SUFFIX = {
    "N": "N", "maj": "", "min": "m", "dim": "dim", "aug": "aug",
    "sus2": "sus2", "sus4": "sus4", "7": "7", "maj7": "maj7", "min7": "m7",
    "sus4(b7)": "7sus4", "maj6": "6", "min6": "m6", "hdim7": "m7b5",
    "dim7": "dim7", "minmaj7": "mM7",
}


def format_chord(root, quality, tonic=None, mode=None):
    """將 `(root, quality, tonic, mode)` 轉為易讀的和弦記號。

    若有提供 `tonic`（POP909 `key_audio.txt` 主音 0–11），會同時計算相對於主音的
    羅馬數字級數（小和弦／減和弦自動小寫，與 `ChordEncoder(cond='rel')` 一致），
    格式如 `'iim7 (Dm7)'`；未提供 `tonic` 時僅回傳絕對和弦名稱如 `'Dm7'`。
    """
    if root == NO_ROOT or quality == 0:
        return "N"
    q_name = QUALITIES[quality]
    suf = QUALITY_SUFFIX.get(q_name, q_name)
    abs_label = NOTE_NAMES[root % 12] + suf
    if tonic is None:
        return abs_label
    deg = DEGREE_NAMES[(root - tonic) % 12]
    if q_name in MINOR_QUALITIES:
        deg = deg.lower()
    deg_suf = "" if q_name in ("maj", "min") else suf.removeprefix("m") if q_name in MINOR_QUALITIES else suf
    # 例如 min7 -> suffix 為 m7，小寫級數後接 7 變成 iim7；dim -> iidim；hdim7 -> iim7b5
    if q_name == "hdim7":
        deg_suf = "m7b5"
    elif q_name == "minmaj7":
        deg_suf = "M7"
    return f"{deg}{deg_suf} ({abs_label})"


def format_key_summary(chords_np):
    """由試聽區段 `(bars, 4)` 的 `chord` 陣列整理調性文字（若中途轉調會依序列出）。"""
    seen = []
    for cr in chords_np:
        k = (int(cr[2]) % 12, int(cr[3]))
        if not seen or seen[-1] != k:
            seen.append(k)
    return " → ".join(f"{NOTE_NAMES[t]} {MODES[m]}" for t, m in seen)


def roll_data(parts, n_steps, mask_span, bpm, chords=None, chord_used=False):
    """將多聲部音符打包成精簡 JSON 結構，供網頁 `<canvas>` 繪製 Piano Roll 與和弦列使用。

    Args:
        parts: `[(聲部名稱, [(start, length, pitch, vel), ...], scale)]`（來自 `parts_of()` 或 `hum_part`）。
        n_steps: 整段試聽音訊涵蓋的 16 分音符總格數。
        mask_span: `(mask_lo, mask_hi)`，遮罩補全區相對於此試聽區段起點的 16 分音符格數區間。
        bpm: 播放速度（用於換算 `<audio>` 秒數與格點位置，同步播放紅線）。
        chords: `list[str]`（選填），每小節一個和弦記號，對齊小節線顯示於 Piano Roll 頂端。
        chord_used: `bool`，該列模型實際是否有接收和弦條件（遮罩區顯示醒目顏色或「未輸入」）。

    Returns:
        dict: `{"n_steps", "mask", "bpm", "chords", "chord_used", "parts": {...}}`
    """
    return {
        "n_steps": int(n_steps),
        "mask": [int(mask_span[0]), int(mask_span[1])],
        "bpm": float(bpm),
        "chords": list(chords) if chords is not None else [],
        "chord_used": bool(chord_used),
        "parts": {
            name: [[int(s), int(l), int(p)] for s, l, p, _ in notes]
            for name, notes, _ in parts
        },
    }


def _shared_pitch_range(rolls):
    """計算同一首歌所有版本共用的音高範圍 `[pmin, pmax]`，讓各列縱軸精準對齊便於視覺對比。"""
    pitches = [n[2] for r in rolls if r for ns in r["parts"].values() for n in ns]
    if not pitches:
        return [48, 84]
    return [max(24, min(pitches) - 2), min(108, max(pitches) + 2)]


def write_page(path, clips, title="v3 哼唱＋和弦條件式補全試聽", note=""):
    """產生內含音訊播放器、MIDI 下載連結與輕量 `<canvas>` Piano Roll 的試聽網頁。

    相容兩種 `files` 元素格式：
    - 舊格式 `(label, file_stem)`：僅顯示播放器與 MIDI 下載連結（供 `demo_v3.py` / `real_hum_v3.py` 沿用）。
    - 新格式 `(label, file_stem, roll)`：額外繪製分色 Piano Roll、遮罩區高亮與同步播放進度紅線。
    """
    rolls = []
    rows = []
    has_roll = False

    # ---- 組裝每首歌的播放器列與對應 Piano Roll 容器 ----
    for head, files in clips:
        # 先收集這首歌所有版本的 roll，算出統一的音高縱軸 [pmin, pmax]
        song_rolls = [entry[2] if len(entry) >= 3 else None for entry in files]
        prange = _shared_pitch_range(song_rolls)
        item_html = []
        for entry in files:
            label, f = entry[0], entry[1]
            r = entry[2] if len(entry) >= 3 else None
            midi_link = "" if f.endswith("_hum_audio") else f'<a href="{f}.mid">MIDI</a>'
            roll_html = ""
            if r is not None:
                has_roll = True
                idx = len(rolls)
                rolls.append({**r, "pmin": prange[0], "pmax": prange[1]})
                roll_html = f'<canvas class="roll" data-idx="{idx}" width="840" height="112" title="點擊可跳轉播放位置"></canvas>'
            item_html.append(
                f'<div class="item" data-audio="a-{f}">'
                f'<div class="row"><span class="label">{html.escape(label)}</span>'
                f'<audio controls preload="none" src="{f}.wav"></audio>{midi_link}</div>'
                f'{roll_html}</div>'
            )
        rows.append(f'<h2>{html.escape(head)}</h2><div class="song">{"".join(item_html)}</div>')

    # ---- 圖例與內嵌 Canvas 繪圖／播放同步腳本（僅在有 Piano Roll 資料時啟用） ----
    legend_html = ""
    roll_script = ""
    if has_roll:
        legend_html = (
            '<div class="legend">'
            '<span><i style="background:#2563eb"></i>MELODY</span>'
            '<span><i style="background:#16a34a"></i>BASS</span>'
            '<span><i style="background:#ea580c"></i>HARM</span>'
            '<span><i style="background:#9333ea"></i>HUM（參考）</span>'
            '<span><i class="mask-swatch"></i>遮罩補全區</span>'
            '<span class="hint">（同曲共用音高縱軸；點擊音符圖可跳轉播放）</span>'
            '</div>'
        )
        # 避免資料中出現 </script> 意外提前關閉標籤
        rolls_json = json.dumps(rolls, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
        roll_script = f"""<script>
// ---- 顏色與繪圖設定 ----
const ROLLS = {rolls_json};
const PART_COLOR = {{ MELODY: "#2563eb", BASS: "#16a34a", HARM: "#ea580c", HUM: "#9333ea" }};
const PART_ORDER = ["HARM", "BASS", "MELODY", "HUM"];  // 先畫伴奏、後畫主旋律避免遮蔽
const STEPS_PER_BAR = {STEPS_PER_BAR};

// ---- 繪製單張 Piano Roll（頂端和弦列、小節線、遮罩區、四聲部音符、播放紅線） ----
function drawRoll(canvas, data, playStep) {{
  const dpr = window.devicePixelRatio || 1;
  const cssW = canvas.clientWidth || 840;
  const cssH = canvas.clientHeight || 112;
  if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {{
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
  }}
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  const hasChords = Array.isArray(data.chords) && data.chords.length > 0;
  const topPad = hasChords ? 20 : 0;   // 頂端保留 20px 顯示每小節當下和弦
  const W = cssW, H = cssH - topPad;
  const nSteps = Math.max(1, data.n_steps);
  const pMin = data.pmin, pMax = Math.max(pMin + 1, data.pmax);
  const pSpan = pMax - pMin + 1;
  const xOf = (s) => (s / nSteps) * W;
  const yOf = (p) => topPad + H - ((p - pMin + 1) / pSpan) * H;
  const noteH = Math.max(2.5, H / pSpan);

  // 背景
  ctx.fillStyle = "#f8fafc";
  ctx.fillRect(0, 0, W, cssH);
  if (hasChords) {{
    ctx.fillStyle = "#f1f5f9";
    ctx.fillRect(0, 0, W, topPad);
  }}

  // 高亮遮罩補全區 B（淺黃底色）
  const [m0, m1] = data.mask;
  if (m1 > m0) {{
    ctx.fillStyle = "rgba(250, 204, 21, 0.22)";
    ctx.fillRect(xOf(m0), 0, xOf(m1 - m0), cssH);
  }}

  // 頂端和弦文字與底線（精準對齊每一小節）
  if (hasChords) {{
    ctx.strokeStyle = "#cbd5e1";
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(0, topPad + 0.5); ctx.lineTo(W, topPad + 0.5); ctx.stroke();
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    for (let b = 0; b < data.chords.length; b++) {{
      const s0 = b * STEPS_PER_BAR;
      const inMask = (s0 >= m0 && s0 < m1);
      const label = (inMask && !data.chord_used) ? "未輸入" : data.chords[b];
      if (inMask && data.chord_used) {{
        ctx.font = "600 11.5px system-ui, -apple-system, sans-serif";
        ctx.fillStyle = "#92400e";
      }} else if (inMask) {{
        ctx.font = "400 10.5px system-ui, -apple-system, sans-serif";
        ctx.fillStyle = "#94a3b8";
      }} else {{
        ctx.font = "500 11px system-ui, -apple-system, sans-serif";
        ctx.fillStyle = "#475569";
      }}
      ctx.fillText(label, xOf(s0) + 5, topPad / 2 + 0.5);
    }}
  }}

  // C 音八度參考細線與小節線
  ctx.strokeStyle = "#e2e8f0";
  ctx.lineWidth = 1;
  for (let p = Math.ceil(pMin / 12) * 12; p <= pMax; p += 12) {{
    const y = Math.round(yOf(p) + noteH / 2) + 0.5;
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke();
  }}
  ctx.strokeStyle = "#cbd5e1";
  for (let s = STEPS_PER_BAR; s < nSteps; s += STEPS_PER_BAR) {{
    const x = Math.round(xOf(s)) + 0.5;
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, cssH); ctx.stroke();
  }}

  // 遮罩前後接縫虛線
  if (m1 > m0) {{
    ctx.save();
    ctx.strokeStyle = "#ca8a04";
    ctx.setLineDash([4, 3]);
    ctx.lineWidth = 1.25;
    for (const s of [m0, m1]) {{
      const x = xOf(s);
      ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, cssH); ctx.stroke();
    }}
    ctx.restore();
  }}

  // 依層級繪製各聲部音符矩形
  for (const name of PART_ORDER) {{
    const notes = data.parts[name];
    if (!notes) continue;
    ctx.fillStyle = PART_COLOR[name] || "#334155";
    ctx.globalAlpha = name === "HARM" ? 0.65 : 0.9;
    for (const [s, len, p] of notes) {{
      if (p < pMin || p > pMax) continue;
      const w = Math.max(1.5, xOf(len) - 0.8);
      ctx.fillRect(xOf(s), yOf(p), w, Math.max(2, noteH - 0.6));
    }}
  }}
  ctx.globalAlpha = 1.0;

  // 外框
  ctx.strokeStyle = "#cbd5e1";
  ctx.lineWidth = 1;
  ctx.strokeRect(0.5, 0.5, W - 1, cssH - 1);

  // 同步播放紅線
  if (playStep !== null && playStep >= 0 && playStep <= nSteps) {{
    const px = xOf(playStep);
    ctx.strokeStyle = "#ef4444";
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(px, 0); ctx.lineTo(px, cssH); ctx.stroke();
  }}
}}

// ---- 綁定音訊播放進度（requestAnimationFrame）與點擊跳轉 ----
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

// 視窗縮放時重新繪製以保持銳利度
window.addEventListener("resize", () => {{
  document.querySelectorAll("canvas.roll").forEach((canvas) => {{
    const data = ROLLS[Number(canvas.dataset.idx)];
    const audio = canvas.closest(".item").querySelector("audio");
    const stepSec = 60 / data.bpm / 4;
    const step = (!audio.paused || audio.currentTime > 0) ? (audio.currentTime / stepSec) : null;
    drawRoll(canvas, data, step);
  }});
}});
</script>"""

    path.write_text(f"""<!doctype html><html lang="zh-Hant"><meta charset="utf-8">
<meta name="viewport" content="width=device-width"><title>{html.escape(title)}</title>
<style>
body{{font-family:system-ui,-apple-system,sans-serif;max-width:920px;margin:2em auto;padding:0 1em;color:#0f172a}}
h2{{font-size:1.1em;margin:2.2em 0 .6em;padding-bottom:.25em;border-bottom:1px solid #e2e8f0}}
.legend{{display:flex;flex-wrap:wrap;gap:12px;align-items:center;font-size:.88em;margin:1em 0 1.2em;color:#334155}}
.legend i{{display:inline-block;width:11px;height:11px;border-radius:2px;margin-right:4px;vertical-align:-1px}}
.legend .mask-swatch{{background:rgba(250,204,21,.35);border:1px dashed #ca8a04}}
.legend .hint{{color:#64748b;font-size:.92em}}
.item{{margin:.75em 0 1.1em}}
.row{{display:flex;align-items:center;gap:12px;flex-wrap:wrap;margin-bottom:4px}}
.label{{min-width:190px;font-weight:500;font-size:.94em}}
audio{{height:32px;flex:1;min-width:220px;max-width:460px}}
canvas.roll{{display:block;width:100%;height:112px;border-radius:4px;cursor:pointer}}
</style>
<h1>{html.escape(title)}</h1><p>{html.escape(note)}</p>{legend_html}{"".join(rows)}
<script>addEventListener("play",e=>document.querySelectorAll("audio").forEach(a=>a!==e.target&&a.pause()),true)</script>
{roll_script}
</html>""", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoints", type=Path, nargs="+")
    p.add_argument("--conds", nargs="+", choices=list(CONDS), default=["none", "chord", "hum", "both"])
    p.add_argument("--n", type=int, default=4)
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--sigma", type=float, default=1.0, help="擬哼唱的退化強度")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--context", type=int, default=2, help="遮罩前後各播幾小節")
    p.add_argument("--bpm", type=float, default=90)
    p.add_argument("--data-root", type=Path, default=DATA_ROOT)
    p.add_argument("--out", type=Path, default=ROOT / "runs" / "listen_v3")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    models = []
    for path in args.checkpoints:
        model, ck = load_model(path, device)
        models.append((Path(path).name, model, ck))
    theta = models[0][2]["theta"]
    ds = POP909HumInfilling(args.split, root=args.data_root, theta=theta, sigma=args.sigma, seed=args.seed)
    picks = np.random.default_rng(args.seed).choice(len(ds), min(args.n, len(ds)), replace=False)
    args.out.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator(device).manual_seed(args.seed)
    clips = []
    for i in map(int, picks):
        sid, _, bar, (a, m) = ds.items[i]
        item = {k: v.to(device) for k, v in ds[i].items()}
        x, target, mask, chord, hum = (item[k][None] for k in ("x", "target", "mask", "chord", "hum"))
        lo, hi = max(0, a - args.context), min(ds.n_bars, a + m + args.context)
        span = slice(lo * STEPS_PER_BAR, hi * STEPS_PER_BAR)
        tgt = target[0].cpu().numpy()
        masked = tgt.copy()
        masked[mask[0].cpu().numpy()] = [REST, REST, NO_HARM, NO_VEL]
        versions = [("原曲", "original", tgt, True), ("挖空（輸入）", "masked", masked, False)]
        for name, model, _ in models:
            for cond in args.conds:
                c, h = CONDS[cond]
                flags = (torch.tensor([c], device=device), torch.tensor([h], device=device))
                out = infill(model, x, mask, chord, hum, *flags, args.temperature, gen)[0].cpu().numpy()
                label = f"{COND_NAMES[cond]}" + (f"（{name}）" if len(models) > 1 else "")
                versions.append((label, f"{name}_{cond}", out, c))

        sec = 60 / args.bpm * STEPS_PER_BAR / STEPS_PER_BEAT
        chord_slice = chord[0, lo:hi].cpu().numpy()
        key_text = format_key_summary(chord_slice)
        head = f"歌曲 {sid}（調性：{key_text}），補全 {(a - lo) * sec:.1f}–{(a + m - lo) * sec:.1f} 秒（{m} 小節，σ = {args.sigma:g}）"
        files = []
        base = f"{args.split}{sid}_bar{bar}"
        mel = tgt[mask[0].cpu().numpy(), MEL]
        ref = float(np.median(mel[mel < HOLD])) if (mel < HOLD).any() else 67.0
        feat = item["hum"][mask[0]].cpu().numpy()
        hum_part = [("HUM", [(s + a * STEPS_PER_BAR - lo * STEPS_PER_BAR, n, pch, v)
                             for s, n, pch, v in hum_notes(feat, ref)], 1.0)]
        n_steps = (hi - lo) * STEPS_PER_BAR
        # 遮罩區相對於試聽視窗起點 lo 的 16 分音符格數區間，用於 Piano Roll 高亮對齊
        mask_span = ((a - lo) * STEPS_PER_BAR, (a + m - lo) * STEPS_PER_BAR)
        # 取出試聽區間 [lo, hi) 內每小節的級數＋絕對和弦標籤，顯示於 Piano Roll 頂端
        bar_chords = [format_chord(int(cr[0]), int(cr[1]), int(cr[2]), int(cr[3])) for cr in chord_slice]
        write_midi(args.out / f"{base}_hum.mid", hum_part, args.bpm)
        write_wav(args.out / f"{base}_hum.wav", render(hum_part, args.bpm, n_steps))
        files.append(("擬哼唱 h̃（參考，放在原曲旋律的音域）", f"{base}_hum",
                      roll_data(hum_part, n_steps, mask_span, args.bpm, bar_chords, chord_used=False)))
        for label, key, seq, chord_used in versions:
            parts = parts_of(seq[span])
            write_midi(args.out / f"{base}_{key}.mid", parts, args.bpm)
            write_wav(args.out / f"{base}_{key}.wav", render(parts, args.bpm, n_steps))
            files.append((label, f"{base}_{key}",
                          roll_data(parts, n_steps, mask_span, args.bpm, bar_chords, chord_used=chord_used)))
        clips.append((head, files))
        print(head)
    write_page(args.out / "index.html", clips,
               note="每段只有遮罩區不同。哼唱只提供旋律走向，調性由前後文決定；和聲聲部以密集排列彈出音級集合。")
    print(f"用瀏覽器打開 {args.out / 'index.html'}")


if __name__ == "__main__":
    main()
