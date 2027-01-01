# Hum2Edit 前端介面（`frontend/`）

基於 **React 19 + TypeScript + Vite 6** 實作的瀏覽器端 MIDI 局部編輯介面，整合 FluidSynth 即時音色合成、互動式 Piano Roll、逐拍自動和弦編輯軌、節拍器倒數錄音與固定長度波形裁切。

## 主要功能

| 功能模組 | 對應檔案 | 說明 |
|---|---|---|
| 主流程狀態機 | `src/App.tsx` | 匯入 MIDI → 選取與哼唱／錄音 → A/B 比較與匯出（含 `revision` 防競態） |
| 瀏覽器端音訊合成 | `src/player.js` | `js-synthesizer` + FluidSynth 2.4.6 + GeneralUser GS 2.0.3（AudioWorklet，首次播放載入約 31 MB） |
| Canvas Piano Roll | `src/PianoRoll.tsx` | 依 `MELODY`/`BRIDGE`/`PIANO` 角色著色、小節標尺拖曳選區、雙版本同步捲動 |
| 可編輯和弦軌 | `src/ChordTrack.tsx`、`src/chordAnalyzer.ts` | Krumhansl–Schmuckler 調性估計與逐拍和弦分析，支援雙擊手動修改（`maj`/`min`/`N`）與調性切換 |
| 節拍器倒數錄音 | `src/metronome.ts`、`src/visualBeat.ts` | 跟隨原曲速度／拍號倒數 4 拍，並關閉瀏覽器 AEC/NS/AGC 避免耳機錄音正拍被壓低 |
| SVG 波形裁切 | `src/AudioTrim.tsx`、`src/audioTrim.ts` | 鎖定選取小節精確秒數、尾端不足自動補靜音（上限 60 s / 25 MB）、可試聽與下載 WAV |
| 時間對齊與角色標註 | `src/hummingTiming.ts`、`src/midiRoles.ts` | 自動補齊 1–3 軌角色、投影至原曲速度、16 分音符量化（ties-to-even） |
| API 服務層 | `src/services/` | `mock` / `remote` 可切換，支援 `/api/humming/transcribe`、`/api/generate`、`/api/pipeline/status` |

## 安裝與啟動

```bash
cd frontend
npm ci
```

- **連接整合後端（port `8010`，強制 `remote` 模式）**：
  ```bash
  npm run dev -- --config vite.temp-v5a3.config.ts --host 127.0.0.1 --port 5173 --strictPort
  ```
- **連接原版轉譜後端（port `8000`）**：
  ```bash
  npm run dev
  ```
- **純前端展示（不需後端與模型權重）**：
  ```bash
  VITE_HUMTRANS_MODE=mock VITE_GENERATION_MODE=mock npm run dev
  ```

> Windows 上 `src/App.tsx` 與 `src/AudioTrim.test.tsx` 已保留 `.tsx` 副檔名匯入，避免與 `src/audioTrim.ts` 發生大小寫衝突。

## 測試與建置

```bash
npm test      # Vitest 單元測試
npm run build # TypeScript 檢查與 Vite 打包
```
