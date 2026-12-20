# 組員擴充開發指南（Extending Guide）

如果組內要基於學長的 `v3` / `v3.5` / `v3_AH` 基準線繼續往上改良（例如對齊原本圖一提案、改善已知問題或新增功能），建議依下表切入對應模組。

---

## 1. 替換或升級哼唱前端（對齊圖一的 Dynamic HumTrans / RMVPE）

- **目前介面**：模型並不直接吃音訊，只吃 `(T, 3)` 的張量特徵：
  - `hum[:, :, 0]`：相對音高（該段有聲格扣除中位數後的連續 MIDI 差值）
  - `hum[:, :, 1]`：有聲旗標 (`0.0` or `1.0`)
  - `hum[:, :, 2]`：起音旗標 (`0.0` or `1.0`)
- **修改切入點**：
  - `dataloader/humtrans_v3.py` 中的 `extract_f0()` 與 `hum_grid()`：
    - 若要加入 **RMVPE**，可在 `extract_f0()` 新增 `elif method == "rmvpe":` 分支並輸出相同格式 dict（`f0`, `voiced_prob`, `hop`, `onsets`）。
    - 若要接入 **Dynamic HumTrans**（直接輸出音符事件再對齊 16 分格），可跳過 `quantize_f0`，將解碼後的音符直接轉成 `(pitch, onset)` 後餵入 `dataloader/hum_degrade_v3.py:hum_features()`。
  - 若要支援 **無 MIDI tempo 的自由哼唱推論**：需實作拍點估計或動態時間校準（DTW）來取代 `humtrans_v3.py:midi_grid()` 提供的 `edges`，即可讓 `demo_v3.py` / 推論端接受使用者自行錄製的任意哼唱 WAV。

---

## 2. 修正 H2 相對和弦編碼問題（`rel` 泛化反而不如 `abs`）

- **問題根因**：`models/common_layers.py:ChordEncoder` 在 `cond="rel"` 時只編碼 `(degree, quality, mode)`，沒有把 `tonic` 告訴模型；但輸出詞彙卻是絕對音高。在沒看過的調上，模型必須靠前後文自己猜主音，猜錯時表現甚至比 `abs` 更差。
- **修改切入點**：
  - **方案 A（最小改動）**：在 `models/common_layers.py:ChordEncoder` 中，替 `rel` 模式加上額外的主音 `tonic` embedding（或僅在遮罩前/後文提供調性提示），觀察是否能維持移調結構又避免主音迷失。
  - **方案 B（相對音高輸出）**：將 `POPloader_v3.py` 與 `hum_chord_transformer_v3.py` 的輸出音高改為相對於調性主音的音程，推論時再加回主音（改動較大，會改變 vocab 與 `style_loss_v3.py`）。

---

## 3. 改善訓練與推論不一致性（Decoding & Scheduled Sampling）

- **問題根因**：訓練時（`train_v3.py` / `train_v35.py`）遮罩區全部填入 `MASK_ID`，一次平行預測所有格點；但生成時（`src/generate_v3.py:infill`）採由左到右逐格自回歸抽樣。
- **修改切入點**：
  - **MaskGIT / 信心度迭代解碼**：在 `src/generate_v3.py:infill()` 改為多輪迭代式解碼（每輪依模型 softmax 信心度或熵值保留 Top-K 高信心格點，其餘重新遮罩繼續補全），直接保留雙向訓練優勢。
  - **隨機部分遮罩訓練（Variable Mask Ratio）**：在 `POPloader_v3.py` 或訓練迴圈中，於遮罩區內隨機保留部分已知格點（類似 MaskGIT 訓練），讓模型更適應「部分已填補」的中間狀態。

---

## 4. 擴充多軌伴奏與和聲表現力

- **目前限制**：
  - `BASS_MAX=55` 硬性切割低音，且 `augment_v35.py` 向上移調時會產生與驗證集分布不一致的高音 bass。
  - `harm` 僅為 12-bit 音級集合，不含八度與音色指派（`generate_v3.py:harm_notes` 一律塞在 `G3–F#4` 密集排列）。
- **修改切入點**：
  - 調整移調範圍（例如 `--transpose -5 2` 減少 bass 越界）或檢視 `augment_v35.py` 中 `token` vs `retok` 實驗結果。
  - 改善 `src/generate_v3.py:harm_notes()` 的聲部導音（voice leading）後處理，讓密集排列能依前一拍和弦位置平滑移動八度，不需重新訓練模型即可顯著提升聽感。
