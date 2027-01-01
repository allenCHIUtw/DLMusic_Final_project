# POP909-CL 可選和弦條件

在 `training.adapter_options` 設定：

```json
"chords": {
  "enabled": true,
  "dropout": 0.15
}
```

省略或 `enabled=false` 使用既有無和弦訓練。`dropout` 是每筆樣本整段和弦被關閉的機率，範圍為 0～1；與 `optimization.hum_dropout` 獨立抽樣。
只支援 POP909-CL；時間粒度固定為每拍四格（4/4 的 16 分音符），不提供小節級簡化。

可直接使用 `configs/pipeline_16layers_easy_pop909_cl_chords.json`：沿用原 CL 的 16 層模型、split、augmentation 和訓練設定，開啟和弦，使用獨立輸出目錄，`resume=null`。

```bash
backend/.venv/bin/python -m hum2edit train \
  --factory hum2edit.adapters.factory:build_cl_runtime \
  --config configs/pipeline_16layers_easy_pop909_cl_chords.json
```

## 資料與移調

從 CL MIDI 的 CHORDS 軌建立絕對拍點區間，以同時發聲音符的 `pitch % 12` 建立 12 維 multi-hot（C 至 B）。保留小節內的和弦變化；八度、力度與重複音級不作為條件。對每格起始時間取 `[start,end)` 中有效的集合，僅在 B 供給條件。空白 CHORDS 區間視為未知，另有 availability mask；不把空白推定為已知無和弦。

CHORDS 不進 score context 音符或 target、不延長 score 視窗。資料集標註只有在此 config 開關啟用時，才經由明確的 `source=dataset_annotation` 變成訓練／評測條件。這代表評測假設使用者已提供 B 的和弦進行。

JointMidiAugmenter 使用與音符相同的 k，對和弦音級執行 `(pc+k)%12`，只移調一次。token augmentation 的回復原音高步驟只用於音樂聲部判定，不會回復或再次旋轉和弦；retok／roll 路徑亦支援同步移調。velocity augmentation、伴奏 track dropout 不改外部和弦條件。

現有 notes-only manifest 與 split ledger 繼續使用：score 音符、篩選、視窗與分組未改，CL MIDI 也已完整納入來源指紋。新增的和弦處理政策 `cl-pcset-grid16-gap-start-v1` 另存於 checkpoint 的 `effective_chords`，避免與舊條件政策混淆。

## 模型與前端

使用 `Linear(12,64) → GELU → Linear(64,model_dim)`，加到 B 的 MASK embedding 與位置編碼上，再進既有 Transformer。注入遮罩為 valid × B × available × chord_on，於 MLP 後套用，避免 bias 在關閉條件時漏入。

不增加輸出 head 或和弦 loss。`network.chord_condition` 由 `chords.enabled` 決定；不需要手動設定，若兩者矛盾會拒絕。

前端／API 推論預設沒有和弦條件。InferenceContextBuilder 不會把 source MIDI 的標註自動變成條件；即使載入和弦訓練的 checkpoint，沒有條件時和弦分支的貢獻也為零。不要求前端新增欄位。

和弦模型使用新的權重與 metadata，請從頭訓練；不能直接 resume 舊的無和弦 checkpoint。無和弦舊 checkpoint 的推論與 resume 保持相容。新 checkpoint 保存條件設定、處理政策及包含和弦 dropout 的 RNG 狀態。

## Validation 與 test

啟用和弦時，同一批樣本、相同 target 與生成 seed 分別執行兩次 sequential generation，哼唱均開啟：

| 指標 | 意義 |
|---|---|
| `chord_on_generated_note_f1` | 提供資料集和弦的整體 note F1 |
| `chord_off_generated_note_f1` | 整段和弦條件關閉的整體 note F1 |
| `chord_on_generated_melody_note_f1` | 有和弦的旋律 note F1 |
| `chord_off_generated_melody_note_f1` | 關閉和弦的旋律 note F1 |
| `chord_on_generated_accompaniment_note_f1` | 有和弦的伴奏 note F1 |
| `chord_off_generated_accompaniment_note_f1` | 關閉和弦的伴奏 note F1 |
| `chord_coverage` | B 中已知和弦格點比例，逐樣本平均 |

沿用目前 note F1：解碼完整 B 後，比對 pitch／量化 onset／offset 的多重集合，逐樣本計算後平均，不比較 velocity。它是生成音符 F1，不是和弦分類 F1。未加前綴的既有 `generated_*` 保留為有和弦結果的別名。

訓練中 validation 沿用 `validation.generation_samples`／`full_generation_every`：一般 epoch 的固定子集，兩種條件都測，名稱為 `subset_chord_on_generated_note_f1`／`subset_chord_off_generated_note_f1` 等；定期全量 epoch 則不帶 `subset_`。`history.json` 的 `validation_generation` 保存範圍、樣本數及子集 sample IDs。選用任一配對生成 F1 作 selection_metric 時，validation 每個 epoch 強制跑全量。

所有 validation 樣本均計算 `chord_on_loss`、`chord_off_loss`，`loss` 與 `all_mask_loss` 為兩者的算術平均，用於預設 checkpoint selection。未加前綴的各 stream loss 與 prefix_loss 仍是有和弦診斷。

獨立 CLI `evaluate` 對 validation／test 均跑完整設定評測集，不使用上述訓練中子集政策；若設定 `max_windows_per_split`，仍會遵守該限制。兩次生成約增加一倍生成成本，不增加訓練樣本數。

```bash
backend/.venv/bin/python -m hum2edit evaluate \
  --factory hum2edit.adapters.factory:build_cl_runtime \
  --config configs/pipeline_16layers_easy_pop909_cl_chords.json \
  --checkpoint runs/modular_16layers_easy_pop909_cl_chords/best.pt \
  --split test --output runs/modular_16layers_easy_pop909_cl_chords/test_metrics.json
```
