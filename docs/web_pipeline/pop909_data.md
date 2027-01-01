# POP909 資料層與 A/B/C 視窗

## 下載與執行

從 repository root 使用既有虛擬環境：

```bash
backend/.venv/bin/python tools/download_pop909.py
backend/.venv/bin/python -m hum2edit prepare \
  --factory hum2edit.adapters.factory:build_runtime \
  --output runs/modular/splits.json
backend/.venv/bin/python tools/inspect_pop909.py
```

下載來源是 [POP909 官方資料集](https://github.com/music-x-lab/POP909-Dataset)，固定 commit
`d83e6edba6872a704f5d3b8b32f5cb540088dae6` 的 `POP909.zip`。
SHA-256：`32cedcc22585eff9c090791941a0c4e5e6372daa2a11f7b04bd038f941ac32c6`。
工具驗證壓縮檔 CRC、路徑與 909 首 canonical MIDI；不覆蓋既有資料目錄。
下載的資料、授權與下載 receipt 在 `data/POP909`，archive 在 `data/downloads`；資料已被 Git ignore。
重跑會重用完整下載；prepare 仍會檢查當前內容，receipt 不能代替完整性驗證。

## 實作與契約

- `hum2edit/adapters/datasets.py`：`Pop909DataModule`／`load_song`。
- `hum2edit/adapters/context.py`：`BeatContextBuilder`／`TrackMelodyExtractor`。
- `hum2edit/adapters/factory.py:build_runtime`：注入真實資料、MIDI、context、melody adapters。
- `DataModule.batches` 回傳 `Batch(tuple[TrainingExample, ...], weight)`；不產生 tokens。
- 保留 MELODY／BRIDGE／PIANO 原始軌道 ID 與明確 `TrackRole`。MELODY 不在這一步強制單音化。
- 原始 MIDI 座標與 snapshot 由 MidiIO 保存；訓練座標藉 beat_midi.txt 做分段線性映射。
  標註第 i 拍對應 score beat i。這不是從 MIDI time_signature 推導的小節。
  例如 001 的原 MIDI 標示 2/4，標註的 downbeat 間距卻為 4 拍；兩者不混用。
- 主要 downbeat 間距不是 4 的歌曲排除；保留歌曲內部只取完整連續四拍段落，不跨不規則段取視窗。
- 訓練 score view 沒有 `source_data`，避免把標註拍點誤用為原始 PPQ 座標寫回。
  原始 MIDI 檔案未修改；需保存 metadata 或完整編輯時應重新用 MidiIO 讀取原始檔。
- 標註範圍以外的音符只在訓練 view 裁切／排除，逐歌記錄數量；880 首合計裁切 3,296 音、排除 5,009 音。
  這不是修改或修復原始檔。

## 固定索引與 split

`data/pop909_manifest_v3.json` 是完整索引，保存逐檔 SHA-256、群組、排除原因、角色前處理結果與採樣需要的資料。
`configs/pop909_splits_v1.json` 是可版本控管的小型固定 group→split 清單，綁定資料指紋與前處理版本。
`configs/pipeline.json` 明確引用它；相對 manifest 路徑由 CLI 依設定檔目錄解析。

先建立群組，再切 split，最後取樣視窗：

1. 同資料夾的原曲與 versions 為同群組；目前只用 canonical MIDI 產生視窗。
2. 跨資料夾若有相同 canonical/version MIDI SHA-256，或相同的量化相對旋律指紋，合併群組。
   指紋包含相對音高、起音及時長，消除整段起始位移及整段移調；是保守的精確指紋比對，不是任意近似旋律辨識。
3. 以獨立 `split_seed=0` 產生初始群組分配，再由固定清單鎖定。訓練 seed 不改變 split。
4. 新增、刪除或修改任何納入指紋的來源檔會拒絕舊 manifest／固定清單；需明確建立新版本，不自動重洗歌曲。

目前 `017`、`018` 的相對旋律指紋相同，MIDI 檔案 bytes 不相同；兩者在同個 train group。
880 首共有 879 群組，因此 split 與 PR 原本逐歌曲的 704/88/88 不相同：

| | Train | Validation | Test |
|---|---:|---:|---:|
| 歌曲 | 706 | 87 | 87 |
| 群組 | 705 | 87 | 87 |
| 可用 16 小節視窗 | 9,186 | 1,104 | 1,130 |

29 首的排除原因均為主要標註小節間距 6 拍；詳細清單在 manifest 與 `runs/modular/data_summary.json`。
這是資料結構驗證，沒有模型選擇或測試集音樂品質調參。

## 視窗與邊界

預設 `window_bars=16`、`hop=4`、`mask_bars=[2,4]`、`batch_size=8`，B 前後至少各一小節，且 B 至少一個旋律起音。
Train 的順序與缺口依 training seed／epoch／window ID 決定；validation/test 依 split_seed 與 window ID 固定。

- context.before／after：絕對 score beats，只保留可見音符部分，不持有原始完整 MIDI 或隱藏 labels。
- target：相對 B 起點的乾淨音符片段，只供訓練標籤與建立模擬哼唱。
- `NoteTie` 記錄跨界音符的 pitch／track／channel，不攜帶隱藏起音或結束時間。
- context 的 `ties_before/after` 表示 A/B、B/C 接縫；`window_ties_in/out` 表示整個視窗兩端。
- target／melody 的 `ties_in/out` 區分「切段帶入的持續音」與「區間內真正起音」。
- C 的可見發聲片段可以來自 B 起音的長音，但只保留 C 內部分；這不等於把 B 原起音／時長當作條件。
- `TrainingExample.sample_id/song_id/group_id` 供追蹤；DiagramBatchBuilder 對已識別樣本依 sample_id 產生擾動 seed，避免 batch size 改變條件。

## 真實資料解析政策與待辦

嚴格 MidiIO 會拒絕同軌同 channel/pitch 重疊；真實 POP909 中此情況很常見，嚴格掃描只有 121/909 首可讀。
本資料 factory 明確使用 `note_overlap="fifo", global_conflicts="last"`：

- FIFO 只在同 track/channel/pitch 內配對，保留原事件；是明訂假設，不能宣稱找回唯一正確演奏。
- 同 tick 衝突全域 tempo／meter 使用最後的 track/event 宣告，保留所有原始事件與 diagnostics。
- 880 首納入歌曲記錄 7,205 次重疊配對、80 次拍號衝突、5 次 tempo 衝突。
- 通用 `MidoMidiIO()` 的預設仍拒絕；未知 note-on/off、零長音等其他錯誤仍拒絕並記錄排除原因。

和弦條件仍為 none；chord_midi.txt／key_audio.txt 目前只做指紋追蹤，不讀為模型條件，也不假設 audio 與 MIDI 標註時間一致。

資料層之後已新增兩種正式 tokenizer，詳見 [representation.md](representation.md)。
哼唱模擬、模型、MIDI merger 與完整發聲狀態驗證仍未完成。
同軌同音高重疊保留在 raw note samples；兩種 tokenizer 已分別明訂表示／正規化政策；原始資料層仍不正規化這些音符。
本批只標記延音狀態，不表示生成後 B/C 接縫已解決。

## 驗證與範例

- Python 測試 67 項通過。
- 909 首完成載入／篩選，真實 CLI prepare 產生固定 splits、索引與視窗摘要。
- 各 split 抽 32 筆，共 96 筆真實樣本檢查 A/C、target 邊界與和弦關閉。
- 009 原始 MIDI 讀寫後，所有事件 payload、tick、軌內順序與音符相同。
- Validation 樣本重跑，epoch／training seed 改變仍得到相同資料。

`artifacts/pop909_data/` 保存真實 validation 範例的 original window、masked window、B target、
完整 source round-trip 與 sample.json。視窗預覽採固定 120 BPM，原始 tempo 只在 source_roundtrip.mid 保留。
單獨播放裁切片段會重新起音；跨界 tie 資訊保存在 JSON，不把這種診斷輸出當作最終局部編輯合併。

## POP909-CL 獨立 DataModule

`hum2edit.adapters.datasets_cl.Pop909CLDataModule` 提供相同的
`prepare`／`examples`／`batches` 介面；現有 factory 與訓練設定仍使用原版。
資料根目錄必須直接包含 `metadata.csv` 與 `001.mid` 等檔案，即上游的
[`POP909_processed/`](https://github.com/AndyWeasley2004/POP909-CL-Dataset)。
本次沒有新增下載器或切換既有訓練設定。

```python
from pathlib import Path
from hum2edit.adapters.datasets_cl import Pop909CLDataModule
from hum2edit.domain import TrainingConfig

config = TrainingConfig(
    data_root=Path('data/POP909_CL/POP909_processed'),
    output_dir=Path('runs/cl_data_check'),
    adapter_options={'window_bars': 16, 'mask_bars': [2, 4], 'hop': 4},
)
data = Pop909CLDataModule()
splits = data.prepare(config)
batch = next(data.batches('train', epoch=0, seed=0))
```

政策：

- 直接使用修正後 MIDI 的四分音符座標與拍號；不讀原版 beat_midi.txt，
  不再套用 metadata 的 total_shift_ticks（二次平移會造成錯位）。
- 只採完整、連續 4/4 小節；不跨其他拍號或中途換拍產生的不足四拍小節取樣。
  第一小節保留弱起前的空拍，曲尾不足完整小節的部分不取視窗。
- 只載入 MELODY／BRIDGE／PIANO 作為 score；CHORDS 可存在但其音符不進入
  context／target，training view 不攜帶原始 MIDI snapshot 或和弦標籤。
  和弦與調性條件預設關閉；可用 `adapter_options.chords.enabled=true` 明確啟用
  CHORDS 的逐 16 分格音級集合條件，調性仍不使用。詳見 [和弦條件實驗](chord_condition.md)。
- `status=missing`、帶非空 `flags`、缺檔、MIDI 與 metadata 初始拍號／PPQ
  不符的曲目排除並記錄；metadata 欄位錯誤、重複 ID、未列入 metadata 的 MIDI
  則拒絕整次 prepare。MIDI 仍採現有 FIFO／last 解析政策並記錄 diagnostics。
- CL metadata 與逐曲 MIDI 都納入資料指紋；使用獨立
  `pop909_cl_manifest_v1.json`、版本 `pop909-cl-notes-v1` 與 `pop909-cl:` sample ID。
  `TrainingExample.source` 保持 `pop909`，相容既有 augmentation 與 supervision。
- 未提供 CL split ledger 時，沿用群組去重後的 seeded split。
  **這不會自動保留原版 split**；正式比較實驗前必須另外建立、審核 CL ledger。
  舊版 `pop909_splits_v1.json` 會因版本不符被拒絕，不能直接套用。

`tests/test_pop909_cl_data.py` 驗證軌道隔離、metadata／缺檔排除、PPQ、弱起、
換拍、CHORDS 尾端不延長 score 視窗、評估可重現性及資料變更的索引失效。
