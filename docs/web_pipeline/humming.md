# MIDI 增強與參數化哼唱

已完成階段 3 的真實前處理；模型、loss、optimizer、checkpoint 尚未實作。
兩種表示法共用以下流程：

```text
POP909 raw TrainingExample
  → TRAIN 才同步增強 A/B/C、ties、預留 chord root/tonic
  → 抽取 MELODY
  → 共用 16 分格單音旋律（同格最高音；新起音優先於繼承延音）
  → PR 參數化噪聲 → 連續 HummingCondition
  → 相對音高／voiced／onset → 各自 music tokenizer → collate
```

四 stream 預設使用 `mode: token`：在原始音高分配 melody/bass/harmony，然後移調 pitch token 與 harmony 音級集合，保留聲部。
哼唱仍由實際移調後的旋律產生，力度沿用共同 raw-note 縮放政策。
ROLL 使用原本固定的 MELODY/BRIDGE/PIANO 音軌；整體移調不重新分配音軌。
`mode: retok` 可明確選回移調原始音符後重編碼，但不是正式預設。
詳細比較見 [pr_differences.md](pr_differences.md)。

## 設定

`configs/pipeline.json` 與 `pipeline_roll.json` 的 `training.adapter_options`：

```json
{
  "evaluation_seed": 0,
  "augmentation": {
    "mode": "token",
    "enabled": true,
    "transpose": [-5, 6],
    "velocity_scale": [0.8, 1.2],
    "track_dropout": {"bridge": 0.1, "piano": 0.1, "both": 0.1}
  },
  "humming": {
    "enabled": true,
    "fit_path": null,
    "train_sigma": [0.0, 2.0],
    "evaluation_sigma": 1.0
  }
}
```

`transpose` 是含兩端的整數區間；從所有 A/B/C 音符和邊界 ties 均合法的移調量中均勻抽樣。
沒有合法移調時明確報錯，不裁音高或刪掉音符。力度逐音乘相同係數，四捨五入並限制至 1..127。
`track_dropout` 每個 TRAIN 樣本只抽一次互斥情況：10% 清空 BRIDGE、10% 清空 PIANO、10% 兩者一起清空，其餘 70% 保留。
清空範圍包含 A/C 上下文、B 的監督答案，以及所有邊界 ties；三個角色槽保留，MELODY 不刪除。
空軌在 B 仍參與 loss，教模型維持休止，而不是忽略該軌的監督。抽樣使用獨立且可重現的子 seed。
ROLL 保留原始角色；PR 會將剩餘伴奏編碼為 bass/harmony，不能保證解碼後仍維持原始 BRIDGE/PIANO 分配。
三個機率必須介於 0..1 且總和 <=1；省略或全設為 0 可停用，`augmentation.enabled: false` 也會停用。
正式 `pipeline.json`、`pipeline_roll.json`、`pipeline_roll_bs32.json` 已啟用；easy/smoke 與既有 resume 設定保留。
更改增強政策後應使用新的訓練輸出目錄開始訓練；舊 checkpoint 的嚴格續訓檢查會拒絕不一致的設定。

validation/test 不做 MIDI 增強。augmentation 與 humming 可獨立停用；停用 humming 使用無噪聲旋律條件。
和弦維持 `none`；增強已支援未來明確提供的 root／tonic 移調，但 tokenizer 尚不接受啟用和弦。

`fit_path: null` 使用以下 PR 預設 θ，來源標記 **preset-unfitted**，不代表已用 HumTrans 校準：

| 參數 | 預設 | 意義 |
|---|---:|---|
| transpose | 6 | 哼唱整段移調 [-6, 5] 半音，不乘 σ |
| tune | 0.25 | 全段微調標準差，半音 |
| compress | 0.10 | 音程壓縮係數 |
| octave | 0.03 | 單音八度錯誤機率 |
| note | 0.30 | 單音音高誤差標準差，半音 |
| drift | 0.40 | 平滑音高漂移 RMS，半音 |
| drift_steps | 32 | 漂移時間尺度，格，不乘 σ |
| within | 0.15 | 逐格音高擾動標準差，半音 |
| jitter | 0.25 | 嘗試起音前後一格移動的機率 |
| drop | 0.08 | 漏音機率 |
| split | 0.08 | 拆音機率 |
| unvoiced | 0.05 | 逐格追蹤失敗機率 |
| gap | 0.30 | 音尾換氣機率 |
| onset_miss | 0.10 | 漏偵測起音機率 |

σ 縮放除 transpose/drift_steps 以外的項目，機率限制至 0..1。
音程係數使用 `max(0, 1-compress*σ)`，避免大 σ 將旋律方向反轉。
全段移調與 tune 會被相對音高中位數正規化消除，不能把它們當成模型實際看到的輪廓噪聲。

TRAIN 每筆抽 σ∈U(0,2)；validation/test 固定 σ=1，是尚未校準的基準政策，不是 PR 擬合的 σ*。
評估使用獨立 `evaluation_seed`，不隨訓練 seed、epoch 或 batch 排列變動。
識別穩定的 sample_id 決定樣本亂數，增強、σ、噪聲採獨立子亂數序列；沒有 sample_id 時才退回 batch/index。

## 接入 fit.json

未來把 `humming.fit_path` 指向檔案，路徑相對於設定檔：

```json
{
  "theta": {
    "note": 0.28,
    "within": 0.12
  }
}
```

上例僅示範格式，數字不是擬合結果。接受 PR 擬合工具輸出的含 `theta` JSON，或直接參數 mapping；
缺少的 θ 使用預設值。未知參數、非有限值、負數、非法機率與非法整數參數會報錯。
明確宣告使用 VALID/TEST 擬合的檔案會拒絕；沒有 provenance 的舊 PR 檔仍可載入，標記 `external-theta`，不宣稱其擬合來源。
載入器不執行 fitting、不讀 HumTrans、不隱式採用檔案內的 `sigma_star`；需要時明確設定 `evaluation_sigma`。
擬合參數僅能使用 TRAIN；VALID 可校準評估 σ，TEST 不用於調整政策。

外部檔案 SHA256、來源、sample seed、σ 存放於 `TrainingTokens.humming_metadata`，不進入模型 inputs。
`inspect-batch` 同時輸出實際載入的完整 θ；後續 checkpoint 必須保存這份有效政策，不能只存可變檔案路徑。
`prepare()` 會把實際 TrainingConfig 傳到 batch builder，再設定數值 adapters，不是只有 JSON 欄位。

## 連續條件契約

`HummingCondition` 保存每格浮點 MIDI 音高或 None（無聲）、onset、duration 與來源資訊。
不限制模擬音高至 MIDI 0..127，不轉回整數 Note；真人 aligned Melody 的原接口仍可編碼。
模型只收到 `(T,3)` float32，相對 pitch／voiced／onset，B 外為零；無聲 pitch 特徵為零。
空旋律和全無聲結果會保留，不暗中重新抽樣；報告計數 `empty_humming_samples`。
HumTrans 評估條件仍繞過此模擬器，optimizer 禁止 HumTrans；真人誤差庫留待後續。

## 執行與驗收

```bash
backend/.venv/bin/python -m hum2edit inspect-batch \
  --factory hum2edit.adapters.factory:build_runtime \
  --split train --epoch 1 --batches 2 \
  --output artifacts/humming/train_pr.json

backend/.venv/bin/python -m hum2edit inspect-batch \
  --factory hum2edit.adapters.factory:build_runtime \
  --config configs/pipeline_roll.json \
  --output artifacts/humming/validation_roll.json

backend/.venv/bin/python tools/inspect_humming.py
backend/.venv/bin/python -m pytest -q
```

`tools/inspect_humming.py --pr-reference /path/to/original/hum_degrade_v3.py` 可另比對原 PR 數值。
此次 100 組 σ=0..2 測例逐格音高／起音完全相同；超出此範圍的壓縮保護與空旋律處理是刻意差異。
真實三個 split 各 32 筆，共 96 筆，兩版哼唱一致、特徵有限、固定條件下修改 labels 不改 inputs；
VALID/TEST 改訓練 seed／epoch／batch index 仍一致。檢查不調整 TEST 參數，也不評估模型品質。
完整 Python 測試 111 項通過，保留一項既有 Starlette 棄用警告。
