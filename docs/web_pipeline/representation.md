# 表示法與 tokenizer 規格

更新：2026-12-19。兩個 tokenizer、雙向模型、optimizer／CE、正確前綴訓練、哼唱模擬與 MIDI-only merger／validator 已實作。
保留 PR 四 stream baseline 與多軌 piano roll；REMI 暫不納入。

參考：[PR #1](https://github.com/allenCHIUtw/DLMusic_Final_project/pull/1)，固定 commit
`20cac7311fbb3d6362c22ff82b494245bc86b71c`。
程式：`hum2edit/adapters/tokenizer.py`；完整改動歷史見 [pr_differences.md](pr_differences.md)。

## 共用規則

- 每 quarter-note beat 4 格；起音／結束以 nearest、ties-to-even 量化。
- 音長至少一格，offset 不超出區間；起音量化到區間尾端外則移除並計數。
  最短音延長是明確取捨，不能宣稱所有 offset 誤差都小於半格。
- MIDI pitch 0–127；力度 `clip((round(v)-1)//16, 0, 7)`，解碼中心 `16*bin+8`。
- `MusicContext.window_start/end` 明確提供完整可見視窗範圍，不從 target 或有音符的位置推導長度。
- A、B、C 分開處理；tokenizer 初始 B 全 MASK。engine 訓練時在獨立副本只揭露正確前 k 格並監督下一格；當前／未來 labels 不作輸入。推論只填回模型預測，generate 不接 labels。
- 來自裁切的持續音依 `NoteTie` 編碼為 HOLD／SUSTAIN，不能冒充新起音。
- PAD 不等於 REST／OFF。有效時間、B 位置與 loss eligibility 是三種不同 mask。
- 和弦預設 none；可選 `pcset` 逐格音級集合條件，詳見 [和弦條件](chord_condition.md)。abs/rel 仍明確拒絕，不靜默忽略。
- labels 與 inputs 的 ndarray 各自配置；label-side diagnostics 不放進 condition。

## PR 四 stream：grid16-four-stream-v2

ModelSpec：`grid16-four-stream-v2 / masked-prediction / v3-ah-bidirectional`。
設定：`configs/pipeline.json`；詞表：`configs/vocabularies/grid16-four-stream-v2.json`。

| Stream | 內容 | 輸出類別數 | MASK | PAD | 輸入類別數 |
|---|---|---:|---:|---:|---:|
| melody | MELODY 單音；0–127 起音、128 HOLD、129 REST | 130 | 130 | 131 | 132 |
| bass | BRIDGE＋PIANO 中 <55 的起音，每格最低音；HOLD／REST 同上 | 130 | 130 | 131 | 132 |
| harmony | 未選為該格 bass 的伴奏起音音級集合，12-bit；0 表示無起音 | 4096 | 4096 | 4097 | 4098 |
| velocity | 該格所有真正起音平均力度，8 bins；8 表示無起音 | 9 | 9 | 10 | 11 |

melody 每格同時起音取最高；bass 取最低；後續起音截斷前音，不恢復前音。
真實起音與裁切帶入音落在同格時，真實起音優先，避免把重奏錯編為 HOLD。
和聲不保存八度、逐音時長與逐音力度；沿 PR 解碼為 G3–F#4 密集排列，
到下一個和聲起音或 8 格為止。不得宣稱無損多音 round-trip。

B 解碼輸出 synthetic MELODY／BASS／HARM，track/channel 分別 0/1/2，
本版 merger 以明確路由將新 BASS→BRIDGE、HARM→PIANO、MELODY→MELODY（可配置伴奏路由）；incoming tie 優先保持原可見音的 track/channel。這不是恢復原始聲部分配。
開頭 HOLD 的 pitch／velocity 只能取可見 A 的跨界音；沒有可用音則拒絕孤立 HOLD。
尾端 tie 只在生成音高與可見 C 對應聲部的持續音相符時標記，和聲沒有延音編碼。

相對原 PR 新增獨立 PAD 與邊界語意，因此提升 v2，拒絕舊 v1 ModelSpec。
無 tie／PAD 的編碼核心另與固定 PR 原函式比對 101 組通過；不代表完整原 checkpoint 相容。
embedding 增加 PAD row；四個輸出類別數未變。舊權重仍需逐項核對，未提供自動載入。

## 多軌 piano roll：grid16-multitrack-state-v1

ModelSpec：`grid16-multitrack-state-v1 / masked-prediction / grid16-roll-bidirectional`。
設定：`configs/pipeline_roll.json`；詞表：`configs/vocabularies/grid16-multitrack-state-v1.json`。

Music 陣列 `(T, 3, 128, 2)`：時間、MELODY／BRIDGE／PIANO、pitch、state／velocity。

| 欄位 | 語意 | MASK | PAD | 輸入類別數 | 預測類別數 |
|---|---|---:|---:|---:|---:|
| state | 0 OFF、1 ONSET、2 SUSTAIN | 3 | 4 | 5 | 3 |
| velocity | 0–7 起音力度、8 NO_VEL | 9 | 10 | 11 | 8（只在 ONSET） |

NO_VEL 是非起音位置的衍生值，不要求力度 head 學會在沒有監督的 OFF／SUSTAIN 預測它。
未來生成器必須先依 state 設定 NO_VEL；解碼器拒絕 OFF/SUSTAIN 有力度或 ONSET 無力度。

### 同音重疊與碰撞

1. 各 role/pitch 分別處理；不同音高可獨立持續。
2. 同音高的新起音截斷前音，舊音不在新音結束後恢復；記錄 `same_pitch_truncations`。
3. 同一格的同音高只能保留一個：選實際較晚起音，其次較大力度，再其次較長時值；
   記錄 `same_cell_onset_collisions`。因此不能對重疊／同格多起音宣稱無損。
4. 同角色不同 channel 不在此表示法合併，明確拒絕；此版沒有 channel 軸。

保留原 role/track。解碼 channel 優先取可見 A/C 該角色唯一 channel，
沒有可見音符時 fallback 為角色順序 0/1/2；最終 program/channel 保護仍屬 merger，不能只靠 tokenizer 保證。
B 開頭 SUSTAIN 從可見 A 對應 pitch 延續，繼承力度；沒有對應音拒絕。
B 結尾與可見 C 相符時仍標記 tie_out；目前寬鬆 merger 不使用它補回原 C 尾音，B′ key-down 以缺口終點結束，原始 CC64 可讓其直接延音進 C。

## 輸入、標籤與 batch 契約

`GridTokenizer.encode(context, humming, spec)` 回傳 `Encoded(GridInputs, valid_mask, spec)`：

- music：PR `(T,4)`，roll `(T,3,128,2)`。
- humming：`(T,3)`，相對 voiced 音高中位數的 semitone pitch、voiced、onset，只在 B 有值。
  目前從傳入的 Melody 編碼，不等於已實作參數化模擬或連續 cents F0。
  同格哼唱衝突取最高音，後續起音結束前音，不在音尾恢復舊音。
- valid_mask／target_mask：各 `(T,)`，前者是非 PAD，後者只標 B。
- layout：可見視窗／缺口範圍、角色、channel 與可見邊界音，沒有原始 B labels。

`encode_training` 回傳 `TrainingTokens`，condition 與 labels／supervision_mask／metric_mask 分開。
labels 在非 B 為 PAD；PR 對 B 四欄監督，roll 對 B 所有 state 監督，力度只在 ONSET 監督。
loss 必須先依 supervision_mask 選值，或使用各欄的正確 ignore_index，不能拿 PAD 當輸出類別算 CE。

HumTrans 全部 optimizer supervision 為 false；只保留 melody state／pitch 類指標，
不存在的伴奏與力度 labels 為 PAD。缺少角色在 context 視為未知 MASK，不能當作 REST／OFF 負標籤。

`collate_training(tuple[TrainingTokens,...])` 支援不同 T，回傳 `TrainingTensorBatch`；
condition 是 `GridBatchInputs`，只含 inputs／時間 masks／layouts，labels 仍在外層。
同 batch 不混兩種 ModelSpec。這是 NumPy tensor 契約；tensors.py 轉為獨立 torch condition／labels。
正式訓練維持全 B MASK、監督所有有效 B frame；teacher_prefix 僅用於額外診斷。

## 真實資料診斷

```bash
backend/.venv/bin/python tools/inspect_tokenizers.py
backend/.venv/bin/python tools/inspect_tokenizers.py \
  --samples 1104 --out artifacts/tokenizers_validation
```

固定 validation split 全 1,104 視窗，共 71,256 個原始 target 音符；
其中 163 個起音量化到區間外，量化 reference 共 71,093 音。
兩版均無解碼失敗；每筆另測固定哼唱條件下改變乾淨 B 不會改變模型輸入。

| | PR baseline | Piano roll |
|---|---:|---:|
| 解碼音符數 | 65,448 | 70,956 |
| 音高＋起音＋offset 精確匹配 | 32,890 | 70,862 |
| 精確 note F1 | 48.176% | 99.771% |
| 匹配音符的力度 MAE | 7.642 | 4.045 |

F1 以量化後的原始 B、在 roll 重疊正規化之前作 reference，採 multiset matching，忽略 role／channel／velocity。
兩版匹配音符不同，因此力度 MAE 的分母也不同。視窗有重疊，這不是獨立歌曲統計。
各視窗 B labels 的統計：roll 記錄 94 次截斷、137 次同格碰撞；PR 記錄 1,453 次單音聲部同格起音衝突。
以上使用乾淨旋律作明確 oracle condition，並把 labels 填回 B 只測 codec；沒有模型推論、optimizer 或生成品質成績。

完整數據、詞表與逐筆診斷在 `artifacts/tokenizers_validation/report.json`，
另有第一筆 reference／兩版解碼 MIDI 與 ndarray snapshots。
這些 MIDI 是固定 120 BPM 的局部診斷，不是帶原曲 metadata 的完整編輯結果。

完整 Python 測試：`backend/.venv/bin/python -m pytest -q`，90 passed。
安裝 concrete factory 依賴可用 `python -m pip install -e '.[midi,tokenizer]'`；dry-run 與 domain 不匯入這些套件。
