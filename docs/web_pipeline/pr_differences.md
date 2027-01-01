# 與原始 PR 的差異紀錄

本檔持續記錄實際改動；新增項目請附日期、原行為、新行為、原因、驗證與未完成事項。
規劃中的差異不得寫成已完成功能。既有紀錄應保留，政策變更時新增紀錄說明取代關係。

參考：[PR #1](https://github.com/allenCHIUtw/DLMusic_Final_project/pull/1)，
固定 commit `20cac7311fbb3d6362c22ff82b494245bc86b71c`。
主要對照 `dataloader/POPloader_v3.py`、`dataloader/pop_common.py`、`src/generate_v3.py`、`src/train_v35.py`。
這是實作差異紀錄，不是 PR 已有功能全部移植完成的宣告。

## 2026-12-20：L_style 原式檢查與可選訓練接線

- 檢查固定 PR commit 的 `style_loss_v3.py` 與 `train_v3.py`：以 64 種 token 組合精確枚舉，
  驗證 Gram 期望平方誤差與節奏能量期望；在這些檢查中未發現代數錯誤。
- 原式比較 `log(E[S])`，不是取樣 log 誤差的期望；使用因式分解輸出假設；Gram 不保留時間順序，
  已知 A/C 在 Gram 差值中抵消，因此不能宣稱它直接保證接縫平順。
- 四 stream 保留原起音音級查表、四階動差與變異項；原式顯式 DFT 改為依實際窗長分組的 rFFT，
  有效頻率與梯度已比對；沒有用共同 zero-padding FFT 改變頻率格點。
- 目前 labels 在 B 外為 PAD：新實作用可見 A/C 加 B labels 建立 loss-only 參考，先處理 PAD，
  window 與 valid_mask 相交。不修改模型輸入，不增加真人 optimizer supervision。
- ROLL 明確擴充為 MELODY／BRIDGE／PIANO 的 ONSET 音級集合；同 role 跨八度重複音級取 presence。
  用獨立 state-cell 的 Bernoulli 動差計算 Gram 期望與變異，經 16 種結果枚舉驗證；不能視為原 PR 三 stream 的相同特徵／尺度。
- 接上現行 full-mask 訓練，一次 forward 即可；部分 select 的 style 明確拒絕。
  `prefix_loss` 與 inspect_training 的 prefix probe 維持 CE-only，不用未預測的 B 答案冒充生成分布。
- 訓練沿用前 15% 關閉、15–40% 線性升至 style_weight 的排程；驗證使用固定最大權重，另回報 ce／style／Gram／spectrum／lambda。
  啟用時 metadata 記錄有效設定與公式／特徵版本，精確續訓已測試；disabled 時不建立特徵或執行 style。
- 原 presets 保持 style_weight=0；新增 `pipeline_style_pr.json`／`pipeline_style_roll.json`，使用獨立 `_style` 輸出目錄、最大權重 0.5，
  並以 `selection_metric: ce` 沿用原 PR 的 best 選取方式。權重沿用原 PR，尚未調優或證明生成品質改善。
- 驗證：全套 CPU 218 passed／2 CUDA skips；style 專項在 GPU 主機 25 passed（含兩種表示法 CUDA BF16 與 optimizer update）。
  真實 POP909、256 dim／8 層、batch2 的兩版接線與成本 probe 通過，沒有寫入正式模型 checkpoint 或啟動正式訓練。

完整檢查、公式與使用方式見 [L_style 說明](style_loss.md)；
測試與成本資料見 [驗證紀錄](../artifacts/style_loss_review/verification.json)。

## 2026-12-20：採用實驗中最佳 full_token 組

使用者選定整段遮罩監督＋保留聲部的token移調，取代以下歷史紀錄中的
correct-prefix-next-frame訓練與預設retok增強。

- PR與ROLL引擎均保持B全MASK，所有有效B frame一起算loss；不將正確前綴寫入訓練inputs。
- 主要VALID loss與best選取改為full-mask CE，prefix_loss僅作診斷。
- PR augmentation.mode預設token：原音高分配聲部，再移調melody/bass token及harmony音級bits。
  哼唱與力度維持實驗共用政策；跨門檻bass的可見延音身分亦保留。ROLL仍按原始音軌移調。
- 四組實驗使用的現式per-window CE平均仍保留，不同時改成原式token-micro平均。
  其他LR、排程、chord/style與真人資料政策未修改。
- 新checkpoint採`hum2edit-torch-full-mask-v1`與新training policy，記錄effective augmentation。
  舊prefix權重可推論，完整resume則拒絕跨訓練策略；不隱式變更optimizer／scheduler狀態。
- 所有訓練preset預設token模式並改用獨立`_fullmask_token`輸出目錄。
  ROLL resume preset對齊目前預設batch16並指向新目錄，舊執行程序不會自動變更。
- 驗證：166項CPU測試通過；真實POP909 PR／ROLL各2 epochs、4次CUDA更新通過；
  32個TRAIN視窗的模型輸入、labels、hum與選定實驗token組逐項一致；兩份正式best權重SHA256未改。

實驗數據見[四組實驗](../artifacts/supervision_augmentation_v1/summary.md)，
實作驗收見[verification.json](../artifacts/fullmask_token_migration/verification.json)。
本次未啟動正式80 epochs重訓，也未將小型實驗權重接到後端。

## 2026-12-18：兩種表示法的無模型診斷

狀態：實驗完成，尚未接正式 tokenizer／模型。

- 原 PR：固定 16 分格點四 stream；harmony 是起音音級集合，解碼使用固定音域與時長規則。
- 新增：多軌逐音高 OFF／ONSET／SUSTAIN piano roll 實驗，保留 MELODY／BRIDGE／PIANO 與逐音 8-bin 力度。
- baseline 的編碼與解碼規則維持 PR；為比較量化力度，試聽省略原 PR bass/harmony 的額外音量縮放。
- 原因：分辨表示法資訊損失與模型學習誤差。
- 驗證：15 音合成樣本，PR 精確音高／起訖時間匹配 9/15，piano roll 15/15；兩版都有力度量化誤差。
  當次與固定 PR 原函式比對 101 組通過。這不是 POP909 統計或模型品質。
- 程式與限制：`experiments/representation_roundtrip/README.md`。

## 2026-12-19：第一批共用 MIDI I/O 與和弦契約

狀態：已實作與測試；未接 POP909、ContextBuilder、tokenizer 或生成 API。

| 項目 | 原 PR | 本次行為與原因 |
|---|---|---|
| MIDI 座標 | 讀成秒，再藉 beat 標註轉格點 | `Note` 使用 quarter-note beats；保留 PPQ、tempo map，提供 beats↔seconds 轉換，通用 MIDI 層不依賴 POP909 |
| 音符配對 | track 內只以 pitch 管理 active notes | 每軌依 `(channel, pitch)` 配對，避免跨 channel 同音配錯 |
| 同音重疊與異常 | 同 pitch 以 FIFO 配對；未配對事件可能略過 | 同軌同 channel/pitch 重疊、缺失 note-on/off、零長音明確拒絕，避免猜測配對 |
| 原始資訊 | 音符清單不攜帶完整事件；demo 輸出重新合成固定 tempo MIDI | 不可變 `MidiSource` 保留各軌原始事件、tick、順序、軌名與 charset；不量化輸入 |
| 寫回 | demo 從 token 全段重建 | 未修改的音符保留原始 note-on/off（含 release velocity 與同 tick 順序）；只替換有改動的音符對，保留其他事件與尾端靜音 |
| 拍號 | 資料載入只保留連續 4/4 段 | 通用層由 time_signature 建 bar_edges；複拍子換算 quarter-note beats；小節中途變拍視為部分小節，不冒充完整小節 |
| 和弦 | 整份視窗的 root/quality/tonic/mode 張量直接回傳，再在 B 注入 | 原始 `MidiDocument.chord_annotations` 與 `MusicContext.chord_condition` 分開；條件預設 none，預留 abs/rel 與來源接口 |
| 套件依賴 | 資料載入與 torch／哼唱模擬耦合 | adapter 只依賴 mido；`pip install -e '.[midi]'`，domain 與 orchestration 不匯入 mido |

### 和弦接口政策

- `ChordSpan(start, end, root, quality, tonic, mode)`：絕對拍點區間、pitch class 根音、品質字串、可選調性。
- 無和弦為 `root=None, quality="N"`；未知 tonic/mode 為 None，不能默認 C 大調。
- `MidiDocument.chord_annotations` 只預留原始資料標註，不會自動轉成模型條件。
- `ChordCondition` 預設 `encoding="none", source="none", spans=()`。
- 未來啟用 abs/rel 時，來源先限定 `user` 或 `visible_context`；rel 需要明確 tonic 與 mode。
  來源欄位是契約，不能自行證明估計器沒有讀取 B；未來實作仍需洩漏測試。
- 本次沒有和弦讀取器、估計器、embedding、增強移調或 loss。日後實作必須同步移調 root/tonic，且不能由隱藏 B 補條件。
- 外部標註保留在記憶體契約中，本次不將它自動序列化為 MIDI text 事件；寫 MIDI 後需由資料層另外保存／載入標註。

### 驗證

`backend/.venv/bin/python -m pytest -q`：53 passed（原有 34，加 19 個 MIDI／和弦測試）。
測試涵蓋跨 channel 同音、原始事件順序／release velocity、tempo 變化、3/4 與 6/8、
部分小節、尾端靜音、修改音符寫回、重奏、type-0/1、新文件與異常拒絕。

### 明確限制與下一步

- 只支援 synchronous type-0/1 PPQ；SMPTE／type-2 明確拒絕。新增多軌時 type-0 會升為 type-1。
- 音符 duration 是按鍵到放鍵，不是踏板延長後的實際發聲；CC 等原事件保留，但未實作完整發聲狀態驗證。
- 事件語意保存不等於檔案 bytes 完全相同（例如 MIDI running status／EOT 正規化）。
- 新增／修改音符會量化到原 PPQ 最近 tick；不足一 tick 造成零長則拒絕。
  同 tick 新增 note-off 在原事件前，新增 note-on 在原事件後；原事件間的順序不變。
- 小節邊界預設自 0 起算；弱起、資料集 beat 對齊與非完整 4/4 排除政策由後續 POP909 adapter 處理。
- 尚未驗證真實 POP909，不宣稱階段 1 整體完成；接下來是資料索引／固定 split manifest 與 A/B/C 邊界契約。
- 不自動把 adapter 注入預設 runtime；仍須由 factory 明確配置，生成缺件仍回報 unavailable。

## 待實作政策（尚未完成）

1. 固定 song/group split manifest、資料指紋與快取失效。
2. 真實歌曲的共享視窗與邊界音符處理。
3. 兩種正式 tokenizer 與模型分支。
4. 本專案不沿用 PR 的真人樣本 optimizer/loss 分支；HumTrans 僅供誤差庫、評估與推論。
5. 解碼策略、完整 checkpoint RNG 及 train/inference 一致性驗證。

## 2026-12-19：第二批，下載 POP909 與共用原始音符資料層

狀態：已下載、實作與真實資料驗證；正式 tokenizer／模型仍未接入。
本條目補充／取代第一批對資料層與嚴格解析政策的待辦描述；第一批紀錄保留當時狀態。
完整命令、來源 SHA-256、數據與限制見 [pop909_data.md](pop909_data.md)。

| 項目 | 原 PR | 本次行為與原因 |
|---|---|---|
| 下載 | 使用外部資料根目錄 | 新增固定官方 commit 的下載工具，驗證 SHA-256／CRC／909 首，保存來源、README 與 LICENSE；資料不入 Git |
| 前處理 | 載入時直接轉四 stream 並快取 | 先保存表示法中立的音符、角色與標註時間座標；兩種 tokenizer 後續共用 |
| 軌道 | BRIDGE＋PIANO 合併後切 bass/harm | 資料層保留三個明確原始角色，不先依音域切聲部；baseline tokenizer 日後才套用原 PR 切法 |
| 時間 | 秒→beat 標註→格點 | 保留標註的連續 score beats，不在資料層量化；原 MIDI tick／tempo 與訓練 score view 分開 |
| 資料範圍 | 主要四拍歌曲中的完整四拍段 | 沿用此候選範圍，909 首保留 880、排除 29；不把 MIDI 自帶拍號當作 POP909 標註小節 |
| Split | 成功載入的歌曲排序後依 seed 重洗 | 先合併 song/version／重複 MIDI／相對旋律指紋群組，再切分；固定 ledger 與完整 manifest，資料變動拒絕舊版本 |
| Split 結果 | 文件記錄 704/88/88 首 | `017`、`018` 旋律指紋相同而同組，879 群組形成 706/87/87 首；兩種表示法共用新切分，不直接比較原 PR 原切分的分數 |
| Seed | 訓練擾動依 worker RNG，dataset 切分 seed 與 CLI seed 行為不同 | 獨立 split_seed；train window／gap 依 epoch 和穩定 ID，eval 固定；builder 對具 sample_id 的資料不依 batch 位置產生條件 |
| 邊界 | 全曲 token 切片可能從 HOLD 開始 | A/C 與 B 的音符片段分開，明確 TrackRole／NoteTie；保留視窗與 gap 兩端的持續音標記，不洩漏隱藏起訖時間 |
| 快取 | 路徑 CRC 與手動版本 | 逐檔 SHA-256／前處理版本／固定群組分配檢查；資料改變明確要求新 manifest／ledger |
| 和弦 | dataset 直接回傳完整 chord 張量 | 預留接口維持 none；標註只做來源指紋，不自動作 B 條件 |

### 第一批嚴格 MIDI 政策的修訂

實際資料顯示同軌同 channel/pitch 重疊很普遍；嚴格模式只有 121/909 首可讀。
新增可配置 FIFO 配對與同 tick 全域宣告 last-wins，資料 factory 明確啟用；通用讀取器仍預設拒絕。
FIFO 修正了原 PR 跨 channel 混配，但同 channel 重疊仍是配對假設，並非唯一正解。
880 首保留 7,205 次重疊、80 次拍號衝突與 5 次 tempo 衝突 diagnostics；原始事件不刪除。
這是基於真實資料的明確政策修訂，不是靜默跳過 788 首或覆寫資料。

### 交付與驗證

- `tools/download_pop909.py`、`tools/inspect_pop909.py`。
- `hum2edit/adapters/datasets.py`、`context.py`、`factory.py`；domain 新增角色、tie 與 sample identity。
- `configs/pop909_splits_v1.json` 固定群組清單；`data/pop909_manifest_v3.json` 完整索引。
- `prepare --factory hum2edit.adapters.factory:build_runtime` 使用真實資料成功；9,186/1,104/1,130 個 train/validation/test 視窗。
- Python 67 tests passed；另有 96 筆真實樣本結構驗證、009 原始 MIDI 事件 round-trip 與實際 A/B/C 匯出。
- `artifacts/pop909_data/README.md`、`sample.json` 記錄診斷輸出，不宣稱生成／音樂品質驗收。

### 尚未完成

兩種正式 tokenizer、同音重疊的可表示性政策、哼唱模擬與增強、模型／loss／checkpoint、
生成與 MIDI merger／發聲狀態完整性、和弦估計與啟用。Factory 的缺件仍明確回報 unavailable。

新增／修改音符寫出後另核對 tick 量化的音符集合；若 FIFO 對巢狀區間會交換時長，明確拒絕寫出，不靜默改變輸入。

## 2026-12-19：第三批，兩種正式 grid tokenizer

狀態：已完成 NumPy 編解碼、明確 tensor/mask 契約與真實 validation 診斷；未訓練模型。
完整詞表與規則見 [representation.md](representation.md)。

| 項目 | 原 PR | 本次行為與原因 |
|---|---|---|
| 預設表示法版本 | 原 PR 的四 stream；專案先前僅有 v1 識別 | 正式實作為 grid16-four-stream-v2；保留原輸出類別與 harmony/bass 規則，新增獨立 PAD／邊界契約，拒絕舊 v1 spec |
| 另一表示法 | 無多軌逐音高狀態表示 | 新增 grid16-multitrack-state-v1；三軌、128 音高、state＋逐音力度，保留八度／時長，不使用 bass 門檻 |
| Inputs／labels | dataset dict 一起回傳 | GridInputs 不含 labels；TrainingTokens／TrainingTensorBatch 在外層保存 labels、supervision_mask、metric_mask |
| Padding | 固定視窗，無獨立 PAD | 每欄獨立 PAD，valid_mask 與 target_mask 分開；collate 支援不同 T，同 batch 禁止混 spec |
| 延音邊界 | token 切片 HOLD，demo 只從前一格限制合法性 | ties 轉 HOLD/SUSTAIN；解碼只用可見 A 的音高／力度處理開頭持續音，沒有對應則拒絕孤立延音 |
| 同音重疊 | 單音聲部後音截前音；harmony 已丟逐音時長 | raw 資料不改；roll 同 pitch 後音截前音、不恢復舊音；同格保留較晚實際起音，碰撞明確計數 |
| 力度監督 | PR 四 stream 每格 CE，含 NO_VEL | baseline 保留此語意；roll 只在 ONSET 監督 8 bins，OFF/SUSTAIN 使用衍生 NO_VEL |
| 和弦 | B 注入已知和弦 | 保留接口但維持 none；目前若啟用 abs/rel 明確 unavailable，不靜默略過 |
| HumTrans | v3.5 真人 melody CE | tokenizer 保留 melody-only metric labels，但所有 optimizer mask 為 false；缺少角色視為未知 MASK |

程式：`hum2edit/adapters/tokenizer.py`；data factory 已注入 tokenizer，仍因缺 humming builder／model 等回報不能訓練。
`configs/pipeline_roll.json` 與 `configs/vocabularies/*.json` 保存兩分支設定；模型名稱不是已存在的 checkpoint。
`MusicContext` 新增 window_start/end，避免從乾淨 B 或有音符的範圍推論輸入長度。

### 驗證

- PR baseline 無 tie／PAD 的編碼核心與固定 PR 原函式比對 101 組通過。
- 全部固定 validation 1,104 視窗，兩版均無解碼失敗；逐筆改 B labels 不改模型條件。
- 量化原始 target 共 71,093 音，PR 精確匹配 32,890（F1 48.176%），roll 70,862（F1 99.771%）。
- Roll 明確記錄 94 次同音截斷、137 次同格碰撞；兩版均記錄 163 個量化到 B 外的起音。
- 診斷使用乾淨 melody oracle 與 label round-trip，完全不代表模型生成分數。
- 完整 Python 測試 90 項通過（含原有流程與新 tokenizer 行為）；保留一項既有 Starlette 相依套件棄用警告。

### 尚未完成與限制

模型 embedding／heads、CE／optimizer、參數化哼唱與增強、checkpoint，以及生成／MIDI merger 尚未完成。
roll 不能表示同 pitch 多個重疊聲部；baseline 仍不能恢復 harmony 原始八度與時長。
Baseline 解碼使用 synthetic MELODY/BASS/HARM，仍需後續 merger 的原軌路由。
相對音高特徵目前從離散 Melody 產生，未加入連續 F0 或 cents 誤差模擬。

## 2026-12-19：第四批，MIDI 增強與參數化哼唱

狀態：階段 3 前處理已完成；使用者指定先使用預設 θ，保留 fit.json 接口。
原 PR 參考 commit 仍為 `20cac7311fbb3d6362c22ff82b494245bc86b71c`，
比對 `augment_v35.py`、`hum_degrade_v3.py`、`analysis/fit_degrade_v3.py` 與 trainer。
本節取代前面「哼唱模擬／增強尚未完成」的當時狀態；模型仍未實作。

| 項目 | 原 PR | 本次行為與原因 |
|---|---|---|
| θ 預設 | DEFAULT_THETA 14 項，亦可載入 JSON | 保留相同預設值，明確標記 preset-unfitted；沒有聲稱找到或使用已擬合的 fit.json |
| 連續哼唱 | float pitch／NaN 與 onset array | 新增 HummingCondition：浮點 pitch／None、onset 與 provenance；避免既有整數 Note 丟掉 cents 誤差；兩版共用同一模擬條件 |
| 增強位置 | 預設 token 模式，另有 retok；兩者不等價 | 共同 raw-note augmentation 後重編碼，屬 retok 變體；移調後 bass <55 會重新分類，與原預設 token baseline 不同 |
| 力度縮放 | token 模式對原始逐格平均力度縮放／裁切後量化 | 每個原始音符先縮放、裁切、四捨五入，再由 codec 算力度；例如 20/120 ×1.2，PR 平均後為84→bin5，本版逐音24/127平均75.5→bin4；為兩版共用實體音符增強而明確接受差異 |
| 移調音域 | retok 的允許移調檢查主要看選出的 melody/bass，移動 raw tracks 可能刪掉其他越界音 | 檢查所有 A/B/C 原始音符與所有邊界 ties；從合法移調中抽樣，無合法值即拒絕，不靜默刪音。此問題特指 retok 路徑 |
| 延音與和弦 | 既有 token／chord array 操作 | 同步移調 context 四種 ties、target ties，以及預留 chord root/tonic；None 保持 None；和弦預設仍停用 |
| 空旋律 | 空 notes 求 median 會警告 | 空旋律不求 median；全無聲結果不重新抽樣，明確計數 |
| 大 σ 壓縮 | 1-compress*σ，過大可變負值 | 下限0，避免將音程方向反轉；預設 σ∈[0,2] 與 θ 不受影響 |
| 隨機政策 | 依原資料載入／訓練 RNG 管理 | 穩定 sample identity，augmentation／σ／noise 分離子 seed；兩版與 batch 排列無關。validation/test 用獨立 evaluation_seed |
| 評估噪聲 | fitting 工具可用 VALID 找 σ* | 先固定 evaluation_sigma=1，明確為未校準 preset；不自動取 fit 檔的 sigma_star，不用 TEST 調參 |
| fit 載入 | 合併 JSON theta 或 plain mapping，沒有完整 schema 檢查 | 支援相同主要格式／缺值預設；拒絕未知值、非法範圍與明確宣告 VALID/TEST fitting 的檔案；記錄檔案 SHA256，外部檔案不自動宣稱已驗證其 fitting provenance |
| 執行接線 | 完整 dataset/trainer 內耦合 | Factory 提供真實 augmenter／humming builder，prepare 注入 TrainingConfig；新增 inspect-batch 跑 DataModule→DiagramBatchBuilder→collate，無需假模型 |
| 真人資料 | v3.5 另外提供真人 melody CE／error bank | 此批只參數化模擬，不讀 HumTrans、不新增真人 loss；error bank 待後續 |

### 交付與驗證

- `hum2edit/adapters/humming.py`、`humming_core.py`，domain／ports 連續條件契約；tokenizer 保留 aligned Melody 相容路徑。
- `configs/pipeline*.json` 預設 θ、TRAIN σ∈U(0,2)、eval σ=1、獨立 evaluation_seed；augmentation/humming 可分別停用。
- `fit_path` 相對設定檔解析，實際傳入 builder；有效 θ／來源／SHA256 由 inspect 報告保存。
- `TrainingTokens.humming_metadata` 保存來源、seed、σ，與模型 GridInputs 分開。
- 原 PR 數值核心 100 組 σ=0..2、相同 tokens／RNG 的逐格 pitch 與 onset 完全一致。
- 真實 train/validation/test 各 32 筆，共96筆：兩版 condition 一致、特徵有限、固定 humming 下 labels 隔離；評估不受訓練 seed／epoch／batch index 改變。
- Python **111 tests passed**；涵蓋參數非法值、外部 fit 載入、連續音高、ties/chords、全音域保護、空／全無聲及可重現性。
- `artifacts/humming/checks.json` 與 batch JSON；使用方式見 [humming.md](humming.md)。

### 尚未完成與限制

沒有執行 HumTrans fitting；預設 θ 與 eval σ=1 都不是擬合結果。原 PR 的全段移調與 tune
被相對中位數正規化消除，不能當成有效輪廓噪聲；目前保留原語意。
沒有模型、loss、optimizer、checkpoint 或生成品質驗收；下一階段應先檢查原 PR 模型再規劃最小訓練系統。
後續 checkpoint 需保存有效 θ／hash 與 preprocessing policy，不能只保留 fit_path。
和弦 tokenizer、真人誤差庫、推論對齊與 MIDI merger 仍未啟用。

### 模組命名更新

依使用者要求，將 `_pr_hum.py` 改名為 `humming_core.py`，同步更新匯入與檢查工具；演算法與參數行為不變。


## 2026-12-19：階段 4 策略決策，逐格填回加入訓練

狀態：僅更新實作規劃與契約說明；模型、rollout、loss、engine 仍未實作，沒有新增訓練結果。

- 原 PR：訓練整段 B 同時 MASK，生成則從左到右逐格填回，存在輸入狀態落差。
- 使用者決定保留逐格填回並加入訓練；初版規劃隨機抽取 k，以當前模型無梯度生成 k 格前綴，再對下一格計算 POP909 CE。
- 前綴來自模型，不複製乾淨 B；維持 labels 與 inputs 分離、雙向上下文與獨立哼唱路徑。不新增 causal decoder、真人 loss 或風格項。
- 初始 tokenizer condition 仍全 B MASK；完整 target_mask 保留，前綴／剩餘位置／下一格監督另設 masks，避免縮短哼唱條件。
- 訓練／生成共用抽樣與合法性 helper；策略版本及 RNG 必須納入 checkpoint。不得宣稱與舊 PR 訓練策略或權重完全相容。
- 限制：每筆約 k+1 次 forward，成本與品質需小樣本實測；此決策不是已完成的功能或品質改善證據。
- 本次驗證：核對計畫、架構與表示法三份文件的初始遮罩／填回來源敘述；只改文件，未新增或執行訓練測試。

完整步驟與新增驗收見 [implementation_plan.md](implementation_plan.md) 階段 4。


## 2026-12-19：第五批，雙向模型、正確前綴訓練與完整 checkpoint

狀態：兩種表示法均已接上實際 PyTorch 數值模型與 train/evaluate CLI；已完成真實 POP909
小型流程及單視窗 overfit。這不是正式訓練、留出集品質或使用者音訊生成完成的宣告。
本節取代上節「模型生成前綴」的規劃：使用者後續確認先用正確答案前綴 teacher forcing。

原 PR head 與固定 commit `20cac7311fbb3d6362c22ff82b494245bc86b71c` 一致；模型、共用層、
train_v3/v35、generate、POPloader、style_loss、real_hum 共 8 個核心檔案已逐位元核對。

### 實作差異

| 項目 | 原 PR | 本次行為與原因 |
|---|---|---|
| 雙向主幹 | 8 blocks、d=256、8 heads、FFN=1024、pre-LN、SA→tanh(α) CA→FFN | 保留相同結構、HumEncoder 與 gate=0 初始化；未改成 causal decoder。PR 分支在 chord=none／無 PAD／同權重時，四 heads logits 完全一致 |
| PR 詞表 | input 為 output 類別＋MASK，沒有獨立 PAD | 額外增加 PAD embedding，input sizes 為 132/132/4098/11；output 仍為 130/130/4096/9。舊權重不能直接載入 |
| 音樂 padding | 主序列 SA 無有效長度 mask | 每層 SA 排除 PAD 的 Key/Value，保留待生成 MASK；哼唱記憶另有 padding mask／null token |
| 訓練輸入 | 整段 B MASK，同時監督整段 | 每筆均勻抽 k=0..L−1，只揭露正確前 k 格並監督下一格；一次 forward，完整哼唱仍可見。當前與未來答案保持 MASK |
| Labels 契約 | target 與 inputs 同批傳遞 | Tokenizer 仍全 B MASK，engine 的 teacher_prefix 在獨立副本揭露前綴。這明確修訂先前「乾淨 B 永不作輸入」政策；數值 network／rollout 不接 labels |
| 訓練預算 | 每筆一次 forward 監督 L 格 | 每筆一次 forward 只監督 1 格；相同 epochs／steps 並非相同監督格數，正式比較須記錄更新步數、視窗與有效監督量 |
| 生成 | 左到右重新 forward，預設 temperature=.8 抽樣 | 保留逐格填回；預設 argmax 方便重現，亦支援 sampling＋temperature／獨立 seed。推論初始 B 必須全 MASK，拒絕帶答案前綴 |
| 音符合法性 | REST 後禁 HOLD，起音與力度規則 | 根據可見左邊界音初始化發聲狀態，PR 禁孤立 HOLD；roll 禁孤立 SUSTAIN；非 ONSET 力度派生 NO_VEL。只寫 B，未完成整曲發聲完整性驗證 |
| Roll embedding | 無此分支 | 各角色 state／velocity 分別 8 維，固定 role/pitch 順序串接 6144 維→Linear(d)→LayerNorm→PE；仍只有 T 個 attention positions |
| Roll heads | 無此分支 | 各角色 Linear(d,128×3) state、Linear(d,128×8) velocity；state=OFF/ONSET/SUSTAIN，力度只在標註 ONSET 監督 |
| Roll 類別平衡 | 無此分支 | 預設 train-balanced：僅由 TRAIN epoch 1 的至多 256 個視窗估計全角色 OFF/ONSET/SUSTAIN counts，逆頻率 weights；smoke 受 train limit 限制為 4 個。保存 counts／weights／sample IDs，不用 VALID/TEST 擬合 |
| Loss 聚合 | 整段缺口格數加權四路 CE | 先選有效 supervision，再計算各視窗／head 平均，最後依樣本數聚合。roll state 依類別權重的和正規化，velocity 僅 ONSET，空項為 0；各角色 state＋velocity 相加，velocity_weight=1。不是原 PR 的 token-micro NLL |
| 和弦 | 預設 rel，支援 abs／rel embedding | 本版仍停用（none）；啟用 abs／rel 由 tokenizer 明確拒絕，未偷用 B 的和弦標註 |
| 真人／風格 loss | v35 可加入真人 melody CE 與 style | 不提供真人 optimizer 分支；本版只 POP909 CE，style_weight 非 0 明確拒絕，不執行無用的 style 計算 |
| Optimizer／精度 | AdamW、warmup/cosine、clip=1，CUDA bf16 autocast | 保留 AdamW／scheduler／clipping，初版 fp32；可選 cpu/cuda/auto。設定固定 seed、獨立 k／condition-dropout RNG；僅 CPU 已驗證 |
| Checkpoint | last 存 model/opt/scheduler/state；best 主要供推論，沒有完整 RNG | best／last 都 atomic 儲存完整狀態：Python/NumPy/Torch/CUDA／prefix／condition RNG、ModelSpec、詞表、network、rollout／training policy、有效 θ／hash、資料／split 與類別平衡來源 |
| Resume | 重設 seed 後載入 optimizer 等；scheduler horizon 可隨新 epochs 變動 | 精確支援 epoch 邊界，拒絕不相容 metadata／horizon；延長 epochs 必須事先設定固定且足夠的 total_steps。不支援中途 batch 精確續訓 |
| 評估 | 遮罩 CE 與既有真人指標，部分 HOLD 切片會遺失狀態 | POP909 evaluator 報固定 k 的正解前綴 CE、全 MASK CE、從全 MASK 逐格生成的 note F1；roll 另報 ONSET／SUSTAIN／sounding F1。局部解碼使用可見邊界狀態，沒有先切掉 HOLD 所需資訊 |
| 主流程 | 舊訓練 script 耦合模型與資料 | factory 可配置真實 model/loss/engine/checkpoints/evaluator。prepare 先寫摘要造成 train 誤判非空目錄的問題已修正；可選 max_windows_per_split 僅供明確標示的 smoke |

### 驗證與實際失敗案例

- Python **132 tests passed**，保留既有 Starlette 棄用警告。新增測試包含 k=0/L−1、未來 labels 隔離、A/C 不變、padding／batch 不變性、右側上下文與哼唱敏感度、gate 更新後梯度、合法逐格 sampling、HumTrans supervision 拒絕、相容性檢查。
- 含 dropout 的 engine 存檔／還原後，後續 loss、模型參數與 scheduler 在 CPU 上逐位元一致；另用實際 Pop909DataModule／builder 跑連續兩 epoch 對比一 epoch＋還原續訓，history 與參數完全一致。
- PR 數值對照：原 PR／新網路設 d=32、2 blocks、gate=.7、chord=none、無 PAD、相同共用權重，四 heads 最大 logits 差皆為 **0**。新增 PAD 列不參與此比較；不代表舊 checkpoint 可直接重用。
- 正式預設 d=256／8 blocks 的兩版網路另以真實樣本驗證 forward／backward 有限值；PR（chord=none）10,750,229 參數、roll 11,168,520 參數，形狀與設定記於 `artifacts/training_pr/default_networks.json`。這不是完整模型訓練。
- 兩版正常 train CLI：4 個真實 TRAIN 視窗／epoch、2 個 VALID 視窗、2 epochs；獨立 evaluate CLI 可從 best.pt 還原並產生相同驗證指標。這僅驗證接線，4 次更新的 VALID note F1 均為 0，不作模型品質證據。
- 固定 TRAIN 樣本：`pop909:177:bar41:n4:gap1+1`，d=32、2 blocks、4 heads、4 小節視窗／1 小節缺口；關閉增強與哼唱噪聲，但保留乾淨旋律條件。兩版測相同樣本。
- PR：1,200 steps，平均正解前綴 CE **20.391392→0.033682**；完整逐格生成對 codec labels 的 note F1=**1.0**，全部 token 欄位（含力度）一致。
- Roll 未加權版本：1,200 steps 後 state accuracy=**0.98584**，卻生成全 OFF、note F1=**0**；保留 `unweighted_report.json`，不能把高 OFF accuracy 當成功。
- Roll 僅加類別平衡仍不足：未正規化投影在訓練後 RMS 約 **139**，PE RMS 約 **0.707**；6,000 steps 後平均 CE 約 1.23946、生成 note F1 約 0.23226，保留對應報告。
- 加入 roll input LayerNorm 與 TRAIN-only weights 後，6,000 steps 平均正解前綴 CE **7.056399→0.000478**；完整逐格 note／ONSET／SUSTAIN F1 均為 **1.0**，全部 token 欄位（含力度）一致。這說明所選小樣本可被記住，不能證明正式訓練或泛化優於未加權模型。
- 兩版 checkpoint 重載後生成與存檔前完全一致，輸出局部 reference/generated B MIDI；不是整首 MIDI 的事件保存合併。

所有 note F1 以上述 tokenizer 解碼後標籤為 reference，採 pitch／格點 onset／offset 精確 multiset matching，
忽略 velocity／role；先每個視窗算 F1，再取樣本平均（macro）。melody／accompaniment 分開報告。
`generated_grid_exact_match` 另外檢查所有 token 欄位；PR 表示法本身仍有音域／時長資訊損失，
不能把這裡 F1=1 解讀成還原所有原始 POP909 音符。CE 欄位在 roll 啟用權重後不是未加權 NLL，不能跨表示法直接比大小。

### 檔案、執行與限制

- 模型：`hum2edit/models/bidirectional.py`、`rollout.py`；adapters：`tensors.py`、`model.py`、`losses.py`、`engine.py`、`checkpoints.py`、`evaluation.py`。
- 設定：`configs/pipeline*.json` 保留正式預設 256×8；`configs/smoke_pr.json`、`smoke_roll.json` 明確使用小模型／短視窗／少量資料。
- 實驗：`tools/inspect_training.py`；結果在 `artifacts/training_pr/`、`artifacts/training_roll/`。本機 .pt 不進 Git，JSON／MIDI 可審查。
- 命令與 scheduler／類別權重政策見 [modular_architecture.md](modular_architecture.md#numerical-training-2026-12-19)。
- 模型生成前綴混合訓練尚未做，teacher forcing 仍有 exposure bias；必須以 free-running 指標監看。
- 未做完整歌曲子集品質訓練、多 seed 消融或 TEST 評估；未驗證 CUDA／bf16、HumTrans 真人評分或自由速度音訊。
- 未完成 HummingAligner／HummingTranscriber port、MidiMerger／IntegrityValidator；正常 infer／前端生成仍因缺件拒絕，不回傳假成功。
- checkpoint 使用 torch pickle，僅讀可信任本機檔案；未新增接收不可信任模型上傳的功能。


## 2026-12-19：第六批，MIDI-only 原曲局部替換與寬鬆邊界驗證

狀態：依使用者要求先完成 MIDI-only 第 6 階段；本批沒有啟動新訓練，使用第五批既有本機 checkpoint。
已驗證完整原曲的直接 Pipeline、正常 infer CLI 與 HTTP。音訊 port／瀏覽器原始 bytes 保留仍待處理。
本節修訂早期「所有 B 外發聲都必須完全相同」的要求：使用者接受與 B 相交跨界音及其直接延音變動。

### 與原 PR 及先前規劃的差異

| 項目 | 原 PR／先前規劃 | 本次實作與原因 |
|---|---|---|
| MIDI 輸出 | 對 A/B′/C 展示視窗解碼，再以固定 PPQ／BPM 新建三軌 MIDI | 完整原始 MidiSource 留給合併；只有 B′ 使用 codec 解碼，其他音符與非音符事件保留，不因 PR 表示法損失重建 A/C |
| 跨界契約 | 先前規劃要求所有外部發聲不變，必要時修復 B′ | 改為 replace-gap-truncate-left-drop-right-tails-v1；與 B 無交集的原音保留，B 內原音移除，跨界差異允許且列報告 |
| A→B／橫跨 A/B/C | 原 PR HOLD 在整段重新解碼時依賴前音；嚴格規劃曾要求保護原 C 尾音 | 保留原 A 部分並在 B 起點截短；B′ incoming HOLD/SUSTAIN 可接回同一原音，繼承原始力度。原 C 尾音不補回，未強制 B′ 接原音高或時長 |
| B→C | 原 PR 可能讓 C 的 HOLD 繼承新 B 音高 | 原本起於 B 的音符整顆移除，接受原 C 尾音消失；B′ key-down 截至 B 終點，原始 CC64 可讓其直接響進 C並記錄 |
| 不相交音符 | A/C token 不變不代表原始 MIDI 或發聲不變 | Counter 保護不相交音符的 track/channel/pitch/on/off/velocity；另外比較原始 note-on/off bytes（含 release velocity）與保留事件的同 tick 順序 |
| 事件與 EOT | 原 PR writer 新建 MIDI，沒有保留原始 CC／program／meta | 沿用原始 snapshot 的 tempo、拍號、program、CC、SysEx、文字與軌名。EOT 不縮短原始靜音，只允許為 B 內新事件必要延長 |
| Snapshot／驗證 | 原 I/O 單獨 replace(notes=...) 不足以保證局部完整性 | Validator 在記憶體 materialize 真正要寫出的 MIDI，再比較事件；正式寫出讀回後再驗證一次，避免 stale note/event view 漏檢 |
| 聲音狀態 | 原 PR 未處理 damper 外溢；早期規劃保護所有外部狀態 | Replay note-on/off＋channel-global CC64>=64，驗證不相交音的符號發聲終點；B 相關聲音尾巴可變。拒絕 CC66/69/120/121/123..127，不宣稱音源包絡、SysEx 重置、殘響或聲波等價 |
| 角色來源 | POP909 loader 固定知道軌道；通用 reader 的 track_roles 為空 | InferenceContextBuilder 解析唯一 MELODY/BRIDGE/PIANO 軌名或顯式 source_roles。暫限三角色、不同軌且各單 channel；不猜測任意樂器／音域角色 |
| 模型視窗 | 原 PR 已有固定 dataset 視窗；原通用 context builder 把整曲交給模型 | 推論獨立建立 bounded visible window，讀 checkpoint window_bars／max_len；完整原曲不縮短、不量化。資料訓練仍用原 BeatContextBuilder |
| PR 聲部路由 | 原 PR 直接新建 MELODY/BASS/HARM 三軌 | 新音預設 MELODY→MELODY、BASS→BRIDGE、HARM→PIANO，可顯式配置。incoming BASS 原在 PIANO 時優先保持原身份；這不是恢復來源分配 |
| Humming MIDI 對齊 | 原真人路徑用配對 MIDI 建格點並 best_lag | LocalBeatHummingAligner 只讀哼唱與 B 時長，預設 local beats，保留前導休止，短檔補尾休止、長檔拒絕；fit-duration 是明確選用的整段縮放，未用原 B 標註 |
| 不明輸入 | 部分 demo 路徑依賴 POP909／HumTrans 的已知結構 | 角色不明、多 channel 角色、重疊哼唱、超長缺口、歧義 incoming 同音延音、未支援 controller 均清楚拒絕，不猜測或默默刪除獨立內容 |
| 發布與報告 | 原 PR 匯出展示 MIDI／WAV 頁面 | 成功輸出 MIDI＋.mid.report.json，含對齊、路由、受影響原音、允許尾音與兩次驗證。使用同 filesystem hard link 無覆寫發布，失敗不發布 MIDI |
| API | 已有 orchestration 但缺真實 adapters | factory 補齊 MIDI infer ports；既有 HTTP endpoint 可收原始檔生成，附 X-Hum2Edit-Boundary-Policy／Affected-Notes。server 預設 representation 修正 v1→v2，避免已配置卻拒絕新權重 |

跨界音符被截短時屬可改動音，其 on/off 可重建，原 A/C 的該音包絡不保證相同。
不相交音與 metadata 才是精確事件保護集合；無關外部變動仍視為錯誤，不因寬鬆契約放行任意 C 音符。

### 驗證

- **126 個非訓練 Python 測試通過**（既有 Starlette 棄用警告 1 項）；本批未重跑 `test_numerical_training.py` 的 optimizer 訓練測試。
- 新增 `tests/test_midi_inference.py`，涵蓋 PPQ=101/480/960、左右／雙跨界、空 B′、incoming 接續與原力度、PR 路由、重疊音保留／歧義拒絕、變速／軌名／program／release velocity／事件順序／尾端靜音。
- 刻意修改無關 C 音、release velocity、CC64 或插入 B 外新音時均被拒絕；CC66 在生成前拒絕。對齊保留前導休止，明確縮放、polyphony／超長與角色錯誤有測試。
- 真實來源：`data/POP909/177/177.mid`，63 小節，原始 MIDI PPQ／tempo 座標；沒有混用資料層 beat_midi annotation 座標。B=zero-based [10,11)=[40,44) beats，模型視窗=[36,52) beats。
- Humming 是與原 B 無關、人工指定 60/62/64/67 的局部 MIDI，有 .5 beat 前導休止；未從原 B 抽取旋律作對齊或生成答案。
- 兩版均使用既有 overfit.pt；各處理 35 顆與 B 相交的原音、**1,966 顆不相交音符完整保留**；記憶體及寫出讀回檢查通過。
- 原始 CC64 保留：PR 有 2 顆、roll 有 3 顆新音直接延入 C，作為允許的踏板邊界差異列報告，沒有為了截斷它們重設踏板。
- 兩個 checkpoint 的執行前後 SHA256 相同；`checks.json` 記錄 trained=false。沒有 optimizer 更新、新訓練或新模型權重。
- 正常 CLI infer 成功；實際 HTTP POST /api/generate 使用既有 PR checkpoint 回 200，輸出 MIDI bytes 與直接 Pipeline 完全一致，邊界摘要為 35 顆受影響原音。
- CLI／API 自動測試另用僅初始化、step=0 的 test-only checkpoint，不宣稱模型品質或正式權重；不啟動訓練。

### 交付、限制與後續

- `hum2edit/adapters/inference.py`：角色／channel 決策、bounded window、局部拍點對齊。
- `merging.py`／`sounding.py`：寬鬆合併、不可變事件串與 CC64 符號 replay。
- `factory.py`／`workflows.py`／`cli.py`／API 接線與 JSON 邊界報告；ports 文件已改為允許相關跨界差異。
- `tools/inspect_inference.py`：只載入既有權重、不 prepare/train 的可重現驗收工具。
- `artifacts/midi_inference/`：兩版完整輸出 MIDI、獨立 humming、兩次完整性報告、CLI／HTTP 結果與 checks.json。
- 執行方式與所有拒絕條件見 [MIDI 推論文件](modular_architecture.md#midi-only-local-replacement-2026-12-19)。
- 這是局部編輯正確性驗收；既有 tiny overfit checkpoint 沒有泛化品質證據，未作音訊渲染／人工聆聽評分。
- 前端 remote service 會 parse/encode，現有 encodeMidi 轉 format-0 並遺失角色名／部分事件，下載也重編碼。本批沒有修改前端；保護契約以後端收到的原始 MIDI bytes 為準，不能宣稱瀏覽器端原檔保留已完成。
- 音訊轉譜 port、自由速度／DTW、其他控制器、任意多樂器／多 channel 角色與瀏覽器操作驗收仍待後續。本批不因角色不明默默壓平檔案或猜旋律。

## 訓練進度提示（2026-12-19）

目前模組化訓練增加共用 stderr 提示：資料準備、實際 device／GPU 名稱、參數量、
AdamW／排程設定、目前 epoch、train 與完整逐格 validation 進度、累計平均 loss、
階段完成指標與耗時、best／last checkpoint 儲存及 early stopping。
每階段首個 batch、每 50 batches，或距上次提示至少 10 秒後完成的 batch 更新；
訊息立即 flush，stdout 仍為 CLI JSON，不新增套件、不更改模型／loss／續訓 metadata。
流程及數值回歸測試共 39 項通過，涵蓋 stderr 分流、加權指標及 checkpoint 續訓一致性；
本次未啟動正式訓練。

## 本機 CUDA 環境（2026-12-19）

依使用者要求，在 backend/.venv 補齊 pip，將 torch／torchaudio 從 2.8.0+cpu
改為官方 2.8.0+cu128，包含所需 CUDA runtime；不更動系統驅動。
GPU 為 RTX 5090，CUDA available=True，編譯架構包含 sm_120，pip check 通過。
engine 的 auto／cuda 模式在 CUDA 工作之前預設 CUBLAS_WORKSPACE_CONFIG=:4096:8，
保留既有環境值，使原本啟用的 deterministic algorithms 可執行 cuBLAS 運算。
兩版 tiny 模型在 CUDA 完成 loss 前向／反向與完整逐格 validation，梯度有限；
無 optimizer 更新、無 checkpoint 輸出、未啟動正式訓練。18 項工作流程回歸測試通過。

## Batch size 32 測試（2026-12-19）

使用正式 piano roll 網路（256 維／8 層／16 小節）、同一批 32 個真實 TRAIN 視窗，
取前 8／16／32 個樣本比較；各 warmup 1 次後計時 3 次 train_step。
測試包含記憶體內 optimizer 更新，不儲存 checkpoint、不更動既有訓練程序或權重檔。
RTX 5090 同時有其他工作；計時排除資料載入，僅作容量與短測吞吐參考：

| Batch size | 秒／train batch | Samples／秒 | 訓練峰值 allocated MiB |
| --- | --- | --- | --- |
| 8 | 0.162 | 49.2 | 707.9 |
| 16 | 0.211 | 75.8 | 1209.6 |
| 32 | 0.315 | 101.7 | 2221.0 |

Batch 32 另通過一次完整逐格 validation，7.54 秒、峰值 allocated 827.0 MiB。
這是單批驗證，不保證所有資料片段的最壞顯存或完整 epoch 速度。
結果存於 artifacts/batch_size_probe/report.json。
新增 configs/pipeline_roll_bs32.json，輸出 runs/modular_roll_bs32；其他超參數維持正式設定。
每 epoch 9186 TRAIN samples 對應 288 batches。batch 8 的既有程序仍繼續，
新設定尚未啟動完整訓練；改 batch 會改變 scheduler horizon 與 metadata，不能用原 last.pt 精確續訓。

## 訓練資料快取與分階段生成評估（2026-12-19）

依使用者要求修正兩個實測瓶頸，保留模型、訓練 sample 順序、teacher prefix、
loss、optimizer、batch size 與全 validation loss 的 checkpoint 選擇規則：

- 原先跨 instance 共用的 @lru_cache(maxsize=8) 改為每個 DataModule 的獨立快取，
  預設 song_cache_size=1024，可容納目前 880 首 score views。prepare 清除自身快取；
  每次 split 遍歷檢查來源指紋，避免快取遮蔽來源變更。容量可調，不保存 raw MIDI tick snapshot。
- engine 分離 validation_loss_step 與 generation_step；validation_step 仍完整計算兩者，
  供獨立 evaluate 與完整評估使用。
- 正式設定加入 validation.generation_samples=64、full_generation_every=5。
  每輪全 split 算 loss／all_mask_loss，其餘生成只取由 evaluation_seed／sample_id
  雜湊選出的固定子集；每 5 輪完整生成。子集採有界記憶體保存已編碼 samples，不重讀資料。
- 部分生成指標為 subset_generated_*；history.validation_generation 保存 scope、樣本數、
  subset IDs。全量輪次保持 generated_*，獨立 evaluate 不套用生成子集。
  subset_* 不可作 checkpoint selection；若選 generated_*，每輪強制全量，避免混用不同範圍。
- song_cache_size／validation 政策不納入 optimizer 精確續訓 metadata 的 options 比對，
  可對既有 checkpoint 套用；資料／模型／batch／optimizer horizon 等原相容性檢查保持。
  run.json 仍記錄政策。舊程序不會熱更新，未停止或重啟使用者的訓練。

真實資料測試使用 batch=64、相同前 192 個 TRAIN 視窗連續走兩次，無 profiler、
無 GPU 工作／optimizer 更新，sample IDs 完全一致。
舊快取第二次遍歷每 batch 讀取 1.864 秒，新快取 0.150 秒（讀取階段約 12.5 倍）；
增強／編碼仍約 0.23～0.25 秒。第一次載入仍須解析，不能將讀取加速當作全訓練加速。
結果保存 artifacts/speed_fix/cache_report.json。
159 項 Python 測試通過，涵蓋快取跨 epoch 重用、instance 隔離、來源變更、
固定生成子集跨 batch 切法一致、週期全量、獨立 evaluate、續訓權重／RNG 一致。
未啟動完整訓練；尚無完整 epoch 改善幅度的實測結果。
另提供 configs/pipeline_roll_resume.json，保留目前 batch=64／80 epochs，
以原 output_dir 與 last.pt 續訓；已確認 checkpoint 存在，但未執行此續訓指令。

## 正式訓練 epoch 9 的解碼對照（2026-12-19）

使用者已將兩版 batch 改為 16。兩個 last.pt 在 epoch=9、step=5175 時保存副本到
artifacts/epoch9_retest/，避免訓練繼續覆寫。使用相同固定 64 個 VALID sample IDs、
原 run.json 中的前處理／humming 設定，在同一 checkpoint 比較 argmax 與 sampling T=0.8。
僅推論、無 optimizer 更新，未更改或停止正在執行的訓練。

| 表示法／解碼 | 音符 F1（macro） | 生成音符總數 | Codec 參考音符總數 | 完全無音片段 |
| --- | --- | --- | --- | --- |
| PR／argmax | 0.0000% | 25 | 3667 | 41/64 |
| PR／sampling T=0.8 | 1.4052% | 2152 | 3667 | 0/64 |
| Roll／argmax | 1.9398% | 58191 | 3949 | 0/64 |
| Roll／sampling T=0.8 | 1.4955% | 114113 | 3949 | 0/64 |

兩版 argmax F1 與既有 epoch 9 訓練紀錄一致。PR 抽樣可緩解不出新音的症狀，
但不能由此推論音樂品質或 humming 跟隨能力已改善。Roll 過度起音持續，
argmax 約參考的 14.7 倍音符；抽樣增至 28.9 倍且 F1 下降。
這是兩份目前模型權重的解碼對照，不是重新訓練／完整重現原 PR。
抽樣只用 seed=0，各 32-sample batch 重設相同 seed，未量測跨 seed 變異。
Note F1 仍以各自 codec 解碼為 reference、精確 pitch/onset/offset、忽略 velocity，
不能將兩表示法的參考音符數或 F1 視為同一 raw MIDI 保真度指標。
完整 metrics、各樣本音符／聲部數與 token/state counts 在 report.json；
重現：PYTHONPATH=. backend/.venv/bin/python artifacts/epoch9_retest/retest.py。

## GPU learning-rate／類別權重短程對照（2026-12-19）

使用者要求檢查生成退化是否來自 LR 等參數，未修改正式訓練設定或 checkpoint。
兩版皆從同一份 epoch 9／step 5175 checkpoint 還原模型、AdamW moments、scheduler 與 RNG。
每個候選使用同一批 512 個真實 TRAIN 視窗（epoch 10 的抽 B、增強與模擬 humming），
batch=16，128 次 optimizer 更新，即重複遍歷這個小池 4 次，不代表完整 epoch 或從頭重訓。
warmup 已於 step 500 結束，保留原 cosine horizon=46000；LR 試驗改 base_lr，
有效 LR 隨既有排程縮放，128 步後約為 base_lr 的 97.28%。

前述固定 64 個 VALID 視窗分成 32 個篩選、32 個確認；確認片段不參與候選挑選。
全部候選在 GPU 上分別測 argmax 與 T=0.8 sampling（seed=0）。
PR 候選依篩選片段 sampling note F1 挑選，roll 依 argmax note F1 挑選。
下表為各組相同 128 步之後，32 個篩選片段的 macro note F1：

| Base LR | PR argmax | PR sampling | Roll argmax | Roll sampling |
| --- | --- | --- | --- | --- |
| 3e-5 | 0.000% | 1.448% | 2.036% | 1.319% |
| 1e-4 | 0.000% | 1.501% | 1.873% | 1.380% |
| 3e-4（原設定） | 0.262% | 1.794% | 1.898% | 1.372% |
| 1e-3 | 0.379% | 1.396% | 1.668% | 1.404% |

Roll 的 argmax 音符數分別為 codec 參考的 12.92／12.24／12.51／17.82 倍，
單純改 LR 尚未解決過度起音。PR 篩選選到原 LR=3e-4，但在另 32 個確認片段，
sampling F1 從原 checkpoint 的 1.571% 變成 1.460%，argmax 仍為 0%。

另外固定 roll LR=3e-4，將 [OFF,ONSET,SUSTAIN] 權重從 [1,287.13,141.76]
改為平方根 [1,16.94,11.91] 或等權重 [1,1,1]，各自同樣從原 checkpoint 還原後訓練 128 步。
兩者的 argmax 均在 32 段中完全不出音，note F1=0%，state accuracy 卻為 98.95%。
平方根 sampling 的 note F1=1.813%、音符數為參考 9.98 倍；
等權重 sampling 的 F1=0.756%、音符數為參考 1.28 倍。
這證實密度對 state weights 敏感，不能只看 loss、state accuracy 或音符總數選參。
對不同權重的試驗，另統一以原 state weights 算 canonical validation loss，
也計算等權重 validation loss，避免將不同 loss 定義的數字直接比較。

結果、候選 settings、train／validation sample IDs、GPU 記憶體峰值與指標存於
artifacts/optimization_probe/report.json；run.py 可重現 10 組候選，confirm_control.py
補做原 LR 的相同更新次數確認組。診斷用候選權重另存，不是可續訓的正式 checkpoint。
這是單個起點／單 seed 的短程續訓診斷，不能排除從頭訓練時 LR／warmup 的影響，
也不能將子集上的改善當作正式泛化或音樂品質結論。

Roll 的額外相同更新數控制組已完成：另 32 個確認片段，原 LR=3e-4 的 argmax
note F1=1.874%、音符數為參考 12.59 倍；低 LR=3e-5 為 2.213%、13.06 倍。
降低 LR 對這份短程續訓的確認 F1 有小幅改善，但沒有修正密度，且仍遠低於可用生成品質。
低 LR 的 canonical CE=4.117，原 LR 控制組=4.010，亦再次顯示 prefix CE 與生成 F1 不一致。
沒有據此直接修改正式 LR；易讀摘要另存 artifacts/optimization_probe/summary.md。

## TRAIN／validation 與乾淨哼唱對照（2026-12-19）

使用者要求確認退化是否也出現在訓練資料，並關掉哼唱退化測試。
兩版均使用固定 epoch 9 checkpoint，在 GPU 評估 32 個 TRAIN 與相同固定子集的前 32 個 VALID。
TRAIN 由 epoch 9 的 raw 視窗中選取，配合 VALID 的 2／4 小節缺口數量分布；
兩組歌曲不相交。兩個 split 都使用相同 evaluation policy（無 MIDI 增強、sigma=1），
避免將 train augmentation／隨機退化強度差異誤判為過擬合。
TRAIN 是已見歌曲／視窗，並非宣稱每個未增強 token 組合都與某次訓練輸入完全相同。

同一 raw sample 比較 humming.enabled=true 與 false；false 使用 clean-grid-v1、sigma=0，
並關閉不隨 sigma 縮放的移調退化。程式逐樣本斷言兩邊 labels／music input 相同，
clean metadata 的 source／sigma 正確，只有哼唱條件改變。
這裡關閉的是合成哼唱退化，不是移除 humming 條件，也不是停用 HumTrans CNN。

固定權重、argmax 的子集結果：

| 模型／split | 退化開啟 F1 | 退化關閉 F1 | 關閉後音符數／參考 |
| --- | --- | --- | --- |
| PR／TRAIN | 0.000% | 0.000% | 11／1809 |
| PR／VALID | 0.000% | 0.000% | 17／1807 |
| Roll／TRAIN | 1.978% | 2.134% | 23531／1919（12.26 倍） |
| Roll／VALID | 1.815% | 1.779% | 24077／1936（12.44 倍） |

生成退化同樣發生在 TRAIN；乾淨 humming 仍未解決。
因此不能只以「TRAIN 很好但 VALID 很差」的典型過擬合解釋，也不能將噪聲視為唯一原因。
這不排除另外存在泛化落差，更不能由小子集排除所有過擬合。
另記錄 k=0／25%／50%／75% 的 prefix CE，作為固定時間位置診斷；這些位置
可能偏向拍點／起音，不能把四點平均視為全格點積分 loss。

也建立短程續訓對照：兩個分支均還原原 checkpoint 的模型、optimizer、scheduler、RNG，
同一批 512 TRAIN 視窗、batch=16、LR=3e-4、128 次更新，只切換 humming.enabled。
兩邊保留相同 MIDI 增強及 hum_dropout=0.15，並斷言訓練 labels／music input 相同。
完整指標與 sample IDs 保存在 artifacts/humming_ablation/report.json，run.py 可重現；
正式設定及 checkpoint 未修改，未執行完整無退化重訓。

128 步續訓後，以相同乾淨 VALID humming 比較：PR 的 argmax F1 兩邊均為 0.262%，
sampling 從退化訓練控制組的 1.111% 到乾淨訓練的 1.531%；
roll 的 argmax 從 1.900% 到 1.918%，sampling 從 1.427% 到 1.382%。
乾淨訓練的 roll argmax 仍產生 24099／1936 顆音（12.45 倍），
因此不能把小幅 loss／F1 變動當作已修正生成退化。
這是現有權重的短程適應，不代表從頭無退化訓練的結果；僅單 seed、子集驗證。
完整結果已確認完成，易讀摘要存於 artifacts/humming_ablation/summary.md。


## PR 完整 VALID 解碼比較（2026-12-20）

本批只新增 artifacts/pr_full_valid_decoding_v1 的評估腳本、協定與產物，沒有 optimizer 更新、正式解碼變更或部署。固定 runs/modular_fullmask_token/best.pt（epoch61／step35075），沿用該輪 run.json 的設定；目前 configs/pipeline.json 已指向另一輪 no_humming_dropout 訓練，故未使用其新設定。既有程序未停止。

完整 VALID：1,104 視窗、83首歌／group，batch16；同一 condition 比較 argmax 與 sampling T=.8、seeds0/1/2。整體 macro Note F1 為30.533%對26.204%（sampling平均）；旋律39.572%對32.850%，伴奏26.081%對22.985%。argmax相對sampling平均的整體差異+4.328個百分點，2,000次歌曲group成對bootstrap的95%區間為+3.596至+5.107；不代表跨訓練seed的不確定性。

argmax音符密度0.766，sampling平均0.915；所有組別均無整段空白。各聲部micro note precision與recall均為argmax較高，但伴奏密度僅0.703（sampling平均0.881），缺音仍在。2／4小節缺口的整體F1均為argmax較高。這支持此固定checkpoint以argmax作重建基準，不能視為真人音訊、編輯意圖或主觀聽感的結論。

檢查：全量唯一ID覆蓋、checkpoint資料／split／humming provenance、逐batch與既有generated_metrics一致、可見A/C不變、正式best／last checkpoint及hum2edit程式／目前config的SHA256前後一致。16視窗smoke與5項合成metric語意檢查通過。輸出4組比較片段共20個局部B MIDI，全部音符讀回一致；另合成reference／argmax／sampling_seed0共12個WAV，非靜音及無PCM削波檢查通過，未做人耳聆聽評分。

參考為PR codec解碼標籤，exact grid pitch/onset/offset、忽略velocity；不是raw MIDI保真度。範例按差異極端值與中位差異挑選，不是隨機品質樣本。詳細表格、誤差區間、音訊連結與重現方式見 [完整摘要](../artifacts/pr_full_valid_decoding_v1/summary.md)。
