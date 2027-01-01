# Hum2Edit 實作計畫

日期：2026-12-18  
狀態：分批實作中；各階段文字仍是驗收目標，不能當成全部已完成功能。

2026-12-19：階段 1 首批 `MidoMidiIO` 與和弦契約已完成；差異與驗證見 [PR 差異紀錄](pr_differences.md)。
第二批已完成官方 POP909 下載、Pop909DataModule、ContextBuilder、角色與延音契約，以及真實 prepare／96 筆樣本驗證。
詳見 [POP909 資料層](pop909_data.md)。
第三批已完成兩種正式 tokenizer、獨立 inputs/labels/masks 與 batch collate；全 1,104 個 validation 視窗完成無模型編解碼診斷。
第四批已完成階段 3：共同 raw-note 增強、連續參數化哼唱、fit.json 載入接口與真實 batch 接線，見 [哼唱基準](humming.md)。
第五批已接上兩種雙向模型、正確前綴 teacher forcing、POP909 CE、optimizer／scheduler、完整 checkpoint 與逐格生成。
第六批已完成 MIDI-only 原曲替換、有限視窗／角色映射、局部拍點哼唱對齊、寬鬆邊界合併及記憶體／序列化後驗證。
使用者指定本批先不跑新訓練；兩版既有 checkpoint 的 CLI／HTTP 驗收見 [PR 差異紀錄](pr_differences.md) 最新條目。兩版 codec 詳見 [表示法規格](representation.md)。
2026-12-19 最終訓練策略：保留原 PR 由左到右逐格填回；使用者確認先以正確前綴 teacher forcing 訓練下一格，取代先前模型生成前綴的規劃。
後續每批實作都必須同步更新 `docs/pr_differences.md`，記錄已改動行為、原因、驗證與限制。

2026-12-20 更新：現行訓練已採完整 B 遮罩、所有有效 B 格同時監督；下方下一格 teacher forcing 文字為歷史規劃。
可選 `L_style` 已實作：四 stream 沿用原 PR 公式，ROLL 採音軌起音音級集合擴充；預設仍為 CE-only。
檢查結論、差異、排程、啟用方式與限制見 [style_loss.md](style_loss.md)。

## 1. 本次採用的設計

### 2026-12-18 更新：兩種表格表示法實驗

使用者決定保留 **PR #1 四 stream 表格 baseline** 與 **多軌逐音高狀態 piano roll**；REMI 暫不納入。
PR 參考 commit 固定為 `20cac7311fbb3d6362c22ff82b494245bc86b71c`。
下列四 stream 與 ModelSpec 預設僅描述 baseline；piano roll 另定 embedding、輸出 heads、loss 與版本，
保留雙向上下文與獨立哼唱條件路徑。兩版共用歌曲 split、視窗、哼唱條件與音符評估。
兩版規格及限制見 `docs/representation.md`；初步無模型來回轉換實驗見 `experiments/representation_roundtrip/README.md`。
這份初步實驗未完成正式 tokenizer、真實 POP909 驗收或模型相容性檢查。

- 模型以原本的**雙向 Transformer**為主：獨立哼唱編碼、cross-attention、四條 stream 的遮罩預測。
- 四條 stream：melody、bass、harmony、velocity；以 16 分音符為一格。
- 不新增 causal decoder；採用同一時間格點上的正確前綴 teacher forcing，不建立右移的 decoder 序列。
- Tokenizer 初始輸入為 A／MASK B／C 與哼唱條件；engine 訓練時只揭露正確前 k 格並預測下一格，推論則填回模型生成前綴。當前格與未來答案維持 MASK；generate 不接 labels。
- 訓練樣本來自 POP909。訓練目標為 `L = L_CE_POP909 + lambda(progress) * L_style`，先關閉風格項建立基準。
- **不提供真人哼唱 loss，也不將 HumTrans 樣本送入 optimizer 訓練。**
- HumTrans TRAIN 可用於建立真人誤差庫；VALID／TEST 僅供監看與評估。推論可接收真實哼唱。
- 所有資料先按歌曲／旋律群組切分，再切視窗，避免同曲不同演唱者跨 split。

目前預設 ModelSpec：

```json
{
  "representation": "grid16-four-stream-v2",
  "decoding": "masked-prediction",
  "architecture": "v3-ah-bidirectional"
}
```

兩種 tokenizer 與詞表已有實作；架構名稱仍不能當成實際模型或舊 checkpoint 相容性的證明。
根目錄 `Hum2Edit_Coding_Agent_Spec.md` 仍含早期 Encoder–Decoder 草案；本次實作以使用者最新決定、本計畫與 `docs/modular_architecture.md` 為準。

## 2. 現況與缺口

| 項目 | 目前狀態 | 接下來要補什麼 |
|---|---|---|
| CLI／訓練／推論／評估主流程 | 已有調度程式 | 真實 adapters 與端到端驗收 |
| Runtime | 已接真實 data／模型與 MIDI-only 對齊／合併／integrity | 音訊 port、前端原始 bytes 保留與瀏覽器驗收 |
| DiagramBatchBuilder | 真實增強／連續哼唱／編碼已接線，獨立子 seed 與固定 eval 政策 | 真人誤差移植 |
| 模型、loss、checkpoint | 已有兩版雙向網路、正確前綴下一格 CE、AdamW、完整 epoch 邊界續訓 | 正式訓練與跨環境驗證 |
| MIDI／資料集 | 已有資料層與局部合併；保護不相交音符／原始事件，跨界音與直接 CC64 尾音可變 | 更廣泛控制器／音訊／前端整合 |
| Tokenizer | 兩版 codec 已接模型，roll 有 TRAIN-only 類別平衡；PR 有明確聲部路由 | 正式泛化驗證 |
| 真人誤差庫 | 尚未實作 | 建庫、版本化、查詢與誤差移植 |
| 生成 API | 原始 MIDI 檔 HTTP 生成已驗證；附邊界政策／影響數 headers | 前端 parse/encode 原檔事件損失問題與實際瀏覽器流程 |
| HumTrans | 有既有轉譜程式與本機權重檔 | 驗證載入與真實音訊轉譜，再封裝成 port adapter |
| 測試 | 第五批 132 個 Python 測試；第六批 126 個非訓練測試通過，另有既有權重的整曲 MIDI／CLI／HTTP 驗收 | 正式訓練、CUDA、音訊與前端驗收 |

流程測試使用替身；資料層另有真實 POP909 檢查。這些仍不能證明模型能生成音樂或轉譜權重品質。

## 3. 目標資料流

### 訓練

```text
POP909 → 分歌 → 取樣 A/B/C
  → 可選同步 MIDI 增強
  → 抽出增強後 B 的旋律
  → 參數化模擬／真人誤差移植
  → 編碼 A/MASK B/C、哼唱條件與獨立 labels
  → 隨機選取填回進度 k，由獨立 labels 複製正確前 k 格
  → 雙向 Transformer（A／正確前綴／剩餘 MASK／C）
  → 下一格預測（兩側上下文可見）
  → POP909 CE ＋ 可選風格 loss
  → 更新參數與儲存 checkpoint
```

### 真人誤差庫

```text
HumTrans TRAIN 音訊與配對 MIDI
  → 音高／有聲／起音追蹤
  → 與配對 MIDI 對齊
  → 移除整段移調量，擷取逐音殘差
  → 儲存誤差庫
  → HummingConditionBuilder 查詢並移植到 POP909 旋律
```

誤差庫建構可以使用配對 MIDI 標註；使用者推論時的對齊只能使用可見上下文與選定區間，不能讀取乾淨 B 作答案輔助。

### 推論

```text
原始 MIDI ＋ 選定 B ＋ 哼唱 MIDI／音訊
  → 建立可見 A/C
  → 哼唱轉譜與對齊
  → 與訓練一致的編碼
  → 雙向模型生成 B'
  → 解碼、合併、完整性檢查
  → 輸出 MIDI
```

## 4. 實作階段與驗收

### 階段 0：盤點原模型與確定表示法

**工作**

1. 找到原始 v3／v3_AH 程式、模型設定、詞表與 checkpoint；若尚未提供，記錄缺件，不自行宣稱已重現原模型。
2. 核對原圖的 ×8 blocks、hidden size、heads、哼唱特徵、cross-attention gate、和弦條件與輸出 heads。
3. 明確定義 melody／bass／harmony／velocity 的編碼。尤其 harmony 如何保存同時發聲的多音，不能直接當作單一音高。
4. 定義 REST、HOLD、MASK、PAD、四 stream 詞表、音域、力度 bins、量化與跨格延音規則。
5. 核對現有 Note／TrainingExample 契約；若原模型需要和弦／調性，新增明確欄位與同步移調規則，不能只放在未定義的 payload 裡。
6. 若需重寫原模型，先寫出比對規格；不藉模組化改成另一種網路。

**交付**：`docs/representation.md`、原模型相容性清單、實際模型設定檔。

**驗收**：每一條 stream 的語意與詞表均可解釋；能列出舊權重可重用與不可重用之處。未確認的超參數不得標為原始設定。

### 階段 1：MIDI 與資料集基礎

**負責模組**：MidiIO、ContextBuilder、MelodyExtractor、DataModule。

**工作**

1. 實作 MIDI 讀寫、tempo map、小節邊界與 beats 座標轉換。
2. 保存原始事件與 metadata，明確判定 POP909 的 melody、bass、harmony 與其他軌道角色。
3. 建立固定 split manifest；同曲、同旋律的多版本共用 group ID。
4. 取樣視窗與 2／4 小節缺口，分開可見 context 與乾淨 target。
5. 回傳 `Batch(tuple[TrainingExample, ...], weight)`，先不做 tokenization。

**交付**：建議置於 `hum2edit/adapters/midi.py`、`datasets.py`，以及可重現的 split manifest。

**驗收**：真實 MIDI 可讀寫；跨邊界音符的可見部分處理正確；context 無乾淨 B；split 無群組重疊。

### 階段 2：兩種表格 tokenizer

**負責模組**：Tokenizer。

**工作**

1. 依階段 0 的規格實作 16 分格點化與四 stream 編解碼。
2. 分開模型 inputs、哼唱 features、乾淨 labels、padding mask、target-position mask 與 supervision mask。
3. Tokenizer 對 B 的初始輸入全部遮罩，保留 A/C；哼唱條件以獨立路徑編碼。階段 4 的填回由模型／engine 在獨立副本上完成，不改 tokenizer labels 隔離契約。
4. 解碼只回傳局部 B'，保持與原曲一致的拍點座標及缺口長度。
5. HumTrans 評估標籤僅供旋律指標使用，不能變成四 stream 訓練答案。

**交付**：建議置於 `hum2edit/adapters/tokenizer.py`、具明確欄位的 tensor batch 契約。

**驗收**：可表示的格點 MIDI round-trip 一致；一般 MIDI 的量化誤差符合規格；HOLD／REST／PAD／MASK 不混用；改變乾淨 B labels 不會改變模型輸入。

### 階段 3：MIDI 增強與參數化哼唱基準

2026-12-19 已完成此階段基準；使用預設 θ 並保留 fit.json，尚未實際 fitting。見 [humming.md](humming.md)。

**負責模組**：MidiAugmenter、HummingConditionBuilder、DiagramBatchBuilder。

**工作**

1. 同步移調 A/B/C 與已啟用的和弦／調性；候選範圍依原圖為 −5 至 +6 半音，排除超出詞表音域的值。
2. 依原圖實作力度 0.8 至 1.2 倍縮放，處理取整與合法 MIDI 範圍；不把力度縮放解讀成速度改變。
3. 增強必須先於抽旋律與 token 編碼；只作用於 POP909 TRAIN。
4. 先實作可重現的參數化哼唱模擬。噪聲種類、範圍與原方法有差異時須記錄。
5. 建立實際 factory，注入依賴，讓 Runtime 自動建立 DiagramBatchBuilder。
6. 在 CLI 上跑一批真實資料，記錄增強前後與最終編碼結果；不只呼叫 builder 單元測試。

**交付**：建議置於 `augmentations.py`、`humming.py`、`factory.py`。

**驗收**：同 seed 可重現；變更 epoch 可改變訓練樣本；驗證不做 MIDI 增強；旋律、伴奏及條件保持同調；真實 CLI 確實經過 builder。

### 階段 4：雙向模型與最小可訓練系統

**負責模組**：ConditionalInfillingModel、LossComposer、TrainingEngine、Checkpoints。

**工作**

1. 優先封裝原模型；沒有原始程式時按已確認規格實作雙向 self-attention、獨立哼唱 encoder、cross-attention 與四輸出 heads。
2. 實作只在有效監督位置計算的 POP909 CE；逐格訓練只監督下一格，正確排除 padding、已填前綴與尚未輪到的位置。
3. 先設定 style weight 為 0；不新增真人 loss 或真人監督分支。
4. 實作 optimizer、scheduler、train/eval mode、gradient clipping 與固定亂數控制。
5. Checkpoint 保存模型、optimizer、scheduler、RNG、ModelSpec、詞表與前處理／split 版本，以及前綴訓練／抽樣／合法性策略版本。
6. 先以 1–4 個視窗測 overfit，再訓練小型歌曲子集。此 smoke test 可關閉增強，但須獨立標示設定。
7. 保留原 PR 由左到右逐格填回生成；訓練加入相同的部分填回狀態，仍使用雙向 self-attention，不新增 causal decoder。
8. 實作正確前綴 teacher forcing 與兩分支生成合法性處理，詳見下節；記錄 argmax／sampling、temperature、seed 與策略版本。

#### 2026-12-19 最終決策：正確前綴 teacher forcing（已實作）

歷史紀錄：此決策已由2026-12-20使用者選定的 full-mask／full-gap supervision 取代。
目前正式引擎不揭露訓練前綴；下列舊策略僅保留為歷史與 prefix 診斷工具的說明。

使用者確認先用正確答案填前 k 格，預測下一格；取代先前「模型無梯度生成前綴」的規劃。
保留雙向 self-attention 與逐格推論，不新增 causal decoder。

1. Tokenizer 初始 B 全 MASK，labels 獨立保存；每筆均勻抽 `k ∈ [0,L−1]`，engine 在獨立 music 副本上只揭露正確前 k 格。
2. 一次有梯度 forward，只在第 k+1 格與 supervision_mask 的交集計算 CE；當前及未來答案不可見。這是明確允許的訓練前綴揭露，不再聲稱所有乾淨 B 都不能進入訓練輸入。
3. `target_mask` 始終代表完整 B，供完整哼唱記憶定位；prefix_mask 與 select（下一格 mask）分開，PAD 另用 valid_mask。剩餘位置由 target_mask & ~prefix_mask 推得。
4. PR 同時預測四 streams；roll 同時預測三角色／128 音高的 state 與 ONSET-only velocity。roll 可使用 TRAIN-only 逆頻率 state CE，保存校準視窗 IDs、counts 與實際 weights。
5. 訓練 k 與哼唱 dropout 使用分離、可還原 RNG；validation k 由固定 evaluation_seed／sample ID 決定，與 train RNG 無關。
6. 推論不讀 labels，從全 B MASK 開始逐格重新 forward，加入生成前綴；共用孤立 HOLD／SUSTAIN 與起音力度合法性規則。
7. 訓練每批只需一次 forward；生成仍需 L 次。validation 分開記錄正確前綴 CE、全 MASK CE 與完整逐格生成的 note／正狀態指標，避免 teacher-forcing 分數掩蓋生成錯誤累積。
8. Checkpoint 保存 correct-prefix-next-frame／rollout 策略版本、詞表、有效 θ、資料／split 指紋、optimizer／scheduler 與全部 RNG；舊整段 MASK checkpoint 不能靜默當作完整續訓。
9. 限制：推論使用模型前綴，與訓練正解前綴仍有 exposure bias。模型生成前綴的混合訓練留待後續依 free-running 結果決定，初版未實作。

新增驗收：固定 k／哼唱，改動當前與未來 labels 不改 inputs；只有前綴 labels 可影響 inputs；
A/C 不變；未揭露 B 保持 MASK；loss 只監督下一格有效欄位；k=0 與 k=L−1 均可訓練。
生成拒絕非全 MASK 的初始 B。gate 初值為 0 時先驗證 gate 梯度，更新後再驗證哼唱 encoder 梯度。

**交付**：建議置於 `hum2edit/models/bidirectional.py`、`adapters/engine.py`、`losses.py`、`checkpoints.py`，以及訓練／推論共用的逐格 rollout helper。

**驗收**：小樣本 loss 明顯下降且可重建；padding 不影響 loss；模型確實使用 B 兩側上下文；哼唱路徑可得到梯度；續訓與不中斷訓練在預定容差內一致；不相容權重明確拒絕。

### 階段 5：真人誤差庫與移植

**負責模組**：新增 HummingErrorBank，供 HummingConditionBuilder 使用。

**工作**

1. 讀取 HumTrans TRAIN 音訊與配對 MIDI，實作音高追蹤、對齊與有效樣本篩選。
2. 擷取相對音高偏差、起音／時長、無聲／換氣等殘差，移除整段偏移。
3. 保存來源 sample ID、split manifest、提取器版本、單位與無效原因。
4. 依原方法定義長度配對／候選選取與重採樣，將誤差模式移植到 POP909 乾淨旋律。
5. 讓 HummingConditionBuilder 支援 `parametric`／`error_bank`／`mixed` 策略；機率與參數寫入設定，不寫死在模型內。
6. VALID／TEST 不擴充誤差庫，固定條件產生政策。

**交付**：建議置於 `hum2edit/adapters/error_bank.py`、離線建庫工具、誤差庫 manifest。

**驗收**：可追溯每筆誤差來源；無 VALID／TEST 洩漏；移植後長度與音域合法；可視化與抽樣聆聽符合擷取的偏差；全程不產生真人監督 loss。

### 階段 6：真實 MIDI 推論與前端串接

**負責模組**：HummingAligner、HummingTranscriber、MidiMerger、IntegrityValidator、factory。

**工作**

1. 先使用已轉譜的 humming MIDI，跑通 source → alignment → model → merge → output。
2. Alignment 只能使用哼唱、選定區間及可見 A/C；不得使用原 B 的旋律標註對齊。
3. 依使用者確認的寬鬆契約合併：B 內原音移除；A→B 音在 B 起點截短、可由 B′ incoming tie 接續；原 B→C 尾音與橫跨 A/B/C 的原 C 尾音不補回。不相交音符及非音符事件仍保護。
4. 在記憶體合併後、寫出再讀回後分別檢查完整性。
5. 再驗證並包裝既有 Dynamic HumTrans，串接 audio → MIDI → 同一推論流程。
6. 用前端 remote 模式實測上傳、選段、生成、播放、下載與失敗回報。

**交付**：可配置的實際 runtime factory，以及至少一組音訊／MIDI 端到端範例。

**驗收**：輸出為有效 MIDI；B′ 新起音位於選定區間；不相交音符／事件與其符號 CC64 發聲狀態保留；跨界音及直接踏板尾音差異列報告；沒有乾淨 B 對齊洩漏；模型未就緒時不回傳假生成結果。

2026-12-19：MIDI-only 部分已實作，含兩版既有權重的真實檔案 CLI 與 HTTP 驗收。本批無新訓練。
音訊 port 與前端瀏覽器原始 bytes 保存／下載仍待實作，不能將 HTTP 通過視為前端全流程已完成。

### 階段 7：評估、消融與可選風格 loss

**負責模組**：Evaluator、LossComposer、實驗設定與報告。

**工作**

1. 固定 evaluation manifest 與 seeds，分開報告模擬哼唱、真人哼唱與 POP909 重建結果。
2. 評估 melody／accompaniment note F1、旋律遵循度、節奏／和弦指標與區間外保留率，明確定義分母及量化容差。
3. 真人 HumTrans 缺少伴奏標註時，不計算不存在的伴奏 ground-truth 指標。
4. 做四組主要消融：參數化模擬；參數化＋MIDI 增強；誤差庫混合；誤差庫混合＋MIDI 增強。固定其餘條件並記錄多 seed 結果。
5. 以正確／移除／錯配哼唱檢查條件敏感度；不能只看程式是否執行 cross-attention。
6. 核心基準穩定後才加入可微風格 loss，單獨比較 style on/off。
7. 只以 VALID 選模型，方法確定後才做最終 TEST；不靠 TEST 調噪聲或權重。

**交付**：獨立實驗設定、指標 JSON、可重現命令與失敗案例。

**驗收**：所有結果可追溯到 checkpoint、資料版本與 seed；能分辨增強、誤差庫與風格項各自的影響；不將重建成績直接解讀成理解使用者編輯意圖。

## 5. 建議執行順序

```text
0 原模型／表示法盤點
  → 1 MIDI／分歌與視窗
  → 2 tokenizer
  → 3 增強／參數化哼唱／實際 factory
  → 4 雙向模型／CE／小樣本 overfit
  → 5 真人誤差庫
  → 6 MIDI／音訊端到端與前端
  → 7 消融／風格 loss／正式評估
```

完成階段 4 後即可先用 humming MIDI 驗證階段 6 的推論，不必等誤差庫完成才確認合併與模型能否共同運作。

第一個可用里程碑是：**少量 POP909 真實資料 → 實際 DiagramBatchBuilder → 雙向模型訓練 → 儲存／載入權重 → 生成 B' → 匯出 MIDI**。
第一版不以誤差庫或風格 loss 為前置條件；先建立能量測的基準，再加入它們。

## 6. 開始實作前要確認的資源

- 原始雙向 Transformer 程式／設定／詞表，以及欲沿用的 checkpoint 路徑。
- POP909 與 HumTrans 的實際資料根目錄、配對 MIDI、授權與 split 資訊。
- MIDI／張量處理環境、可用 GPU／記憶體及訓練輸出目錄。
- 既有 HumTrans 權重是否能載入、前處理是否一致；檔案存在不代表已驗證可用。

未取得某項資源時先完成不依賴它的部分，將缺件記錄為具體限制，不用替身結果宣稱模型可用。

## 7. 完成判準

- [x] 正常 train 指令使用真實 DataModule、DiagramBatchBuilder 與雙向模型（兩版小型 CLI smoke 已驗證，非正式完整訓練）。
- [ ] MIDI 增強與哼唱模擬可獨立開關，設定與 seed 被記錄。
- [ ] 誤差庫只由 HumTrans TRAIN 建立，可追溯且可重現。
- [ ] 沒有真人哼唱 loss，也沒有真人樣本被當成一般 CE 訓練資料。
- [x] checkpoint 支援相容性檢查與完整 epoch 邊界續訓（CPU 精確重現；尚未驗證 CUDA）。
- [ ] humming MIDI 與真實音訊均可走通前端生成流程。
- [x] B′ 輸出有效 MIDI，按寬鬆邊界契約通過記憶體與序列化後檢查；未作合成器音訊／人工聆聽驗收。
- [ ] 模擬／真人結果分開報告，消融實驗有固定設定與明確分母。
