# 與流程圖對齊的模組化主程式與接口

模型以第一張流程圖的原始 v3_AH 雙向 Transformer 為主，保留獨立哼唱編碼、cross-attention 與四 stream 輸出。
第二張圖只用來整理選取區段、哼唱轉譜／對齊、上下文建立與 MIDI 合併的操作流程。
MIDI 增強、誤差移植與風格 loss 可分別配置；真人哼唱保留於誤差庫、評估及推論，不提供獨立監督訓練分支。
本階段完成訓練、推論、評估的流程調度、批次建構順序，以及前端生成 API 的串接契約。
已實作兩版雙向模型、正確前綴下一格訓練、CE、完整 checkpoint、逐格生成與 POP909 評估。
已實作 humming MIDI 局部拍點對齊與原曲合併／寬鬆邊界驗證；CLI／HTTP 原始檔案流程已通過。
音訊 port 與前端原始 bytes 保留／瀏覽器全流程仍待處理。
Tokenizer 已提供 PR 四 stream v2 與多軌 piano roll v1、分離的 inputs/labels/masks 與 NumPy batch collate，詳見 [representation.md](representation.md)。
下文四 stream 架構描述主要適用 PR baseline，roll 需要各 role/pitch 的 state 與 velocity heads。
資料層已提供 Pop909DataModule、BeatContextBuilder 與 TrackMelodyExtractor；共同增強與連續哼唱基準已接線，見 [humming.md](humming.md)；使用方式與真實資料驗證見 [pop909_data.md](pop909_data.md)。
2026-12-19 新增獨立的 `hum2edit.adapters.midi.MidoMidiIO`，提供 PPQ MIDI 事件保存與音符視圖；
和弦契約預設關閉，詳見 [MIDI 層](midi_io.md) 與 [PR 差異紀錄](pr_differences.md)。
測試中的 substitutes 只驗證主流程，不能作為實際模型或品質評估。

## 入口與依賴方向

```text
main.py / python -m hum2edit       React App
             │                       │
        hum2edit/cli.py         MusicService interface
             │                       │
             │                  remote adapter
             │                       │
             │               POST /api/generate
             │                       │
             └────── workflows.py ────┘
                         │
                      ports.py
                         ↑
              concrete adapters（待實作）
                         ↑
                  runtime.py 注入
```

- `domain.py`：不可變資料契約與基本不變量，不依賴 PyTorch、MIDI 套件或 HTTP。
- `ports.py`：各底層模組必須提供的 `Protocol`；不在此實作演算法。
- `runtime.py`：唯一組裝點，未配置的 port 為 `None`。一次列出缺少模組。
- `workflows.py`：真正的主程式邏輯，CLI 與 API 共用。
- `backend/pipeline_api.py`：上傳限制、參數轉換、非同步調度、錯誤與檔案生命週期。
- `app/src/services/`：前端契約、遠端傳輸、錯誤處理及獨立 mock。
- `backend/server.py`：註冊新 router；既有 HumTrans 轉譜功能仍由現有 adapter 負責。

PR 分支依原始 SA→閘控 CA→FFN 實作；在 chord=none／無 PAD／同權重條件，四 heads logits 與原 PR 完全相同。
新增 PAD embedding、前綴訓練與 metadata 使舊 checkpoint 不相容，明確拒絕直接載入。
兩版已有小型真實 TRAIN 視窗實驗與本機 checkpoint，不代表正式完整訓練或使用者生成品質。

## 流程圖與模組對應

| 流程圖區塊 | Port / 實作 | Runtime 欄位 |
|---|---|---|
| Original MIDI → A / MASK B / C | ContextBuilder.build + Tokenizer.encode | context_builder、tokenizer |
| Dynamic HumTrans | HummingTranscriber.transcribe | humming_transcriber |
| Alignment | HummingAligner.align | humming_aligner |
| POP909 / HumTrans、切分與取樣 | DataModule | data |
| MIDI 增強 → 抽旋律 → 模擬哼唱 → 編碼 | DiagramBatchBuilder | batch_builder |
| 同步移調、力度縮放（可選） | MidiAugmenter | midi_augmenter |
| Extract Melody from B | MelodyExtractor | melody_extractor |
| Augmentation → Simulated Humming | HummingConditionBuilder | humming_condition_builder |
| 雙向 Transformer ＋ 哼唱 cross-attention ＋ 四 stream heads | ConditionalInfillingModel | model |
| POP909 CE、可選風格 loss | LossComposer | loss_composer |
| Generated B → Edited MIDI | MidiMerger | midi_merger |

ContextBuilder 建立不含乾淨 B 的 A/C；Tokenizer 才建立 MASK tokens。
音樂以 16 分音符格點表示，四條 stream 為 melody、bass、harmony、velocity。
主網路初始雙向讀取 A/MASK B/C；訓練揭露正確前綴，推論填回模型前綴，剩餘位置保持 MASK。
哼唱經獨立編碼後，透過 cross-attention 提供條件。
PR 四 heads 預測下一格四條 stream；roll 使用逐 role/pitch 的 state／velocity heads。
乾淨 B 只有訓練時前 k 格可被 engine 複製到輸入，當前／未來答案不可見；generate 不接 labels。
保留原圖的雙向 ×8 block 架構定位；具體超參數與 state_dict 由原模型 adapter 核對。
不引入 causal decoder 或右移的 decoder 序列；使用同格點上的前綴 teacher forcing。
`ConditionalInfillingModel.forward` 與 `generate` 必須使用同一組參數。
已提供實際 PyTorch 雙向模型 adapter。
2026-12-19 最終決策：隨機抽取填回進度，填正確前綴並監督下一格，一次 forward；
完整 B 的 target_mask 與下一格 loss mask 分開。具體政策與限制見 [implementation_plan.md](implementation_plan.md)。

## 訓練主流程

```text
讀取設定 → 檢查必要模組 → DataModule.prepare
  → 驗證所有來源的 song-disjoint splits
  → 初始化 TrainingEngine（注入共用 model 與 loss_composer）→ 可選擇 restore
  → 每個 epoch：
      原始 train batches → batch_builder.build → train_step → 加權彙整 metrics
      固定 validation batches → 完整 loss + 按政策的固定子集／完整生成 → 加權彙整 metrics
      selection_metric → best/last checkpoints → history.json
      patience / epochs 判斷
```

主程式實作 epoch、early stopping、最佳模型選擇、歷史指標、續訓流程。
TrainingEngine 呼叫 model.forward 與 loss_composer.compute，負責 backward/optimizer/scheduler，以及 train/eval 模式與 RNG 設定。

`DataModule.batches` 回傳 `Batch(payload=tuple[TrainingExample, ...], weight=...)`。
TrainingExample 明確分開可見 context 與乾淨 target；`source` 為 `pop909` 或 `humtrans`。
HumTrans 僅供評估，必須帶對齊後的 `real_humming`；其旋律標籤供指標計算，不作 optimizer 訓練，缺少的伴奏標籤不可當成負樣本。
DiagramBatchBuilder 會在任何增強／編碼以前拒絕 train 批次中的 HumTrans 樣本，包括混合批次。

Runtime 現在會實際建立 `hum2edit/training.py` 的 DiagramBatchBuilder：
factory 注入 `tokenizer`、`melody_extractor` 與 `humming_condition_builder` 後，
Runtime.assemble 自動建立 batch_builder，並注入可選的 midi_augmenter。
建構 Runtime、載入 factory 及進入工作流程時皆會嘗試組裝；已提供自訂 batch_builder 時保留原物件。
缺少必要 adapter 時不建立 builder，正常執行仍會回報 ModulesUnavailable。

實際呼叫鏈為 `CLI → build_runtime → Runtime.assemble → TrainingPipeline._batches → DiagramBatchBuilder.build`。
DiagramBatchBuilder 已實作以下調度：

```text
POP909 TRAIN：可選同步 MIDI 增強 → 抽 B 旋律 → 建立模擬哼唱 → encode_training
POP909 VALID/TEST：抽 B 旋律 → 固定政策的模擬哼唱 → encode_training
HumTrans VALID/TEST：直接使用 real_humming → encode_training（僅供評估）
HumTrans TRAIN 樣本：不送入模型訓練；原始資料仍可用於建立誤差庫
```

MIDI 增強同時作用於樣本的 A/C 與 B，發生在抽旋律及 token 格點化／遮罩編碼以前。
模擬哼唱策略可選參數化雜訊或真人誤差移植；誤差庫只能使用 HumTrans TRAIN 建立。
真人音訊追蹤、16 分格點與對齊由資料 adapter 準備，不套用 POP909 MIDI 增強。
移調／縮放、pYIN、誤差庫、實際 tokenizer 與 loss 公式仍由數值 adapter 實作。
每個樣本的種子由 seed、split、epoch、batch index 與 sample index 穩定推導；VALID/TEST 忽略 epoch。
重現也要求 DataModule 固定驗證順序與 batch 大小，所有 adapter 使用傳入的種子。

`Tokenizer.encode_training` 回傳 adapter-owned payload，由 batch builder 包成 tuple 送給 engine；
payload 必須區分遮罩後的四 stream inputs、獨立哼唱條件、乾淨 labels、padding mask、target-position mask 和 supervision mask。
self-attention 為雙向，padding mask 不等同於遮罩目標位置；不需要 causal mask 或 decoder inputs。
真人樣本的旋律 labels 僅供評估指標，不加入訓練 loss。批次建構不可改變 metric weight。
LossComposer 已實作 `L = L_CE_POP909 + lambda(progress) * L_style`，預設 style_weight=0；原 PR 公式檢查、ROLL 擴充及啟用方式見 [style_loss.md](style_loss.md)。
已移除真人旋律 loss 及其權重，不可將 HumTrans 樣本改用一般 CE 繼續訓練。
LossComposer 回傳可微分的 total 與分項 tensor，engine 負責轉換回報用的 float metrics。
資料批次 `Batch.weight` 是各項回傳 metric mean 的共同加權分母；若指標分母不同，adapter 應先統一聚合規則，不能混用。

DataModule 在切視窗以前分歌，統一回傳全部啟用來源的歌曲 ID。
同一旋律的多位演唱者必須使用同一 group ID；跨資料集的重複歌曲也要共用 ID。
若做留出調實驗，限制必須涵蓋所有訓練來源；具體分組與過濾邏輯由 DataModule 負責。
驗證呼叫使用固定 epoch=0 與 seed；資料與生成 adapter 必須使用這些參數，避免每輪改變驗證樣本。
訓練不讀 test batches。

Evaluator 也接收共用 model 與 batch_builder，固定 epoch=0 建構條件，再 free-running 生成；不得將乾淨 B labels 傳給 generate。

`Checkpoints.restore` 必須拒絕缺少 architecture metadata 的舊權重，並恢復模型、optimizer、scheduler、亂數狀態和 TrainingState，
核對 ModelSpec、資料切分與前處理版本；已有 atomic torch checkpoint 與 CPU 精確續訓測試。
resume 可延長 epochs，但必須在訓練開始前固定足夠的 optimization.total_steps，且還原時維持相同 horizon；未設定時依原 epochs／batch 數推算，改 epochs 會被相容性檢查拒絕。只支援 epoch 邊界完整續訓，不宣稱中途 batch 精確續訓。

## 推論主流程

```text
讀原始 MIDI → ContextBuilder.build 擷取可見 A/C context
讀哼唱 MIDI 或 HummingTranscriber(audio)
  → HummingAligner（僅可見 context，不能讀乾淨 B）
  → Tokenizer.encode（顯式 valid_mask）
  → ConditionalInfillingModel.generate（核對 checkpoint spec）
  → Tokenizer.decode（只輸出缺口 B'）
  → 檢查片段時間範圍
  → MidiMerger.merge
  → IntegrityValidator.validate
  → 寫暫存 MIDI → 讀回 → 再次驗證 → 發布輸出
```

所有時間使用 beats；小節為 zero-based、half-open `[start_bar, end_bar)`。
Context 的 notes 使用歌曲絕對 beats；Melody、Segment 的 notes 使用缺口起點為 0 的局部 beats。
`MusicContext` 不含乾淨 B，且檢查 A/C 音符不可伸入缺口。
跨邊界音符由 ContextBuilder 切出可見部分；MidiMerger/IntegrityValidator 允許與 B 相交的跨界音及其直接延音改變，保護不相交音符與原始非音符事件。
`MidiDocument.source_data` 保存原始 MIDI 事件、tempo、program/controller 等 adapter-owned 資訊，
不傳給 tokenizer 或 model。

IntegrityValidator 是必填模組。它比較不相交音符事件、同 tick 相對順序、CC64 符號發聲狀態與 metadata；允許的跨界差異另列報告，不能只比較 token。
同一表示與解碼策略在訓練及 checkpoint 中必須相符，不能默認將舊版整段遮罩 checkpoint 改作另一種生成策略。
對齊 adapter 要自行估計錄音與選定區間的時間映射；不可偷偷用缺口的 MIDI 標註做對齊。

## 模組狀態與交付契約

| Port | 主要責任 | 完成時必要驗證 |
|---|---|---|
| MidiIO | MIDI 讀寫、beats/tempo/time-signature 轉換 | round-trip、metadata 與變速 |
| ContextBuilder | 選小節、切出 A/C | 無 B 洩漏、邊界延音 |
| HummingTranscriber | 音訊轉單音 MIDI | 真實音訊、明確的模型未就緒診斷 |
| HummingAligner | 哼唱對齊目標時長 | 無答案輔助、失敗回報 |
| Tokenizer | context/condition 編碼與 B' 解碼 | 表示版本、PAD/MASK/target mask 分離 |
| ConditionalInfillingModel | checkpoint 載入與生成 | 解碼策略一致、固定 seed、條件敏感度 |
| MidiMerger | 將 B′ 插回原曲 | 記錄可變跨界音，保留無關音符與控制事件 |
| IntegrityValidator | 合法性與外部內容保護 | 在記憶體和序列化後都檢查 |
| DataModule | 多來源資料切分、原始 batches | 歌曲／旋律群組隔離、驗證可重現 |
| DiagramBatchBuilder | 增強／旋律／哼唱／編碼的調度（已實作） | 順序、來源隔離、固定驗證種子 |
| MidiAugmenter | 同步移調／力度縮放 | 僅 POP909 TRAIN、音域限制 |
| MelodyExtractor | 取目標旋律 | 與增強後 B 同調 |
| HummingConditionBuilder | 參數化模擬、誤差移植 | TRAIN-only 誤差庫、固定驗證 |
| LossComposer | POP909 CE／可選風格 loss | loss mask、權重與 schedule |
| TrainingEngine | optimizer、共用 model/loss、train/validation step | 小樣本 overfit、生成驗證、padding masking |
| Checkpoints | 完整狀態原子儲存／還原 | 與不中斷訓練比較、版本不符拒絕 |
| Evaluator | free-running 推論與指標 | 音高先展開再切片、有效分母、真實／模擬分開 |

## 使用方式

主流程只需要 Python 3.11+ 標準函式庫。API/測試使用現有 backend dependencies。
從 repository root 執行：

```bash
python main.py train --dry-run
python -m hum2edit prepare --dry-run
python main.py infer --source input.mid --humming humming.mid \
  --start-bar 1 --end-bar 3 --checkpoint model.pt --output result.mid --dry-run
python main.py evaluate --checkpoint model.pt --split test --dry-run
```

dry-run 只驗證設定與請求結構、印出計畫，不要求真實檔案存在、不匯入 factory、不執行模組、不寫輸出。
未接入 adapter 時，正常執行會以 exit code 2 回報 `ModulesUnavailable`，不會產生假的訓練或 MIDI。

`configs/pipeline.json` 裡的路徑相對於設定檔目錄，CLI 檔案參數相對於執行目錄。
`grid16-four-stream-v2` / `masked-prediction` / `v3-ah-bidirectional` 的 tokenizer 與模型已實作；
另一分支設定在 `configs/pipeline_roll.json`，兩版詞表在 `configs/vocabularies/`，舊 v1 spec 明確拒絕。
之後選定表示法與解碼方案時，必須更新配置並由 checkpoint adapter 檢查 representation、decoding、architecture 一致性。
ModelSpec 已新增 architecture 欄位；推論會拒絕回傳不同架構 spec 的編碼結果，實際 checkpoint metadata 的讀取／驗證仍由 adapter 負責。
`selection_metric` 可改為真人驗證或生成指標；`minimize=false` 用於 F1 等越大越好的指標。
`training.adapter_options` 保留給具體模組的設定，例如資料來源、模型超參數、optimizer 和增強策略；
主流程只傳遞並記錄這些設定，各 adapter 負責驗證其自身 schema，避免主程式綁定某個模型。

後續接模組只需提供 trusted local factory，例如 `my_project.adapters:create_runtime`：

```python
from hum2edit.runtime import Runtime

def create_runtime() -> Runtime:
    return Runtime(
        # midi=MyMidiIO(), context_builder=MyContextBuilder(),
        # humming_aligner=MyHummingAligner(), tokenizer=tokenizer,
        # model=model, midi_merger=MyMidiMerger(), integrity=MyIntegrityValidator(),
        # data=MyDataModule(),
        # melody_extractor=extractor, humming_condition_builder=humming_builder,
        # midi_augmenter=augmenter,  # 可省略，關閉 MIDI 增強
        # batch_builder 由 Runtime 自動組裝，不必自行建立
        # loss_composer=MyLossComposer(), trainer=MyTrainingEngine(),
        # checkpoints=MyCheckpoints(), evaluator=MyEvaluator(),
    )
```

```bash
python main.py train --factory my_project.adapters:create_runtime --config configs/pipeline.json
python main.py prepare --factory my_project.adapters:create_runtime --output splits.json
python main.py evaluate --factory my_project.adapters:create_runtime \
  --checkpoint runs/modular/best.pt --split test --output evaluation.json
```

factory 是本機 Python 程式，不接受由 HTTP 使用者指定的 import path。
Runtime 只需要填入該工作流程用到的 ports；MIDI 推論不需要 HummingTranscriber，音訊推論才需要。

## 前端與 API

API 仍從 repository root 啟動，以便匯入 `hum2edit`：

```bash
python -m uvicorn server:app --app-dir backend --host 127.0.0.1 --port 8000
```

可選環境設定：

```bash
export HUM2EDIT_FACTORY=my_project.adapters:create_runtime
export HUM2EDIT_CHECKPOINT=/absolute/path/to/model.pt
export HUM2EDIT_REPRESENTATION=grid16-four-stream-v1
export HUM2EDIT_DECODING=masked-prediction
export HUM2EDIT_ARCHITECTURE=v3-ah-bidirectional
```

| Endpoint | 請求 | 回應 |
|---|---|---|
| `GET /api/pipeline/status` | 無 | configured、missing_modules、checkpoint_configured、representation、decoding、architecture |
| `POST /api/generate` | multipart：source_midi、humming_midi、start_bar、end_bar、seed（選填） | `audio/midi` |
| `POST /api/humming/transcribe` | 既有 audio multipart | 既有轉譜 MIDI |

`configured` 只表示 adapters 與 checkpoint 路徑已設定，不保證 checkpoint 可成功載入或模型品質。
生成的兩個 MIDI 各限 10 MB。後端使用自訂暫存檔名，不信任上傳檔名；完成後清理暫存檔。
同一 API worker 內的生成請求依序執行，adapter 若跨多 worker 共享 GPU，需自行實作資源管理。
訓練使用 CLI，不由瀏覽器 HTTP request 啟動長時間訓練工作。

典型未實作回應是 HTTP 503：

```json
{"detail":{"code":"modules_unavailable","message":"生成管線尚未完成","missing_modules":["model"]}}
```

前端切到遠端生成：

```bash
cd app
VITE_HUMTRANS_MODE=remote VITE_GENERATION_MODE=remote npm run dev
```

兩個模式可獨立設定；預設保留 mock demo。remote 失敗不會自動退回 mock。
已轉譜的 humming MIDI 可以直接上傳；生成請求不必再做一次音訊轉譜。

## 驗證

```bash
python -m pytest -q tests backend/test_server.py
cd app
npm test
npm run build
```

流程 tests 使用替身驗證順序、防漏、選模／續訓、錯誤處理與 API cleanup；資料層另有 MIDI／群組／視窗測試。
已完成真實 POP909 prepare、96 筆結構檢查、009 原始 MIDI 事件 round-trip 與全 1,104 個 validation 視窗兩版 codec 診斷；模型推論品質與完整訓練仍待驗證。

## 接口遷移

原 factory 的 Runtime 欄位改為：`context → context_builder`、`transcriber → humming_transcriber`、
`aligner → humming_aligner`、`generator → model`、`merger → midi_merger`。
ContextBuilder 的方法由 `extract` 改為 `build`。
訓練新增必填 `batch_builder`、`model`、`loss_composer`；engine 的初始化改為
`initialize(config, model, losses)`。DataModule 不再同時完成 tokenization 與哼唱模擬。
Tokenizer 新增 `encode_training`，用於區分遮罩後的模型輸入與乾淨 B 標籤。
先前的 Encoder–Decoder 草案預設改為雙向遮罩模型；配置中的 representation、decoding、architecture 必須一併更新。
Evaluator 的 `evaluate` 新增 batch_builder 與 model 參數。
舊 factory 需依此更新；不提供會掩蓋模型架構差異的自動轉接。


## Numerical training (2026-12-19)

### Current policy (2026-12-20)

正式 PR／ROLL 訓練改為整段 B 保持 MASK、所有有效 B frame 同時監督。
VALID 的主要 `loss` 使用整段遮罩 CE，啟用 style 時加固定最大權重風格項；新增 style presets 以 `ce` 選 best。`prefix_loss` 僅保留為 CE 診斷，
`all_mask_loss` 與主要 loss 相同。PR 增強預設 `augmentation.mode: token`，固定原始聲部分配後移調；
ROLL 的音軌身分原本即固定。對應四組對照中 `full_token` 組，
結果與限制見 [實驗報告](../artifacts/supervision_augmentation_v1/summary.md)。

新 checkpoint 格式為 `hum2edit-torch-full-mask-v1`，policy=`full-mask-all-gap-frames-v1`，
保存實際 augmentation policy。舊 prefix checkpoint 仍可推論，但不能作為新策略的完整續訓狀態。
原始 PR 的外部 checkpoint 仍需明確轉換。現有參數與逐格生成方式未改；此處不代表完整還原 PR 的
chord 或真人資料訓練；style 的後續實作見 [style_loss.md](style_loss.md)。

`configs/pipeline.json` 新訓練輸出 `runs/modular_fullmask_token`；
ROLL 輸出 `runs/modular_roll_fullmask_token`，`pipeline_roll_resume.json` 指向該新目錄的 last.pt，
並與預設 ROLL 的 batch16 對齊。easy、bs32 與 smoke 也使用帶 `_fullmask_token` 的獨立目錄。
目前已在執行的舊 Python 訓練程序仍使用啟動時載入的策略，修改檔案不會將它們切換至新政策。

使用已配置的 Python 環境，或先安裝 `pip install -e '.[training]'`。
Torch 未安裝時，data factory 仍提供前處理；數值 ports 維持 unavailable，不建立替身。
本機 `backend/.venv` 已安裝 torch／torchaudio 2.8.0+cu128，支援 RTX 5090。
可用下列官方來源重現 CUDA 套件安裝：
`backend/.venv/bin/python -m pip install 'torch==2.8.0+cu128' 'torchaudio==2.8.0+cu128' --index-url https://download.pytorch.org/whl/cu128`。
engine 在 auto／cuda 模式初始化時預設 `CUBLAS_WORKSPACE_CONFIG=:4096:8`，
以配合確定性運算，保留呼叫端已設定的值。更換套件後需重啟既有 Python 程序。

```bash
# 真實 POP909 的小型 CLI 接線驗收：4 TRAIN／2 VALID 視窗、2 epochs
backend/.venv/bin/python -m hum2edit train \
  --factory hum2edit.adapters.factory:build_runtime --config configs/smoke_pr.json
backend/.venv/bin/python -m hum2edit train \
  --factory hum2edit.adapters.factory:build_runtime --config configs/smoke_roll.json

backend/.venv/bin/python -m hum2edit evaluate \
  --factory hum2edit.adapters.factory:build_runtime --config configs/smoke_pr.json \
  --checkpoint runs/stage4_cli_pr_fullmask_token/best.pt --split validation

# 固定真實 TRAIN 視窗 overfit；會寫局部 B MIDI、report 與本機 checkpoint
backend/.venv/bin/python tools/inspect_training.py --config configs/smoke_pr.json \
  --steps 1200 --output artifacts/training_pr
backend/.venv/bin/python tools/inspect_training.py --config configs/smoke_roll.json \
  --steps 6000 --output artifacts/training_roll

# 正式預設：256 維、8 blocks、16 小節視窗／2 或 4 小節缺口
backend/.venv/bin/python -m hum2edit train \
  --factory hum2edit.adapters.factory:build_runtime --config configs/pipeline.json
# roll 改用 configs/pipeline_roll.json
# 已通過單批 GPU 容量／速度測試的 roll batch=32，使用獨立輸出 runs/modular_roll_bs32
backend/.venv/bin/python -m hum2edit train \
  --factory hum2edit.adapters.factory:build_runtime --config configs/pipeline_roll_bs32.json
```

輸出目錄若已有 checkpoint／run.json，重跑會拒絕覆蓋；用新 output_dir 或在設定檔 training.resume
指定 last.pt。`data_summary.json` 可由 prepare 先建立，不會阻止首次訓練。
訓練自動將含時間的進度提示寫到 stderr 並立即 flush，stdout 保留最終 JSON。
提示包含資料準備、實際 device（CUDA 時含 GPU 名稱）、模型參數量、optimizer 設定、
當前 epoch、train／validation batch 數、累計樣本數與平均 loss、各階段耗時、完整 validation 指標、
checkpoint 儲存與 early stopping。每階段首個 batch、每 50 batches，或距上次提示至少 10 秒後的
下一個 batch 完成時更新；單個 batch 內不輸出心跳，validation 包含完整逐格生成可能較久。
例如可使用 `... train ... > result.json 2> train.log` 分開保存結果與進度。
本輪只執行 smoke 與 fixed-window overfit，沒有啟動上述正式完整訓練。

`training.adapter_options` 的數值設定：

- `network`：dim=256、layers=8、heads=8、dropout=.1、max_len=512、cell_dim=8、gate=true。
  PR 四 embeddings 相加；roll 各角色 state／velocity embedding 串接、6144→dim、LayerNorm，再加 PE。
- `optimization`：AdamW lr=3e-4、weight_decay=.01、warmup_steps=500、grad_clip=1、hum_dropout=.15、
  velocity_weight=1、style_weight=0、device=auto、threads=1。style 可選啟用，並以 FP32 計算，詳見 [style_loss.md](style_loss.md)。
- `total_steps` 未指定時依原 epochs 與資料批數推算。續訓必須保持相同 horizon；希望延長 epochs，
  應在第一次訓練前明確指定足夠的 total_steps。warmup 與總 horizon 也應依 smoke／正式預算配置。
- `state_class_weights`：PR 不適用；roll 預設 train-balanced，也可提供三個正值或 `[1,1,1]`。
  校準只讀 TRAIN epoch 1 的前 balance_windows（預設256）個視窗，套用既定 TRAIN 增強；
  smoke train limit 會進一步限制校準筆數。以 `max(counts)/max(count_i,1)` 設權重，
  各視窗／角色 state CE 除以有效 target 權重總和。這是小量 TRAIN 校準，非全資料精確類別頻率；
  counts、sample IDs、seed 與有效 weights 存入 checkpoint。
- `generation`：method=argmax 或 sampling，temperature=.8。逐格 generation 不讀 labels，
  哼唱完整 B 記憶不隨已填回前綴縮短。推論每格重新 forward，沒有 causal decoder／KV cache。
- `max_windows_per_split`：僅供明確標示的 smoke／debug；正式 config 不限制資料。

`loss` 是固定 k 正確前綴的下一格 CE；`all_mask_loss` 是完整 B 遮住時的 CE，均先做視窗平均。
兩者都不能代替完整生成的 note F1。roll 的 ONSET／SUSTAIN／sounding F1 可揭露全 OFF 崩塌；
note F1 以 codec labels 解碼為 reference，忽略力度／角色、精確格點比對、每視窗取 macro 平均。
這些評估目前只支援 POP909 全聲部 supervision，HumTrans 真人評分留待後續。

### 訓練期間的資料快取與生成評估

正式 configs（包含 roll batch=32／目前使用者調整的 batch=64）已設定：

```json
"song_cache_size": 1024,
"validation": {
  "generation_samples": 64,
  "full_generation_every": 5
}
```

歌曲 score view 由每個 DataModule 的獨立 LRU 快取持有，預設最多 1024 首，
可容納目前全部 880 首可用歌曲，並於 prepare 清除。這會增加主記憶體用量；
容量依歌曲數限制，未限制總 bytes。首輪各首歌仍須解析一次。
每次 split 遍歷會核對來源指紋，快取命中不會跳過跨 epoch 的資料變更檢查。
未改變視窗順序、抽 B、增強或模型輸入，也沒有新增背景資料 worker。

每個 epoch 都在全 validation split 計算 loss／all_mask_loss。
一般 epoch 僅在固定 64 個樣本逐格生成，依 evaluation_seed 與 sample_id 雜湊排序，
從整個已編碼 validation 選取，與 batch 邊界無關；不足 64 時使用全部可用樣本。
這些指標名稱為 subset_generated_*，history 的 validation_generation 記錄範圍、
樣本數與 sample IDs。每 5 個 epoch 改為全 split 生成，使用 generated_* 名稱。
checkpoint 預設仍依全 split 的 loss 選擇，subset_* 不可用於 checkpoint 選擇；
若 selection_metric 指定 generated_*，則每個 epoch 強制完整生成。
未設定 validation 政策或 trainer 未提供分離 loss／generation ports 時，維持每輪完整驗證。
獨立 evaluate 指令始終計算所有可用樣本的 loss 和生成指標，不套用上述生成子集政策；
如使用 smoke 的 max_windows_per_split，既有資料限制仍有效。
建議訓練後另對 best.pt 執行完整 evaluate；early stopping 不保證剛好落在完整生成輪次。

song_cache_size 與 validation 政策為執行控制，從精確續訓的模型 metadata options 中排除，
因此可在舊 checkpoint 的 epoch 邊界套用；batch size、資料、模型與 optimizer horizon 等
相容性檢查仍保留。run.json 保存實際政策。已啟動的程序不會熱更新，需重啟並透過
training.resume 指定 last.pt 續訓；不要在沒有 checkpoint 時刪除現有輸出或覆寫權重。
本機已備妥 configs/pipeline_roll_resume.json，保持 batch=64 並指向既有
runs/modular_roll/last.pt。確認舊訓練已結束後可執行：

```bash
backend/.venv/bin/python -m hum2edit train \
  --factory hum2edit.adapters.factory:build_runtime --config configs/pipeline_roll_resume.json
```

checkpoint schema `hum2edit-torch-prefix-v1` 保存完整 best／last 與有效前處理、資料／split、
類別權重和 RNG；只支援可信任本機檔案、同環境 epoch 邊界精確續訓。CPU 已驗證；
CUDA 已在 RTX 5090 驗證兩版 tiny 模型的前向、反向及逐格 validation，未驗證完整訓練或 CUDA 精確續訓。
詳見 [PR 差異與實驗結果](pr_differences.md) 最新條目。


## MIDI-only local replacement (2026-12-19)

本批使用既有 checkpoint，沒有重新訓練。以原始 MIDI bytes 輸入 CLI／HTTP，可走通：

```text
原曲 snapshot → 角色映射／有限可見視窗
  → humming MIDI 局部 beats 對齊 → model.generate → 局部 B′ 解碼
  → LocalMidiMerger → 記憶體完整性檢查
  → 暫存 MIDI → 讀回再檢查 → 無覆寫發布 MIDI＋JSON 邊界報告
```

```bash
backend/.venv/bin/python -m hum2edit infer \
  --factory hum2edit.adapters.factory:build_runtime --config configs/smoke_pr.json \
  --source data/POP909/177/177.mid --humming artifacts/midi_inference/humming.mid \
  --start-bar 10 --end-bar 11 --checkpoint artifacts/training_pr/overfit.pt \
  --output runs/midi_edit/result.mid

# 兩版既有本機權重、獨立人工 humming fixture、完整原曲驗收；使用新的輸出目錄
backend/.venv/bin/python tools/inspect_inference.py --output artifacts/midi_inference_new
```

區段 zero-based／half-open，例子選 B=[40,44) beats。完整 source 保留給 merger，
model window 則依 checkpoint 的 window_bars／max_len 建立，例中只有 [36,52) beats。
生成前檢查支援的 controller 語意；unsupported CC 會回報錯誤，不產出假成功。
本機 overfit.pt 不進 Git；需要既有相容權重，不會自動訓練或製造替身。

預設邊界政策 `replace-gap-truncate-left-drop-right-tails-v1`：

- 與 B 無交集的音符、原始 note-on/off（包含 release velocity）、tempo／program／CC／meta／sysex 及保留事件順序相同。
- B 內原音移除；A→B／A→B→C 音先保留 A 部分並在 B 起點截短，B′ incoming HOLD／SUSTAIN 可延長同一原音，保留其原始起音力度。
- 原本從 B 進 C 的尾音不補回；目前 B′ key-down 音符也不超出 B 終點。原始 CC64 不改動，故 B′ 仍可能直接延音至 C，此差異允許且列報告。
- 截短音屬允許的相關音，其 note-on/off 可能重建；不保證該音包絡在 A/C 完全相同。
- EOT 不縮短原始靜音；僅允許延長到容納 B 內新增事件所需的位置。
- 符號發聲採 reader 的 track/channel/pitch FIFO 配對與 channel-global CC64>=64。拒絕 CC66、69、120、121、123..127；不模擬合成器包絡、SysEx 音源重置、殘響或實際波形。

角色與對齊可在 CLI config 的 `training.adapter_options.inference` 指定：

```json
{
  "source_roles": {"MELODY": 1, "BRIDGE": 2, "PIANO": 3},
  "pr_routes": {"MELODY": "MELODY", "BASS": "BRIDGE", "HARM": "PIANO"},
  "humming_alignment": "beats"
}
```

未指定 source_roles 時，只接受三個唯一的同名軌道或 document 已有明確 roles。
目前要求三角色各自不同、單 channel；額外 note-bearing 軌、角色不明或 incoming 同音延續有歧義時拒絕。
空軌 channel 先取其 channel events，完全沒有資訊才用角色順序 0/1/2。
PR 新音符依明確路由寫回；incoming BASS 延音若原本在 PIANO，優先保持其可見原身份。

`beats` 模式將 humming tick/PPQ 視為從 B 起點開始的局部 beats，保留起始休止，不使用原 B 音高／標註。
短檔補尾端休止，包含 EOT 的長度超出 B 則拒絕。`fit-duration` 是明確選用的整段線性縮放，
依完整事件 extent（含休止）縮放，無聲起點仍保留。只接受無重疊單音 humming MIDI；不做 DTW、自由速度或音訊轉譜。

每個成功 CLI 輸出另有 `result.mid.report.json`：視窗、對齊比例、受影響原音清單、聲部路由、
記憶體／讀回檢查，以及允許延入 C 的舊／新音符清單。輸出或報告存在時拒絕覆寫；發布使用同 filesystem hard link。
HTTP 仍回傳 audio/midi，另有 `X-Hum2Edit-Boundary-Policy`、`X-Hum2Edit-Affected-Notes` 摘要 headers；完整 JSON 目前由 CLI 提供。

後端設定 `HUM2EDIT_FACTORY=hum2edit.adapters.factory:build_runtime`、
`HUM2EDIT_CHECKPOINT=/absolute/path/model.pt`，PR 預設 representation 已修正為 grid16-four-stream-v2。
`configured` 表示 ports 與檔案已配置，不證明 checkpoint 可載入或音樂品質。

**前端 MIDI 保留**：`parseMidi` 保存原始 bytes；未修改音樂資料時，`encodeMidi` 原樣匯出。
因此 remote 上傳、生成結果下載及接受修改後再次編輯，都保留完整軌道、角色名與原始事件。
本機建立或修改音樂資料（如 mock 編輯）仍使用 format-0 匯出，沒有原始檔的完整事件保留保證。
原檔仍須符合後端三軌角色要求；此修正不會自動判定無名軌道或替單軌建立伴奏角色。音訊 port 也尚未接線。
回歸測試涵蓋上傳／回傳 bytes、再次編輯及避免匯出修改前的舊音符；真實 POP909 177 片段搭配 PR best checkpoint 的 HTTP 生成已驗證 200。
