# L_style：原始 PR 檢查與目前實作

日期：2026-12-20。參考 PR #1，固定 commit
`20cac7311fbb3d6362c22ff82b494245bc86b71c`，本地原始碼保存在
`artifacts/pr1_comparison/reference/models/style_loss_v3.py`，排程見同目錄 `src/train_v3.py`。
正式實作：`hum2edit/adapters/style_loss.py`；接線：`losses.py`、`engine.py`。

## 原式檢查結論

沒有在已檢查的 Gram 四階動差展開、頻譜期望及梯度中發現代數錯誤。
測試以六個二元 token 選擇的全部 64 種結果，精確加權驗證原式，沒有 Monte Carlo 誤差。
這是數學／工程正確性檢查，不是音樂品質有效性的實驗證明。

原式為：

```
W = gap 前後各延伸 w 格
c_t = melody 起音音級 + bass 起音音級 + harmony 起音音級集合
G = mean_W(c_t c_tᵀ)
L_Gram = E[||G-G*||²_F] = ||E[G]-G*||²_F + tr Cov(G)
S_b(k) = |DFT(onset_b)[k]|²
E[S_b(k)] = |DFT(E[onset_b])[k]|² + sum_W μ_b(1-μ_b)
L_spectrum = mean_(b,k) [log(eps+E[S_b(k)])-log(eps+S*_b(k))]²
L_style = L_Gram + beta * L_spectrum
L_train = L_CE + lambda(progress) * L_style
```

需要正確解讀的問題／限制：

| 原始行為 | 檢查結果與影響 |
|---|---|
| Gram 使用一至四階動差及變異項 | 保留；只比較平均 Gram 會漏掉預測分布的特徵變異 |
| 頻譜項使用 `log(E[S])` | 是原式的可微代理，**不是** `E[(log(S)-log(S*))²]`；枚舉測試確認兩者不同 |
| 假設不同時間格與不同 stream 輸出獨立 | 對單次 forward 的因式分解分布成立；不代表逐格重新 forward 的生成分布也滿足此假設 |
| `_spectrum` 建立 cos/sin 張量並以 einsum 求 DFT | 並非 FFT；時間／中間空間隨 B×K×T 增加 |
| 原 `window()` 只按張量長度裁切 | 原 loader 的固定有效長度條件下可用；直接移植到變長 padded batch 會把 padding 算成分析時間 |
| 原 `target` 含完整 A/B/C | 目前 labels 只在 B 有效，不能直接索引 labels 計算前後文特徵 |
| 起音音級統計 | 不直接監督持續發聲、音長、八度或 velocity；harmony 是音級集合，不含配器與完整和弦進行語意 |
| Gram 對時間取平均 | 丟失順序；已知 A/C 在 Gram 均值差中抵消，主要影響分母；不是直接的接縫平順約束 |
| 節奏只保留頻譜能量 | 丟失完整相位；固定前後文會影響整窗頻譜，但不能保證拍點或接縫正確 |
| 頻率／聲部取 mean | 降低項目數增加的影響，但原始 DFT 能量仍隨長度改變；不能保證 2／4 小節 loss 等尺度 |
| 原訓練以 CE 選 best | 保留為新增 style presets 的 `selection_metric: ce`；style 指標另列，避免排程影響選取 |

## 實作差異

1. **四 stream 保留原公式與查表。** 旋律、低音為單音起音 one-hot，HOLD／REST 為零；
   harmony 是 4096 種音級 bitset；velocity 不參與 style。維持原 Gram 變異項、beta 及 eps 語意。
2. **先處理來源與 padding。** 只在 B 使用 POP909 labels；A/C 從可見 condition.music 取得；
   PAD 先改成安全值，分析窗再與 valid_mask 相交。gap／valid 必須連續。
   不修改模型輸入、不將 B labels 傳入 network、不增加 HumTrans optimizer 分支。
3. **精確長度分組 FFT。** 以每筆實際分析窗長度分組呼叫 `rfft`；只補齊輸出頻譜方便 batching。
   不把所有輸入 zero-pad 到共同 FFT 長度，以免改變原頻率格點。與原 DFT 的有效頻率及梯度已比對。
   FFT 部分為約 O(B×3×N log N)，仍需特徵投影、四階動差及反向傳播；不是整個 loss 都只有 FFT 成本。
4. **ROLL 為明確擴充，不能視為原 PR 的同一組特徵。** 三個 band 是 MELODY／BRIDGE／PIANO，
   每個 role 的同格 ONSET 先按 pitch class 聚合，跨八度重複音級取 presence（0/1）；三個 role 再相加為 c。
   每個 role 只要任一音高 ONSET，即視為該格起音；OFF／HOLD 不起音。
   在獨立 state-cell 假設下，用 Bernoulli cumulants 求精確二／四階動差與 Gram 變異，
   並以 16 種結果精確枚舉檢查。沒有將 roll 誤當原 PR 的 bass／harmony 路由。
   兩種表示法的 style 數值尺度不保證可比，ROLL 也未經權重調優。
5. **沿用現有 full-mask 訓練。** 一次 forward 取得完整 B 的 logits，無需額外 model forward 或抽樣。
   部分 select 不能代表整段分布，style 明確拒絕；validation 的 `prefix_loss` 及 inspect_training
   的 prefix 診斷僅計 CE，不把未預測 B 用答案補滿來冒充 style。
6. **排程與驗證分開。** 訓練 lambda 先為零，再線性升到 style_weight；驗證固定使用最大權重，
   讓同一模型的驗證指標不隨 optimizer step 漂移。原 PR 的驗證是分別回報 CE／style；本版額外提供固定權重 total。
   style_weight=0 時完全不建立特徵表、不跑 style；啟用後的零 lambda 階段只以 no-grad 計算 style 作監看。
7. **數值與追溯。** style 在 autocast 關閉下使用 FP32；獨立回報 CE、Gram、spectrum、style、lambda。
   style 沒有可學參數；啟用時把有效公式版本、特徵種類與全部 style 參數記入 checkpoint metadata。
   不允許換 style 設定後作相同實驗的完整 resume；舊 CE-only checkpoint 的格式與 metadata 不改。

## 配置與使用

原本的 CE-only presets 維持 `style_weight: 0`。新增可直接使用的配置：

- `configs/pipeline_style_pr.json`：原四 stream 公式。
- `configs/pipeline_style_roll.json`：上述 roll 擴充。

這兩份從現有正式 presets 複製，使用新的 `_style` 輸出目錄，不帶 resume，並以 `ce` 選 best，
與原始 PR 的 CE 選取政策一致。其他增強、模型、資料切分、hum dropout 和 roll state 平衡設定沿用各自 baseline。
`style_weight=0.5` 是沿用原 PR 的最大權重，**尚未證明適合目前 CE 視窗平均及 roll 特徵的尺度**。

```json
{
  "style_weight": 0.5,
  "style_start": 0.15,
  "style_end": 0.4,
  "style_window": 16,
  "style_beta": 1.0,
  "style_eps": 1.0
}
```

上列欄位放在 `training.adapter_options.optimization`。其中
`0 <= style_start < style_end <= 1`、window 為非負整數、beta 非負、eps 大於零。
對 progress 的線性 ramp 與原 PR 一般訓練長度時相同；極短排程不套原式 `max(1 step, ramp_steps)` 的分母下限。

```bash
source env.sh
python main.py train --config configs/pipeline_style_pr.json
# 或改用 configs/pipeline_style_roll.json
```

本次只做測試與小型真實資料 probe，未啟動正式 80 epochs 訓練。
如果自行啟用 style 但仍使用 `selection_metric: loss`，best 將根據固定最大權重的 `CE + style_weight*style` 選取。
`all_mask_loss` 等於該 total；`ce` 是原本各聲部按視窗平均的 CE 組合；
`style` 已包含 beta，`style_spectrum` 尚未乘 beta，`style_lambda` 是當下實際權重。
`prefix_loss` 始終為 CE-only，不能與含 style 的 total 當成同一目標比較。

## 驗證與成本

測試見 `tests/test_style_loss.py`；全套 CPU 結果與真實資料 probe 見
`artifacts/style_loss_review/`。包括原式精確枚舉、原式數值／梯度比對、奇偶與混合窗長、
padding／非 B labels 隔離、真值 one-hot 為零、兩版梯度、FP32 autocast、排程、固定驗證目標、
style 關閉零工作、metadata 防誤續訓、精確續訓及 CUDA BF16／更新檢查。
既有數值測試 helper 明確使用 CPU，避免有 GPU 的主機上 CPU fixture 與 auto-device 模型不一致；CUDA 另有專門檢查。

重現真實 POP909 接線與訓練 step 成本檢查：

```bash
backend/.venv/bin/python tools/check_style_loss.py
```

使用 production-sized 256 dim／8 層網路、batch=2、固定真實 TRAIN batch、各 arm 2 次 warmup + 5 次測量，
包含 forward、backward、gradient clipping、AdamW／scheduler；資料準備不計時，style 處於最大權重。
GPU 為共用 RTX 5090，結果僅供這個 batch 參考，不能外推 batch16 或宣稱隔離環境的效能。
ROLL 成本 probe 使用單位 state weights，並非正式 TRAIN-balanced 訓練的品質對照。
未以本次 probe 聲稱 Note F1、哼唱遵循度或主觀音樂品質改善。
