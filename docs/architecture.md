# 系統架構解析：從組內提案（圖一）到 `v3_AH`（圖二）

本文件以實際程式碼為準，協助組員完整理解學長實作的架構設計、四聲部資料格式、圖二公式 (1)–(15) 與對應程式位置，以及架構圖與實作之間的重要細節差異。

---

## 1. 圖一（組內提案）vs 圖二（學長實作 `v3_AH`）

![組內原始提案架構圖（圖一）](assets/proposal_arch_fig1.png)

![學長實作 v3_AH 架構圖（圖二）](assets/v3_ah_arch_fig2.png)

| 比較項目 | 圖一（組內原始提案） | 圖二（學長實際程式 `v3_AH`） |
| :--- | :--- | :--- |
| **Transformer 結構** | Encoder–Decoder Conditional Transformer | **8 層雙向 Transformer**（預設 `d=256, H=8`，約 **10.8M** 參數），每層內含 `SA -> tanh(α) 閘控 CA -> FFN` |
| **音樂表示法** | 一般 MIDI token 序列 | **16 分音符固定格點**（16 小節 `T=256`）+ **四聲部因式分解** `(mel, bass, harm, vel)` |
| **和弦條件** | 未明確設計 | 僅於遮罩小節注入和弦嵌入：`none` / `abs`（絕對根音）/ `rel`（相對主音） |
| **哼唱前端** | Dynamic HumTrans（轉 MIDI 後對齊） | **pYIN 抽 F0（門檻 0.25）→ 量化至 16 分格**（可選 CREPE；RMVPE 尚未實作），且每段減去中位數達到移調不變 |
| **訓練資料策略** | 僅 POP909 + 規則式增強模擬 | **三源混訓**：模擬退化 $g(\cdot;\theta_g,\sigma)$ + HumTrans **誤差移植 (A)** + **真人哼唱樣本 (C)** + **POP909 移調/力度增強** |
| **損失函數** | 標準條件負對數似然 | $\mathcal{L}_{\text{CE}}^{\text{POP}} + \lambda(\tau)\mathcal{L}_{\text{style}}$（閉式 Gram + 節奏調變譜）$+ \mu\mathcal{L}_{\text{real}}$ |

---

## 2. 版本演進脈絡：`v1/v2` → `v3` → `v3.5` → `v3_AH`

1. **`v1 / v2`（已歸檔至 `legacy/`）**：僅有單音軌 `MELODY` + 和弦條件補全（v1 從零訓練 14.3M 模型；v2 凍結底模加 Adapter），尚未加入哼唱與伴奏。
2. **`v3`（基準多軌＋哼唱模型）**：
   - 擴充成四聲部 `(mel, bass, harm, vel)`。
   - 新增哼唱編碼器 `HumEncoder` 與 `tanh(α)` 閘控 Cross-Attention。
   - 新增可微閉式時頻風格損失 `style_loss_v3.py`（Gram 矩陣 + 節奏調變譜）。
   - 用 HumTrans 擬合出 14 個參數的退化模擬器 $g(\cdot;\theta_g,\sigma)$。
3. **`v3.5 (v3_h)`（讓真人哼唱進入訓練）**：
   - 解決 v3「訓練只看過模擬器 $g$、沒看過真人哼唱」的問題（不改動模型架構與 checkpoint 格式）。
   - 加入 **(A) `ErrorBank` 真實誤差移植**（依機率 `--bank-p 0.5` 取代 $g$）與 **(C) `HumTransInfilling` 真人哼唱樣本**（權重 `--real-w 0.5`，僅算旋律 CE）。
4. **`v3_AH`（再加 POP909 MIDI 增強）**：
   - 解決約 30 epoch 後在 704 首訓練歌上過擬合的問題，在 `dataloader/augment_v35.py` 加入移調 $k\in[-5,+6]$ 與力度縮放 $s\sim U(0.8, 1.2)$（僅用於 POP909 訓練批次）。

---

## 3. 資料表示法與四聲部 Vocab（以 `POPloader_v3.py` 為準）

- **時間解析度**：僅使用 4/4 拍（POP909 排除 29 首三拍子歌曲），每小節 16 格（16 分音符）。POP909 視窗長度預設 `n_bars=16`（`T=256` 格），遮罩長度為連續 `2` 或 `4` 小節（前後至少各留 1 小節上下文）。HumTrans 真人樣本 (C) 視窗預設 `8` 小節（`T=128` 格）。
- **四聲部因式分解 Token**（`x_t = (mel, bass, harm, vel)`）：

| Stream | 索引 | 內容定義 | 可預測類別數 `N_OUT` | `MASK_ID` | 輸入詞彙數 `N_IN` |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **`mel`** | `0` | `MELODY` 軌最高音：`0..127` 起音、`128=HOLD`、`129=REST` | `130` | `130` | `131` |
| **`bass`** | `1` | `BRIDGE`+`PIANO` 中 `< BASS_MAX (55, G3)` 的最低音：`0..127`、`128=HOLD`、`129=REST` | `130` | `130` | `131` |
| **`harm`** | `2` | `BRIDGE`+`PIANO` 其餘起音的 12-bit 音級集合 bitmask（`0 = NO_HARM` 無起音） | `4096` | `4096` | `4097` |
| **`vel`** | `3` | 該格所有起音之平均 MIDI velocity 分 8 級（`0..7`，每級寬 16），`8 = NO_VEL` | `9` | `9` | `10` |

- **哼唱輸入特徵 `hum` (`(B, T, 3)`)**：僅在遮罩區 `t ∈ M` 有值（其餘為 0），三個維度依序為 `[pitch - median(pitch), voiced, onset & voiced]`。因扣除該段哼唱中位數，模型只接收相對旋律輪廓。

---

## 4. 圖二公式 (1)–(15) 與程式碼對照表

| 公式 | 名稱 | 對應檔案與函式／類別 | 核心說明 |
| :---: | :--- | :--- | :--- |
| **(1)** | 格點化與遮罩 | `dataloader/POPloader_v3.py`：`tracks_to_grid`、`POP909HumInfilling.__getitem__` | 轉為 `(256, 4)` 格點，遮罩區 $M\in\{2,4\}$ 小節設為 `MASK_ID` |
| **(2)** | MIDI 增強 | `dataloader/augment_v35.py`：`MidiAugment.apply`、`shift_tokens`、`transpose_chord`、`vel_bins` | 移調 $k\in[-5,+6]$、原始力度乘 $s\sim U(0.8,1.2)$ 後分級、和弦同步移調；排除留出調（除非 `--aug-into-holdout`） |
| **(3)** | 增強的對稱性 | `models/common_layers.py`：`ChordEncoder.phi`；`dataloader/hum_degrade_v3.py`：`hum_features` | `--chord rel` 使和弦對移調不變；`hum_features` 減中位數使哼唱對移調不變 |
| **(4)** | 和弦嵌入 | `models/common_layers.py`：`ChordEncoder` | `W_c e(φ(c_k))` 查表並逐小節廣播，僅加在遮罩區 $M$ |
| **(5)** | 輸入嵌入 | `models/hum_chord_transformer_v3.py`：`HumChordTransformer.forward` | 4 個 stream embedding 相加（乘 $\sqrt{d/4}$）+ 正弦位置編碼 + 遮罩區和弦嵌入 |
| **(6)** | 哼唱來源 | `dataloader/humtrans_v35.py`：`POP909HumInfillingV35.__getitem__` | 以機率 $p=\text{bank\_p}$ 採用真實誤差移植 (A)，其餘用模擬器 $g(\cdot;\theta_g,\sigma)$ |
| **(7)** | 哼唱編碼 | `models/hum_chord_transformer_v3.py`：`HumEncoder` | 抽出遮罩格相對音高（離散 + 5 維 sin/cos 連續特徵）+ 共用 `pe[order]`，前端串接可學習 `∅` token |
| **(8)** | 語音誤差庫 | `dataloader/humtrans_v35.py`：`_units`、`ErrorBank` | 自 HumTrans TRAIN 逐音記錄音長、音符內偏差 $e_j$、起音與音尾 gap 偏差 $e_j^{\text{gap}}$ |
| **(9)** | 誤差移植 | `dataloader/humtrans_v35.py`：`ErrorBank.transplant` | 在連續記錄接下來 $K=4$ 個候選中選音長最接近者，音符伸縮、gap 截斷貼上 |
| **(10)** | Block 與輸出 | `models/hum_chord_transformer_v3.py`：`Block`、`HumChordTransformer` | 8 層 pre-LN：`SA -> tanh(α) 閘控 CA -> FFN`，接 4 個獨立線性輸出頭 |
| **(11)** | POP909 CE | `models/hum_chord_transformer_v3.py`：`ce_loss` | 遮罩區四個 stream 的交叉熵平均相加 |
| **(12)** | 風格 loss | `models/style_loss_v3.py`：`style_loss` | 分析窗 $W = M \pm 16$ 格上的閉式期望和聲 Gram 距離 + 節奏調變譜 log 均方誤差 |
| **(13)** | 真人哼唱 loss | `src/train_v35.py`：`mel_ce` | HumTrans (C) 批次在和弦關閉、伴奏全為 MASK 下計算遮罩區旋律 CE |
| **(14)** | 總損失 | `src/train_v35.py`：`main` 訓練迴圈 | $\mathcal{L} = \mathcal{L}_{\text{CE}}^{\text{POP}} + \lambda(\tau)\mathcal{L}_{\text{style}} + \mu\mathcal{L}_{\text{real}}$，含條件 dropout $0.15$ |
| **(15)** | 資訊量與交互作用 | `src/train_v35.py`：`evaluate_real`；`analysis/h2_interaction_v35.py` | 監看 $\Delta\text{NLL}_{\text{mel}}^{\text{real}}$ 與 2×2 H2 交互作用 $\Delta_{\text{int}}$ |

---

## 5. 圖表與實際程式碼的已知差異（閱讀時務必注意）

1. **增強與格點化的順序（圖二 (A) vs 式 (2)）**：
   - 圖二 `(A)` 方框畫的是「MIDI 增強 → 格點化」（對應 `--aug-mode retok`），但因 `BASS_MAX=55` 為絕對音高門檻，重新切聲部會導致移調時 bass 線比例劇烈變動（`k=-5` 為 1.65 倍、`k=+6` 只剩 0.53 倍）。
   - 因此程式碼預設採用 `--aug-mode token`（先在 `k=0` 切好四聲部，再於 token 層移調），與圖二式 (2) 一致。
2. **風格損失調變譜為平均而非總和**：
   - 圖示寫 $\sum_{b,k}$，實作 `style_loss_v3.py` 採 `mean_{b,k}`，使 2 小節與 4 小節遮罩的損失量級一致。
3. **圖示 H2 移調是否允許移進留出調**：
   - `train_v35.py` 預設**不允許**移進 `--holdout-keys`（避免資料外洩）；若要重現圖二 (D) 檢驗 $\Delta_{\text{int}}$ 的實驗設定，需顯式加上 `--aug-into-holdout`。
4. **F0 抽取工具**：
   - 圖上標示 `RMVPE / pYIN`，實作目前僅支援 `pYIN`（預設，門檻調降至 `0.25`）與選用的 `crepe`，**RMVPE 尚未實作**。
5. **訓練與推論不一致性（Train/Inference Mismatch）**：
   - 訓練時遮罩區整段同時為 `MASK_ID`；推論（`src/generate_v3.py:infill`）採由左到右逐格自回歸抽樣（`temperature=0.8`），並在抽樣時強制禁止 `REST` 後接 `HOLD`、且強制 `vel` 與起音一致。
