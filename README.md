# DLMusic Final Project — Humming & Chord Conditioned MIDI Infilling (`v3` / `v3.5` / `v3_AH`)

本專案為台大 DL Music 期末專題小組共用倉庫，基於學長先期實作之 [`allenCHIUtw/DLMusic115-1_FinalProject_Xpe`](https://github.com/allenCHIUtw/DLMusic115-1_FinalProject_Xpe)（commit `c5c334f`）整理、補齊繁體中文註解與技術文件並搬遷而來，作為組內後續開發與實驗的統一基準線（Baseline）。

---

## 核心概念（為何和原始提案圖一不同？）

原本組內提案（見 [docs/assets/proposal_arch_fig1.png](docs/assets/proposal_arch_fig1.png)）規劃使用 **Dynamic HumTrans + Encoder–Decoder Transformer**；學長實際完成的 `v3` → `v3.5 (v3_h)` → `v3_AH` 架構（見 [docs/assets/v3_ah_arch_fig2.png](docs/assets/v3_ah_arch_fig2.png)）則採用更緊湊且專為多軌符號補全設計的路線：

- **8 層雙向 Transformer**（預設 `d=256`、`H=8`，約 **10.8M** 參數），每層以 `tanh(α)` 閘控 Cross-Attention 融入哼唱特徵。
- **16 分音符格點化 + 四聲部因式分解 Token**：每格為 `(mel, bass, harm, vel)`，並於遮罩區注入小節級和弦嵌入（`none / abs / rel`）。
- **哼唱去中位數相對編碼**：只把哼唱轉成相對旋律輪廓，調性與和聲交由前後文 A/C 與和弦決定。
- **三源混訓（`v3_AH`）**：參數化退化模擬器 $g(\cdot;\theta_g,\sigma)$ + HumTrans **真實誤差移植 (A)** + **真人哼唱樣本 (C)** + **POP909 移調／力度增強**，搭配可微閉式時頻風格損失 $\mathcal{L}_{\text{style}}$。

完整架構解析與公式對照請先閱讀 👉 **[docs/architecture.md](docs/architecture.md)**。

---

## 目錄結構

```text
DLMusic_Final_project/
├── README.md
├── requirements.txt              # 核心套件相依（torch, librosa, mido 等）
├── .env.example                  # POP909_ROOT / HUMTRANS_ROOT 環境變數範本
├── models/                       # （由原 Models/ 統一改為全小寫）
│   ├── common_layers.py          # 自 v1/v2 抽出的共用層（PositionalEmbedding, ChordEncoder, MHAttention）
│   ├── hum_chord_transformer_v3.py  # 主模型（8 層雙向 Transformer + Gated Cross-Attention）
│   └── style_loss_v3.py          # 閉式期望 Gram 矩陣 + 節奏調變譜可微風格損失
├── dataloader/
│   ├── pop_common.py             # 自 v1 抽出的共用常數、MIDI/標註解析與原子寫檔
│   ├── POPloader_v3.py           # POP909 四聲部 16 分格點 Dataset 與快取
│   ├── hum_degrade_v3.py         # 擬哼唱退化模擬器 g(mel; θ_g, σ) 與 F0 量化
│   ├── humtrans_v3.py            # HumTrans 讀取、pYIN/CREPE F0 抽取與格點對齊
│   ├── humtrans_v35.py           # v3.5 (A) ErrorBank 真實誤差移植 + (C) 真人哼唱樣本
│   └── augment_v35.py            # v3_AH POP909 移調 (-5..+6) 與力度增強
├── src/
│   ├── eval_utils.py             # 自 v1 抽出的共用指標與以歌為單位 Bootstrap CI
│   ├── train_v3.py               # v3 訓練（L_CE + λ(τ) L_style）
│   ├── train_v35.py              # v3.5 / v3_AH 訓練（加入 ErrorBank、真人樣本、MIDI 增強）
│   ├── validate_v3.py            # H1–H4 假設檢定、λ ablation 與客觀指標評估
│   ├── real_hum_v3.py            # 真人哼唱測試（HumTrans TEST → POP909 test）
│   ├── generate_v3.py            # 由左到右抽樣、渲染 MIDI/WAV 與生成試聽網頁
│   ├── demo_v3.py                # 展示用對比生成（原曲 / 切除 / 多種哼唱補回）
│   └── pack_demo_v3.py           # 將 showcase.html 音檔轉 MP3 內嵌成單一可攜 HTML
├── analysis/
│   ├── f0_utils.py               # 自 v1 抽出的 F0 抽取、best_lag 對齊與誤差拆解
│   ├── fit_degrade_v3.py         # 從 HumTrans 擬合退化參數 θ_g 與等效強度 σ*
│   └── h2_interaction_v35.py     # v3_AH 2×2 交互作用 Δ_int 檢定
├── scripts/                      # 可重現實驗範例腳本
├── docs/                         # 組員導讀與文件
│   ├── architecture.md
│   ├── experiments_and_limitations.md
│   ├── extending_guide.md
│   ├── meeting_checklist.md
│   └── assets/
└── legacy/                       # 歸檔的 v1/v2 原始程式（見 legacy/README.md）
```

> **說明**：`models/common_layers.py`、`dataloader/pop_common.py`、`src/eval_utils.py`、`analysis/f0_utils.py` 為搬遷時從舊版抽出的純淨共用模組，使主線程式完全不依賴 `legacy/`。

---

## 快速開始

### 1. 安裝環境與設定資料路徑
```bash
pip install -r requirements.txt
cp .env.example .env
# 在終端機匯入環境變數（Linux/macOS）：
export POP909_ROOT=/path/to/POP909-Dataset/POP909
export HUMTRANS_ROOT=/path/to/HumTrans
```
*(若暫無資料集，可先執行離線自我檢查驗證模型與退化器邏輯：`python models/hum_chord_transformer_v3.py`、`python dataloader/hum_degrade_v3.py`。)*

### 2. 建置快取與擬合哼唱參數
```bash
python dataloader/POPloader_v3.py                         # 建 POP909 快取並驗證與 v1 一致
python analysis/fit_degrade_v3.py --limit 300             # 擬合 θ_g 與 σ* → runs/hum_fit_v3/fit.json
python dataloader/humtrans_v35.py --build --jobs 16       # 建 HumTrans TRAIN/VALID 快取（嚴禁建 TEST）
python dataloader/augment_v35.py --build --jobs 16        # 建 POP909 12 種移調快取（v3_AH 用）
```

### 3. 訓練、評估與 Demo
```bash
T=runs/hum_fit_v3/fit.json
# 訓練 v3_AH 主模型（A 誤差移植 + C 真人樣本 + POP909 增強）
python src/train_v35.py --chord rel --theta $T --aug

# 驗證 H1–H4（報告數字用 --split test）
python src/validate_v3.py --rel runs/v35_rel_lam0.5_bank0.5_real0.5_s0_aug_thfit --fit $T --split test

# 真人哼唱測試（HumTrans TEST，僅供最終評估）
python src/real_hum_v3.py runs/v35_rel_lam0.5_bank0.5_real0.5_s0_aug_thfit --fit $T --n 100 --listen 6

# 產出多風格對比試聽網頁
python src/demo_v3.py runs/v35_rel_lam0.5_bank0.5_real0.5_s0_aug_thfit --fit $T --n 4
```

更多執行範本見 [scripts/run_v3_example.sh](scripts/run_v3_example.sh) 與 [scripts/run_v35_ah_example.sh](scripts/run_v35_ah_example.sh)。

---

## 團隊文件索引

- **[docs/architecture.md](docs/architecture.md)**：圖一 vs 圖二比較、四聲部表示法、圖二式 (1)–(15) 程式碼對照表、圖表與實作差異清單
- **[docs/experiments_and_limitations.md](docs/experiments_and_limitations.md)**：資料集切分防漏規則、既有實驗結果（H1–H4、真人 `hum_acc`）與已知限制
- **[docs/extending_guide.md](docs/extending_guide.md)**：組員後續接手修改介面地圖（換前端、修 H2 相對和弦、改解碼、擴充伴奏）
- **[docs/meeting_checklist.md](docs/meeting_checklist.md)**：向學長交接開會時必問的資產與確認清單
- **[docs/v5a3_overview.md](docs/v5a3_overview.md)**：**`v5a3` 整併導讀**（逐格和弦 token、`POP909-CL` 支援、自由速度 `--arch {v5a1, v5a2}`、`runlog` 與評估工具；詳見 [v5a3_readme.md](docs/v5a3_readme.md) 與 [v5a3_spec.md](docs/v5a3_spec.md)）
- **[experiments/paper_metrics/README.md](experiments/paper_metrics/README.md)**：論文指標評估腳本說明
