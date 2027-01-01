# Hum2Edit — Humming-Guided Symbolic Music Infilling for Local MIDI Editing

**DLMusic Final Project · Group 15**  
作者：**Ching-Ming Hu (胡景明)、Shih-Lun Chiu (邱士倫)、Hui-Ping Chen (陳薈評)、Chi-Lun Lo (羅啟倫)**

本倉庫整合 **Hum2Edit** 期末專題的完整成果，包含符號音樂補全模型程式碼（`v3` / `v3_AH` / `v5a3`）、瀏覽器端互動式前端、FastAPI + Dynamic HumTrans 後端、論文實驗評估腳本，以及最終繳交的 ISMIR 格式專題報告與 LaTeX 原始碼。

- 📄 **最終報告 PDF**：[report/Hum2Edit_Final_Report.pdf](report/Hum2Edit_Final_Report.pdf)
- 📝 **LaTeX 原始碼**：[report/latex/main.tex](report/latex/main.tex)

---

## 系統整體架構

```mermaid
flowchart LR
    subgraph Web["前端 frontend/ (React 19 + Vite)"]
        UI["Piano Roll / 可編輯和弦軌 / 波形裁切"]
        Synth["FluidSynth AudioWorklet 即時播放"]
        UI --> Synth
    end

    subgraph API["後端 backend/ (FastAPI + hum2edit)"]
        HT["Dynamic HumTrans<br/>(CNN + DP 哼唱轉譜)"]
        Gen["V5A3 / 符號補全模型<br/>(雙向 Transformer + Gated CA)"]
        Merge["Event-Preserving Merger<br/>(完整性驗證與合併)"]
        HT --> Gen --> Merge
    end

    subgraph Core["研究與訓練主線"]
        Data["dataloader/ + splits/<br/>(POP909 / POP909-CL / HumTrans)"]
        Models["models/ + src/ + analysis/<br/>(v3 / v3_AH / v5a3)"]
        Exp["experiments/paper_metrics/<br/>(16 小節評估指標)"]
        Data --> Models --> Exp
    end

    UI -- "POST /api/humming/transcribe" --> HT
    UI -- "POST /api/generate" --> Gen
    Merge -- "Edited MIDI" --> UI
```

---

## 目錄結構總覽

| 目錄 / 檔案 | 說明 |
|---|---|
| **[frontend/](frontend/)** | React 19 + TypeScript + Vite 6 網頁編輯器（FluidSynth 合成、Canvas Piano Roll、可編輯和弦軌、倒數節拍器錄音、SVG 波形裁切） |
| **[backend/](backend/)** | FastAPI 整合後端與 `hum2edit` 模組化推論／合併驗證管線（含 `temp_v5a3` 整合服務、`tests/`、`tools/`、`vendor/` 放置說明） |
| **[report/](report/)** | 最終報告 `Hum2Edit_Final_Report.pdf` 與 Overleaf-ready `latex/` 原始碼（含向量圖、UI 截圖與 `metrics_16bars.*`） |
| **[models/](models/)** | 核心模型定義（`common_layers.py`、`hum_chord_transformer_v3.py`、`hum_chord_transformer_v5a3.py`、`style_loss_*.py`） |
| **[dataloader/](dataloader/)** | POP909 / POP909-CL 16 分格點 tokenizer、HumTrans 讀取、退化模擬、自由速度變形、自動移調與 MIDI 增強 |
| **[src/](src/)** | 訓練、評估、推論、Demo 網頁與紀錄工具（涵蓋 `v3` 與 `v5a3`） |
| **[analysis/](analysis/)** | F0 抽取對齊（`f0_utils.py`）、哼唱退化參數擬合（`fit_degrade_v3.py`）與交互作用檢定 |
| **[experiments/](experiments/)** | 論文指標與對照實驗評估腳本（見 [experiments/paper_metrics/README.md](experiments/paper_metrics/README.md)） |
| **[scripts/](scripts/)** | 可重現實驗範例腳本 |
| **[splits/](splits/)** | 資料集切分設定（song-disjoint split，防資料洩漏） |
| **[docs/](docs/)** | 專案導讀與設計文件（`architecture.md`、`v5a3_*.md`、以及自 Web 原型整併的 [docs/web_pipeline/](docs/web_pipeline/)） |
| **[legacy/](legacy/)** | 歸檔的早期 `v1` / `v2` 與未再使用的 `v3` / `v3.5` 腳本（不影響主線） |
| `requirements.txt` / `.env.example` | 模型訓練／研究端套件相依與資料集路徑範本 |

> **大型檔案與外部依賴**（均已由 `.gitignore` 排除，不會提交至 Git）：
> `data/`（POP909 / POP909-CL / HumTrans）、`runs/`（訓練 checkpoint 如 `best.pt`）、`frontend/node_modules/`、`frontend/dist/`、`backend/vendor/humming_transcription/`。

---

## 快速開始

### A. 啟動 Hum2Edit 網頁編輯器（前端 + 後端）

1. **啟動後端（port `8010`）**：詳見 [backend/README.md](backend/README.md)（含 Python 套件安裝、`Dynamic HumTrans` 放置說明與 Windows / Linux 啟動指令）。
2. **啟動前端（port `5173`）**：詳見 [frontend/README.md](frontend/README.md)：
   ```bash
   cd frontend
   npm ci
   npm run dev -- --config vite.temp-v5a3.config.ts --host 127.0.0.1 --port 5173 --strictPort
   ```
3. 開啟瀏覽器前往 `http://127.0.0.1:5173`。若暫無後端與權重，可改用純前端 `mock` 模式體驗 UI。

### B. 模型訓練、評估與離線推論

```bash
pip install -r requirements.txt
cp .env.example .env
# 設定資料集路徑：
export POP909_ROOT=/path/to/POP909-Dataset/POP909
export POP909_CL_ROOT=/path/to/POP909-CL-Dataset
export HUMTRANS_ROOT=/path/to/HumTrans
```

- **`v5a3`（最新整合基準線）**：詳見 [docs/v5a3_overview.md](docs/v5a3_overview.md) 與 [docs/v5a3_readme.md](docs/v5a3_readme.md)。
- **`v3` / `v3_AH`**：詳見 [scripts/run_v3_example.sh](scripts/run_v3_example.sh) 與 [scripts/run_v35_ah_example.sh](scripts/run_v35_ah_example.sh)。
- **論文 16 小節指標評估**：詳見 [experiments/paper_metrics/README.md](experiments/paper_metrics/README.md)。

---

## 文件索引

| 文件 | 內容 |
|---|---|
| **[report/README.md](report/README.md)** | 最終報告 PDF、Overleaf LaTeX 結構與重新編譯說明 |
| **[frontend/README.md](frontend/README.md)** | 前端架構、功能清單與啟動／測試指令 |
| **[backend/README.md](backend/README.md)** | 後端 API、Dynamic HumTrans 整合、Windows/Linux 啟動說明 |
| **[docs/architecture.md](docs/architecture.md)** | 提案 vs `v3_AH` 架構解析、四聲部表示法與公式對照 |
| **[docs/v5a3_overview.md](docs/v5a3_overview.md)** | `v5a3` 逐格和弦、`POP909-CL` 與自由速度哼唱導讀 |
| **[docs/experiments_and_limitations.md](docs/experiments_and_limitations.md)** | 切分防漏規則、既有實驗結果與限制整理 |
| **[docs/extending_guide.md](docs/extending_guide.md)** | 後續擴充與修改介面地圖 |
| **[docs/web_pipeline/](docs/web_pipeline/)** | `hum2edit` 模組化管線架構、MIDI I/O、representation 與 style loss 文件 |
| **[experiments/paper_metrics/README.md](experiments/paper_metrics/README.md)** | 論文指標評估腳本說明 |
