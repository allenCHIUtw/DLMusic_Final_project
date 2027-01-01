# Hum2Edit 後端與模組化管線（`backend/`）

整合 **FastAPI** API 服務、**Dynamic HumTrans** 哼唱轉譜與 `hum2edit` 模組化推論／合併驗證管線（Ports & Adapters）。

## 目錄結構

| 路徑 | 說明 |
|---|---|
| `server.py` | 原版轉譜後端（port `8000`），提供 `/health`、`/api/humming/transcribe` 並掛載 `pipeline_api.py` |
| `pipeline_api.py` | 抽象生成 router（上傳限制、請求序列化鎖、取消保護、`/api/pipeline/status`） |
| `humtrans.py` | Dynamic HumTrans 安全載入 adapter（`weights_only=True`） |
| `hum2edit/` | 核心套件（`domain.py`、`ports.py`、`workflows.py`、`cli.py`、`adapters/`、`models/`） |
| `hum2edit/temp_v5a3/` | 整合後端（port `8010`）：同時提供 HumTrans 轉譜與 `V5A3` 生成（支援 `chord_on` 條件） |
| `vendor/` | 外部轉譜模型放置說明（見 [vendor/README.md](vendor/README.md)） |
| `tests/`、`tools/` | 單元測試、整合測試與資料檢查工具 |
| `main.py`、`pyproject.toml` | `hum2edit` CLI 入口（`python main.py train --dry-run` 等） |
| `requirements.txt`、`requirements-model.txt` | API 與模型推論相依套件 |

## 前置準備

1. **安裝依賴**（建議 Python 3.11+，並確認系統已安裝 `ffmpeg`）：
   ```bash
   pip install -r backend/requirements.txt -r backend/requirements-model.txt
   ```
2. **放置 Dynamic HumTrans**（選用，錄音／音訊轉譜需要）：
   請依 [vendor/README.md](vendor/README.md) clone `shubham-gupta-30/humming_transcription`（並視需要放入 `harmonic_cqt.pt` 或使用內建 `cqt_1d.pt`）。
3. **指定 `V5A3` 權重**：
   可使用本 repo 的 `runs/v5a3_cl/best.pt`（透過環境變數 `V5A3_CHECKPOINT` 指定）。

## 啟動整合後端（port `8010`）

### Windows PowerShell

```powershell
cd backend
$env:V5A3_CHECKPOINT = "..\runs\v5a3_cl\best.pt"
$env:V5A3_DEVICE = "cuda"   # 或 "cpu"
$env:HUMTRANS_MODEL = "cqt_1d"   # 若有 harmonic_cqt.pt 可改為 "harmonic_cqt"
$env:HUMTRANS_SOURCE = (Resolve-Path "vendor\humming_transcription").Path
$env:HUMTRANS_CHECKPOINT = Join-Path $env:HUMTRANS_SOURCE "cqt_1d.pt"
python -m hum2edit.temp_v5a3.server --port 8010 --device cuda
```

### Linux / macOS

```bash
cd backend
export V5A3_CHECKPOINT="$(realpath ../runs/v5a3_cl/best.pt)"
export V5A3_DEVICE=cuda
export HUMTRANS_MODEL=cqt_1d
export HUMTRANS_SOURCE="$(realpath vendor/humming_transcription)"
export HUMTRANS_CHECKPOINT="$HUMTRANS_SOURCE/cqt_1d.pt"
python -m hum2edit.temp_v5a3.server --port 8010 --device cuda
```

啟動後可驗證：
- `GET http://127.0.0.1:8010/api/pipeline/status`
- `GET http://127.0.0.1:8010/health`

## 主要設計重點

- **非破壞性合併驗證**：`hum2edit/adapters/merging.py` 採用 `replace-gap-truncate-left-drop-right-tails-v1` 政策，確保選區 `B` 以外的音符、metadata 與事件順序完整保留。
- **真實 MIDI 容錯讀取**：`MidoMidiIO` 提供 opt-in 的 `malformed_notes="ignore"` 選項（`V5A3Bridge` 已啟用），可略過孤立 `note_off`、零長度音符與未關閉 `note_on` 並記錄於 `diagnostics`。
- **詳細文件**：更多模組契約與設計說明見 [../docs/web_pipeline/](../docs/web_pipeline/)。
