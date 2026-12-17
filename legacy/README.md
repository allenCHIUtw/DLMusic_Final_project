# Legacy (v1 / v2) 歸檔程式說明

此資料夾保留學長開發初期（v1 單軌旋律補全、v2 Adapter 微調、早期 F0 誤差拆解）的原始程式碼，僅作為研究演進參考與歷史紀錄，**不再作為主線 `v3` / `v3.5` / `v3_AH` 的執行或匯入來源**。

## 檔案清單

| 原路徑 | 歸檔路徑 | 說明 |
| :--- | :--- | :--- |
| `Models/simple_transformer.py` | `legacy/models/simple_transformer.py` | v1 單軌 MELODY 和弦條件 Transformer |
| `Models/adapter.py` | `legacy/models/adapter.py` | v2 凍結底模 + 和弦 Adapter 微調 |
| `dataloader/POPloader.py` | `legacy/dataloader/POPloader.py` | v1 單音軌 dataloader（含原伺服器路徑 `/home/allenx570/...`） |
| `src/train.py` | `legacy/src/train.py` | v1/v2 訓練腳本 |
| `src/validate.py` | `legacy/src/validate.py` | v1/v2 假設驗證腳本 |
| `src/generate.py` | `legacy/src/generate.py` | v1/v2 推論與試聽腳本 |
| `analysis/hum_f0.py` | `legacy/analysis/hum_f0.py` | 早期使用 torchcrepe 的 F0 誤差拆解工具 |

> **注意**：
> 1. 原本主線程式中有用到的共用函式與常數，在搬遷時已抽出成乾淨的共用模組：`dataloader/pop_common.py`、`models/common_layers.py`、`src/eval_utils.py`、`analysis/f0_utils.py`。
> 2. 此處檔案保留原始寫法（包含原始 `from Models...` 匯入與舊路徑），若需執行舊版程式請從原專案環境或手動調整路徑後再執行。
> 3. 其他非程式碼的個人筆記／簡報檔（如 `DLFinal.md`、`Hum-to-Inpaint_專題介紹.pptx`、`REPORT.pdf`、草稿 HTML）保留在原專案 [`DLMusic115-1_FinalProject_Xpe@c5c334f`](https://github.com/allenCHIUtw/DLMusic115-1_FinalProject_Xpe) 中，未搬入小組倉庫。
