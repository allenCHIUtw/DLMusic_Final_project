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

## `legacy/v3_ah/`：未被 `v5a3` 與 `paper_metrics` 引用的 v3 / v3.5 / v3_AH 腳本

以下 7 支檔案在升版至 `v5a3` 後已無任何現行模組匯入，改為歸檔保存（不直接刪除，以便未來需要重訓對照組或查閱歷史邏輯時參考）：

| 原路徑 | 歸檔路徑 | 說明 |
| :--- | :--- | :--- |
| `src/train_v3.py` | `legacy/v3_ah/src/train_v3.py` | v3 訓練腳本（已被 `src/train_v5a3.py` 取代） |
| `src/train_v35.py` | `legacy/v3_ah/src/train_v35.py` | v3.5 / v3_AH 訓練腳本（已被 `src/train_v5a3.py` 取代） |
| `src/demo_v3.py` | `legacy/v3_ah/src/demo_v3.py` | v3 多風格對比 Demo（已被 `src/demo_v5a3.py` / `infer_v5a3.py` 取代） |
| `src/pack_demo_v3.py` | `legacy/v3_ah/src/pack_demo_v3.py` | 打包 v3 `showcase.html` 的單次工具 |
| `dataloader/augment_v35.py` | `legacy/v3_ah/dataloader/augment_v35.py` | v3_AH POP909 增強（已被 `dataloader/augment_v5a3.py` 取代） |
| `dataloader/humtrans_v35.py` | `legacy/v3_ah/dataloader/humtrans_v35.py` | v3.5 ErrorBank / 真人樣本（已被 `dataloader/hum_data_v5a3.py` 取代） |
| `analysis/h2_interaction_v35.py` | `legacy/v3_ah/analysis/h2_interaction_v35.py` | v3_AH H2 2×2 交互作用檢定 |

> **刻意保留於主目錄的 9 支 `v3` 檔案**：
> - `analysis/fit_degrade_v3.py`：`v5a3` 仍沿用它擬合退化參數檔 `runs/hum_fit_v3/fit.json`。
> - `dataloader/{POPloader_v3, hum_degrade_v3, humtrans_v3}.py`、`models/{hum_chord_transformer_v3, style_loss_v3}.py`、`src/{generate_v3, real_hum_v3, validate_v3}.py`：仍被 `experiments/paper_metrics/evaluate.py` 直接匯入，且可做 `v3_AH` 舊 checkpoint 的推論與評估。

> **注意**：
> 1. 原本主線程式中有用到的共用函式與常數，在搬遷時已抽出成乾淨的共用模組：`dataloader/pop_common.py`、`models/common_layers.py`、`src/eval_utils.py`、`analysis/f0_utils.py`。
> 2. 此處檔案保留原始寫法（包含原始 `from Models...` 匯入與舊路徑），若需執行舊版程式請從原專案環境或手動調整路徑後再執行。
> 3. 其他非程式碼的個人筆記／簡報檔（如 `DLFinal.md`、`Hum-to-Inpaint_專題介紹.pptx`、`REPORT.pdf`、草稿 HTML）保留在原專案 [`DLMusic115-1_FinalProject_Xpe@c5c334f`](https://github.com/allenCHIUtw/DLMusic115-1_FinalProject_Xpe) 中，未搬入小組倉庫。
