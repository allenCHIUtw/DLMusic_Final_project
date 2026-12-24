# V5A3 整併導讀：`v3_AH` → `v5a3` 升級重點

本分支已將學長倉庫 `allenCHIUtw/DLMusic115-1_FinalProject_Xpe`（`ef0c26a`）的最新 **`v5a3`** 主線與 `experiments/paper_metrics/` 評估工具完整整併進小組共用 repo，並維持全小寫 `models/`、無硬編碼私人路徑與零 `legacy/` 依賴。

> 完整的操作指令與實作規格請分別見：[v5a3_readme.md](v5a3_readme.md) 與 [v5a3_spec.md](v5a3_spec.md)。
> 架構圖：[hum2edit_v5A3_flow_math.png](assets/hum2edit_v5A3_flow_math.png)｜[hum2edit_v5A3_transformer_math.png](assets/hum2edit_v5A3_transformer_math.png)。

---

## 一、`v3_AH` → `v5a3` 最關鍵的 4 個升級

這幾個改動**剛好直接解決**我們先前在 `v3_AH` 試聽與檢查時發現的核心問題：

| 面向 | 舊版 `v3_AH` | 新版 `v5a3` | 解決了什麼問題 |
| :--- | :--- | :--- | :--- |
| **和弦解析度** | 每小節 1 個和弦（`longest_overlap`） | **每格（16 分音符）1 個當下和弦**（`chord_timeline_v5a3.py`），可選 `--chord-bass`（轉位低音）、`--chord-onset`（換和弦旗標）、`--chord-scope all` | 解決約 54% 多和弦小節（例如歌 `802` 每 2 拍換和弦）丟失一半和弦的問題 |
| **資料集支援** | 僅支援原版 POP909 | 新增 **`--dataset pop909_cl`**（`pop909cl_v5a3.py`）並共用固定歌曲切分檔 `splits/pop909_song_split.json` | 修正原版 POP909 拍點、小節線（downbeat 偏移）、調性與和弦標記問題 |
| **哼唱時序對齊** | 假設哼唱逐格對齊節拍 | 透過 **`--arch {v5a1, v5a2}`** 統一管理：<br>• `v5a1`：逐格對齊（`K=1`）<br>• `v5a2`：**自由速度＋頭尾對齊**（`K=4`、時間偏好 `time_bias`、音高照抄 `copy`） | 讓使用者不必死板跟著節拍哼唱，也支援不同長度切貼（如切 2 填 4） |
| **實驗與紀錄** | 需手動記錄與比對 | 新增 `src/runlog_v5a3.py`、`src/compare_runs_v5a3.py`、`src/eval_v5a3.py`、`experiments/paper_metrics/` | 自動記錄 `config.json`、`env.json`、`metrics.csv`、`curves.png` 與多和弦小節和弦音比例 |

---

## 二、搬遷時做了哪些整理

1. **只整併最新 `v5a3` 閉包（20 支 `*_v5a3.py` + `experiments/paper_metrics/`）**：
   - 未把中間過渡版 `v5` / `v5a1` / `v5a2` 的重複檔案全部倒進來，保持小組 repo 乾淨好讀。
   - `models/hum_chord_transformer_v5a3.py` 與 `dataloader/POPloader_v5a3.py` 內建 `_selftest()` 的舊版回歸對照區塊已改為「若本 repo 未包含舊版 `v5a1/v5a2` 則自動略過」。
2. **統一相依與跨平台路徑**：
   - `Models.` → `models.`、`dataloader.POPloader` → `dataloader.pop_common`、`Models.simple_transformer` → `models.common_layers`、`src.validate` → `src.eval_utils`、`hum_f0` → `analysis.f0_utils`。
   - 硬編碼 `/home/r14942135/...` 全數改為讀取環境變數 `POP909_ROOT`、`POP909_CL_ROOT`、`HUMTRANS_ROOT`（未設定時預設 `data/`）。
   - 文字與 JSON 輸出補齊 `encoding="utf-8"`。
3. **保留既有 `v3 / v3.5 / v3_AH` 與 Canvas Piano Roll**：
   - 原本的 `v3_AH` 程式碼與 `src/generate_v3.py` 的互動式 Piano Roll＋羅馬數字和弦列**全部保留不動**，可與 `v5a3` 並行使用。

---

## 三、常用指令速查

```bash
# 自我檢查（離線即可執行）
python dataloader/chord_timeline_v5a3.py
python dataloader/hum_degrade_v5a3.py
python models/hum_chord_transformer_v5a3.py

# 訓練（v5a3，需資料集與 fit.json）
python src/train_v5a3.py --arch v5a2 --theta runs/hum_fit_v3/fit.json --aug

# 使用修正過小節線與和弦的 POP909-CL
python dataloader/augment_v5a3.py --build --dataset pop909_cl
python src/train_v5a3.py --arch v5a2 --dataset pop909_cl --theta runs/hum_fit_v3/fit.json --aug

# 評估與比較
python src/eval_v5a3.py runs/<base> runs/<new> --names bar token --max-stretch 1.25 --conds aligned free:0 free:0.5 free:1
python src/compare_runs_v5a3.py runs/v5a3-*

# 互動式 Demo / 單曲推論
python src/infer_v5a3.py runs/<run> --song 050 --bar 20 --cut 2 --fill 2 --chord "C:maj,G:7/3 A:min"
python src/demo_v5a3.py runs/<run>
```
