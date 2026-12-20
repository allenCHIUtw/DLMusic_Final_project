# 與學長開會交接確認清單（Meeting Checklist）

本小組倉庫已將學長程式碼完成整理、去硬編碼路徑並補齊中文註解與文件；因專案內的資料集與訓練產出檔（`runs/`、`*.pt`、`*.pkl`）未納入 Git，建議與學長開會時優先確認以下項目：

## 1. 必拿的訓練資產與中間檔案（可省下大量重跑時間）
- [ ] **已擬合的退化參數檔 `runs/hum_fit_v3/fit.json`**
  - 若有此檔，訓練與驗證可直接沿用學長在 HumTrans TRAIN/VALID 算好的 $\theta_g$ 與 $\sigma^* = 1.15$，不必重跑約 1 小時的 pYIN + 格點搜尋。
- [ ] **已訓練的 Checkpoint（`runs/*/best.pt`）**
  - `v3` 正式組：`v3_rel_lam0.5_s0_thfit`、`v3_abs_lam0.5_s0_thfit`、`v3_rel_lam0_s0_thfit`、`v3_{rel,abs}_lam0.5_s0_thfit_hold2-6-11`
  - `v3.5` / `v3_AH` 組：確認學長是否已跑完 `v35_*` 與 `--aug` 模型、有哪些已完成或尚未跑（例如多 seed 實驗）。
- [ ] **已產出的評估 JSON 與 Demo 網頁**（如 `validation_v3_test.json`、`real_hum.json`、`Hum-to-Inpaint_demo.html`）。

## 2. 資料集與共用環境
- [ ] **共用伺服器存取與資料集位置**：確認組員是否都能連上同一台 Linux 機器，或如何取得 POP909 與 HumTrans（CC BY-NC 4.0）的壓縮檔／快取檔（`~/.cache/pop909_infilling/`、`~/.cache/hum_f0_v3/`、`~/.cache/humtrans_v35/`）。
- [ ] **環境版本對齊（`env01`）**：確認學長伺服器使用的 PyTorch 與 CUDA 版本（目前已知訓練使用 `bfloat16` autocast），並確認 `tensorboard` 與選用套件 `torchcrepe` 是否需要安裝。

## 3. 程式碼與研究分工確認
- [ ] **是否有未推上 GitHub 的本機改動**：本小組倉庫目前是從 `DLMusic115-1_FinalProject_Xpe@c5c334f`（2026-12-15 commit）搬遷，請確認學長手邊有無尚未 commit 的修正。
- [ ] **後續研究主攻方向**：與學長及組員拍板下一階段優先做哪一項（見 [docs/extending_guide.md](extending_guide.md)）：
  1. 補齊 `v3` vs `v3.5` vs `v3_AH` 多 seed 完整對比表
  2. 接上組員做的 **Dynamic HumTrans** 或 **RMVPE** 前端
  3. 解決 **H2 相對和弦缺失主音**的問題（`rel + tonic`）
  4. 改善推論端 **train/inference mismatch** 或伴奏 **voice-leading 後處理**
- [ ] **確認分支合併**：確認小組 review 過 `feat/migrate-v3-ah-baseline` 後即可 push 並 merge 進 `DLMusic_Final_project` 的 `main`。
