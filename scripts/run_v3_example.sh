#!/usr/bin/env bash
# v3 基準線完整實驗流程範例（不含真人資料混訓與 MIDI 增強）
set -euo pipefail

# 請先確認已設定 POP909_ROOT 與 HUMTRANS_ROOT，或於此取消註解並修改路徑：
# export POP909_ROOT=/path/to/POP909-Dataset/POP909
# export HUMTRANS_ROOT=/path/to/HumTrans

# 1. 建立 POP909 四聲部快取並驗證與 v1 一致性
python dataloader/POPloader_v3.py

# 2. 從 HumTrans 擬合退化參數 θ_g 與等效強度 σ*
python analysis/fit_degrade_v3.py --limit 300
T=runs/hum_fit_v3/fit.json

# 3. 訓練 v3 主模型與對照組（H1–H4 與 λ ablation）
python src/train_v3.py --chord rel --theta "$T"
python src/train_v3.py --chord abs --theta "$T"
python src/train_v3.py --chord rel --theta "$T" --lam-max 0
python src/train_v3.py --chord rel --theta "$T" --holdout-keys 2 6 11
python src/train_v3.py --chord abs --theta "$T" --holdout-keys 2 6 11

# 4. 驗證（調參用 --split val，正式報告用 --split test）
python src/validate_v3.py \
  --rel runs/v3_rel_lam0.5_s0_thfit \
  --abs runs/v3_abs_lam0.5_s0_thfit \
  --rel-lam0 runs/v3_rel_lam0_s0_thfit \
  --rel-hold runs/v3_rel_lam0.5_s0_thfit_hold2-6-11 \
  --abs-hold runs/v3_abs_lam0.5_s0_thfit_hold2-6-11 \
  --fit "$T" --split test

# 5. 真人哼唱測試與 Demo
python src/real_hum_v3.py runs/v3_rel_lam0.5_s0_thfit --fit "$T" --n 100 --listen 6
python src/demo_v3.py runs/v3_rel_lam0.5_s0_thfit --fit "$T" --n 4
