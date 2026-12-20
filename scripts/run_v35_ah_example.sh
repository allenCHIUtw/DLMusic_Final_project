#!/usr/bin/env bash
# v3.5 / v3_AH 完整實驗流程範例（加入真人誤差移植 A + 真人樣本 C + POP909 MIDI 增強）
set -euo pipefail

# 請先確認已設定 POP909_ROOT 與 HUMTRANS_ROOT

T=runs/hum_fit_v3/fit.json

# 1. 建立 HumTrans TRAIN / VALID 快取（注意：嚴禁對 TEST 建快取進訓練）
python dataloader/humtrans_v35.py --build --splits TRAIN VALID --jobs 16
python dataloader/humtrans_v35.py  # 自我檢查誤差庫統計與 (C) 樣本格式

# 2. 建立 POP909 12 種移調 (-5..+6) 與原始力度快取
python dataloader/augment_v35.py --build --jobs 16

# 3. 訓練 v3.5 消融組與 v3_AH 主模型
# ② 僅誤差移植 (A)
python src/train_v35.py --chord rel --theta "$T" --real-w 0
# ③ 僅真人樣本 (C)
python src/train_v35.py --chord rel --theta "$T" --bank-p 0
# ④ v3.5 主模型 (A + C)
python src/train_v35.py --chord rel --theta "$T"
# ⑤ v3_AH 主模型 (A + C + POP909 MIDI 增強)
python src/train_v35.py --chord rel --theta "$T" --aug

# 4. 評估真人哼唱吻合率 (hum_acc) 與 POP909 指標
python src/real_hum_v3.py runs/v35_rel_lam0.5_bank0.5_real0.5_s0_aug_thfit --fit "$T" --n 100 --listen 6
python src/demo_v3.py runs/v35_rel_lam0.5_bank0.5_real0.5_s0_aug_thfit --fit "$T" --n 4
