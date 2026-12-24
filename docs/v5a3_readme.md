# V5A3 操作手冊

V5A3 只改一件事：**和弦從每小節一個，改成每格（16 分音符）一個當下和弦**。原因是 54% 的小節有兩個以上的和弦，舊版只留重疊最長的那個。另外加了總開關 `--arch` 和完整的 run 紀錄。

> 狀態：程式與回歸測試完成，**還沒有正式訓練，沒有任何成效數字**。
> 舊版檔案完全沒動；V5A1、V5A2 的權重可以直接放進 V5A3 的評估與推論。

以下指令都在專案根目錄執行，`PY=/home/r14942135/miniconda3/envs/env01/bin/python`。

## 1. 訓練

```bash
bash run_v5a3.sh jobs runs/queue_v5a3.txt    # 背景依序訓練，可關掉終端機；顯存不夠會自己等
bash run_v5a3.sh status                      # 看進度
bash run_v5a3.sh stop                        # 停止；重下第一行會接著跑
```

第一次執行會花約 1 分鐘建和弦快取。單獨訓練一個：

```bash
$PY src/train_v5a3.py --arch v5a2 --theta runs/hum_fit_v3/fit.json --aug
```

| `--arch` | 哼唱 | 每格小段 | 時間偏好 | 音高照抄 | 遮罩小節 |
|---|---|---|---|---|---|
| `v5a1` | 逐格對齊 | 1 | 關 | 關 | 2、4 |
| `v5a2` | 自由速度＋頭尾對齊 | 4 | 開 | 開 | 2、4 |

`v5a2` 用的是 V5A2 實測最好的 F4 設定。單獨寫子開關會覆蓋它，例如 `--arch v5a1 --time-bias`；不合法的組合會直接報錯。

| 和弦開關 | 預設 | 說明 |
|---|---|---|
| `--chord-path` | `token` | `bar` = 舊的每小節一個，對照用 |
| `--chord-scope` | `mask` | `all` = 前後文也加和弦 |
| `--chord-bass` | 關 | 轉位低音，例如 C/E 的 E |
| `--chord-onset` | 關 | 標出「這格換和弦」 |

## 2. 評估

```bash
$PY src/eval_v5a3.py runs/v5a2_F4_rel_M_ms1.25_aug_thfit_s0 runs/v5a3-a2_pop_token_s0 \
    --names bar token --max-stretch 1.25 --conds aligned free:0 free:0.5 free:1
```

- **基準放第一個**，程式會列出「其他模型 − 第一個」的差與 95% 信賴區間。
- 主要看 `ctr_bass_multi`、`ctr_harm_multi`（多和弦小節的和弦音比例）。通過標準：它們上升，而且 `_single` 下降不超過 0.01。
- 和弦音比例固定用逐格和弦評分，所以**不能和 V5A2 文件裡的舊 `chord` 數字比**；其他指標算法沒變。
- 預設只看驗證集。TEST 要加 `--split test --final-test`，每個 run 只能跑一次。

```bash
$PY src/compare_runs_v5a3.py runs/v5a3-*      # 比較多個 run 的紀錄與曲線
```

## 3. 推論與 demo

```bash
$PY src/infer_v5a3.py runs/<run> --song 050 --bar 20 --cut 2 --fill 2 --chord "C:maj,G:7/3 A:min"
$PY src/infer_v5a3.py runs/<run> --song 050 --bar 20 --cut 4 --hum my_hum.wav
$PY src/demo_v5a3.py runs/<run>
```

- 和弦：空白隔開小節，逗號隔開小節內的和弦（1、2 或 4 個）。
- `--arch v5a1` 的模型要跟著節拍哼，並用 `--hum-start` 指定 B 段從錄音第幾秒開始；只能切幾小節填幾小節。demo 只適合 `v5a2` 的模型錄音。
- 抽樣溫度預設 0.2（V5A2 的驗證集選定值）。

## 4. 每個 run 留下的檔案

`config.json`（全部設定）、`env.json`（程式版本與環境）、`metrics.csv`（每個 epoch 一列）、`best.pt`、`last.pt`、`curves.png`、`val_final.json`（最佳權重的完整驗證指標）。`metrics.csv` 的生成類指標每 10 個 epoch 量一次，其餘留空。

## 5. 和規格不同的地方

| 規格 | 實作 | 原因 |
|---|---|---|
| `--arch v5a2` 遮罩 1–8 小節 | 2、4 小節，加 `--max-stretch 1.25` | 實測 F4 比 1–8 小節的 `full` 好 |
| 式 (4) 根音、性質分開嵌入 | 沿用「根音×性質×調式」合用表 | 一次只改一件事；舊權重也能載入 |
| 式 (31) 切 2 填 4 用 A A B B | A B A B | 和 V5A2 相同 |
| `warp_*` 必填 | 用暫定值並警告 | 還沒有真人量測 |
| 訓練的 `--splice` | 沒有這個開關 | V5A2 訓練本來就沒有；n ≠ m 只在推論與評估（`+skip`）出現 |
| `--chord-onset` 建議開 | 預設關 | 一次只改一件事 |
| 回歸要「逐位元相同」 | 資料完全相同；模型輸出差約 1e-6 | 逐格計算的浮點誤差 |

## 6. POP909-CL

修正過拍點、小節線、調性與和弦標記的 POP909（906 首，MIT 授權）。預設位置 `/home/r14942135/data/r14942135_private/POP909-CL-Dataset`，可用 `POP909_CL_ROOT` 或 `--data-root` 換。所有指令加 `--dataset pop909_cl` 就用它。

```bash
$PY dataloader/augment_v5a3.py --build --dataset pop909_cl      # 增強快取，建一次
bash run_v5a3.sh jobs runs/queue_v5a3_cl.txt                    # 2×2 四個訓練
$PY src/eval_v5a3.py <基準 run> <其他 run> --dataset pop909_cl --max-stretch 1.25 --conds aligned free:0 free:0.5 free:1
$PY dataloader/pop909cl_v5a3.py                                 # parser 自我檢查
```

| 項目 | 原版 | CL |
|---|---|---|
| 可用歌曲／小節 | 880／69949 | 877／72707 |
| 多和弦小節 | 54.3% | 49.1% |
| 切分 val／test／train | 88／88／704 | 87／88／702 |

- **切分**：沿用 `splits/pop909_song_split.json` 的歌曲清單，換資料不換歌。
- **視窗不同**：小節線改了，兩個資料集的驗證視窗不是同一批，數字不能直接相比。
- **速度**：CL 每首固定 0.6 秒一拍（100 BPM），不是原曲速度。推論的試聽和逐格對齊錄音都用 100 BPM。
- **和弦性質**：沿用原詞彙，`+7`（4 次）併到 `aug`。
- 推論與 demo 預設用 checkpoint 訓練時的資料集。

## 7. 還沒做

- `eval_probe`、`make_listen`（試聽頁）沒有搬到 V5A3。

## 8. 自我檢查

```bash
for f in dataloader/pop909cl dataloader/chord_timeline dataloader/POPloader dataloader/hum_draft Models/hum_chord_transformer; do $PY ${f}_v5a3.py; done
```
