# V5A3 實作規格（給 coding LLM 讀）

> 基礎：`V5A2/V5A2_LLM_spec.md`。本檔只寫 V5A3 和 V5A2 **不一樣**的地方，其餘一律照 V5A2。
> 狀態：V5A3 **沒有程式、沒有結果**。標 `TODO(CL)` 的項目要等拿到 POP909_CL 檔案才知道，不可自行編造。
> 圖：`diagrams/hum2edit_v5A3_{flow,flow_math,transformer,transformer_math}.png`，公式表 `diagrams/hum2edit_v5A3_formulas.tex`。式 (1)–(28) 沿用 V5A2 編號，◆ 式 (29)–(34) 為 V5A3 新增；圖中橘色粗框 = V5A3 改動。

## 0. 硬性規則（違反任一條就停下來問）

1. 不改任何 `*_v5a1.py`、`*_v5a2.py` 與共用模組。要改就複製成 `*_v5a3.py`。
2. 不執行訓練或建快取；只寫程式，並給出使用者要跑的指令。
3. 調參與選模型只看 val；TEST 只在最後跑一次。訓練一律 `--real-eval valid`。
4. 沒跑過的數字不能寫成結果；推測寫「待確認」。
5. 每項改動都有獨立 CLI 開關，另有總開關 `--arch`（第 1.5 節）。**`--arch v5a1` 或 `v5a2` 配 `--chord-path bar --dataset pop909` 時，輸出必須分別和 V5A1、V5A2 完全相同**（第 6 節的回歸測試）。
6. 換資料集後，舊的數字（含 V5A1 val 音高 0.514 vs 規則法 0.610 等）**不能和新資料的數字直接比**；比較一律在同一資料集上重跑。

## 1. 四個改動一覽

| # | 改動 | CLI | V5A2 值（回歸用） | V5A3 建議值 |
|---|---|---|---|---|
| A | 和弦仍在輸入端，由每小節一個改成每格一個（當下和弦） | `--chord-path {bar,token}` | `bar` | `token` |
|   | 和弦嵌入加在哪些格 | `--chord-scope {mask,all}` | `mask` | 預設 `mask`；`all`（前後文小節也帶和弦）為選做 ablation |
|   | 加和弦低音（轉位）嵌入 | `--chord-bass` | 關 | 兩者都跑 |
|   | 加「這格換和弦」旗標 | `--chord-onset` | 關 | 開（建議值） |
| B | 資料集 | `--dataset {pop909,pop909_cl}` | `pop909` | `pop909_cl` |
| C | Run 紀錄 | 永遠開（`--wandb` 選用） | — | — |
| D | 速度變形開關 | `--hum-timing {free,aligned}` | `free` | 由 `--arch` 決定 |
| E | 總開關（兼顧 V5A1／V5A2） | `--arch {v5a1,v5a2}` | — | 必填，見 1.5 |

## 1.5 總開關 `--arch {v5a1,v5a2}`（式 35）

V5A3 必須同時涵蓋 V5A1 和 V5A2 的功能。`--arch` 是一組預設值，一次設定下表所有子開關；**兩種模式都用逐格和弦 token**（`--chord-path token`），這是 V5A3 唯一共同的改動。

| 子開關 | `--arch v5a1` | `--arch v5a2` | 說明 |
|---|---|---|---|
| `--hum-timing` | `aligned` | `free` | aligned：不變形、逐格放入、m＝n |
| `--hum-res K` | 1 | 4 | 每格切幾小段 |
| `--time-bias` | 關 | 開 | 關＝logits 不加時間懲罰（等同 w→∞），就是 V5A1 的 attention |
| `--pitch-copy` | 關 | 開 | 關＝`g_t ≡ 1`，旋律頭只剩生成；k* 不進模型（規則法 baseline 仍可用） |
| `--kstar-wrong-p` | 0（不使用） | 必填（同 V5A2，建議值待定） | 只在 pitch-copy 開時有意義 |
| `--mask-bars` | {2,4} | {1,…,8} | |
| `--splice`（n≠m） | 關（m＝n） | 開 | aligned 時強制關 |
| `--ctx-drop` | 0 | 同 V5A2 設定 | |
| `--chord-path` | `token` | `token` | 兩者相同；`bar` 只用於回歸測試與 ablation |
| `--chord-scope`、`--chord-bass`、`--chord-onset`、`--dataset` | 不受 `--arch` 影響，各自設定 | 同左 | |

規則：

1. 解析順序：先套 `--arch` 的預設值，再用**使用者明寫的子開關覆蓋**。例如 `--arch v5a1 --time-bias` = V5A1 加時間偏好，可做逐項 ablation。
2. 不合法組合直接報錯，不要默默修正：`--hum-timing aligned` 配 `--splice`；`--pitch-copy` 關但 `--kstar-wrong-p > 0`；`--hum-timing free` 但沒給 `warp_*` 參數。
3. run 紀錄的 `config.json` 存「解析後」的每個子開關值，並另存 `arch` 與「哪些子開關被明寫覆蓋」，避免同名不同設定。
4. run 名稱以 arch 開頭，再接被覆蓋的子開關，例如 `v5a3-a1_cl_token_s1`、`v5a3-a1+timebias_cl_token_s1`。
5. 不給 `--arch` 時報錯（強迫每個 run 明講是哪一種）。

因此：
- `--arch v5a1 --chord-path token` ＝「V5A1 只改和弦」。和既有 V5A1（同資料集重跑）比較，就是逐格和弦的乾淨 ablation。
- `--arch v5a2 --chord-path token` ＝「V5A2 只改和弦」。
- 兩者再各配 `--chord-path bar`，就得到 2×2：{v5a1, v5a2} × {每小節和弦, 逐格和弦}。

## 2. 改動 A：逐格和弦 token（式 4、5、30）

### 2.1 現況（使用者已確認，2026-12-20）

V3、V5A1、V5A2 三個版本的 `forward` 結構相同：

```
h = Σ embed(x) * scale + pos(T)             # 四聲部 token 嵌入 + 位置
h = h + chord(chord, mask) * chord_on       # 和弦在這裡加進去（唯一入口）
c, valid = self.hum(hum, ...)               # cross-attention 的 K/V 只來自哼唱
for block in self.blocks:
    h = block(h, c, valid)                  # self-attn → cross-attn(Q=h, K/V=c) → FFN
```

- 位置：`hum_chord_transformer_v3.py:131`、`hum_chord_transformer_v5a1.py:167`、`hum_chord_transformer_v5a2.py:203`。
- 和弦每小節一個，查表嵌入後經線性層，再逐小節重複 16 格（`simple_transformer.py:63`），並乘上 `mask`（`simple_transformer.py:67`），所以只有遮罩區有和弦。
- **cross-attention 裡沒有和弦**，V5A3 也不動 cross-attention。V5A3 的和弦改動只有兩件：(1) 每小節一個 → 每格一個；(2) 可選擇讓前後文小節也帶和弦（`--chord-scope all`）。
- 和弦只在輸入加一次，靠殘差流帶過 8 層；V5A3 不改這點（每層重新注入不在本版範圍）。

### 2.2 `dataloader/chord_timeline_v5a3.py`

```python
def chord_at_cells(chord_events, cell_starts) -> np.ndarray:
    """chord_events: [(start_sec, end_sec, root, quality, bass), ...]，依時間排序。
    cell_starts: 長度 T+1 的格起點（式 29）。
    第 t 格取「格中心 (θ_t+θ_{t+1})/2 所在的和弦區間」；不在任何區間 → N。
    回傳 int 陣列 [T, 3] = (root, quality, bass)，N 用保留 id。"""

def chord_onset_flags(cells_chord) -> np.ndarray:
    """flag_t = 1[c_t != c_{t-1}]，t=0 時看 A 的最後一格（無則 1）。"""
```

- 這取代 V5A2 的 `longest_overlap`（每小節取重疊最長的和弦）。舊函式保留給 `--chord-path bar` 用。
- 主音、調式 `(τ_t, μ_t)` 也逐格查（POP909_CL 有修正調性變化）。`rel` 表示用**當格**的主音算。
- `quality` 詞彙表：`TODO(CL)`，以 POP909_CL 實際出現的性質為準；出現次數過少的性質合併成「其他」，合併表要寫進 run 紀錄。
- MIDI 增強移調 k 時：root、bass、主音一起 +k mod 12，quality 不變（同式 2）。

### 2.3 模型 `Models/hum_chord_transformer_v5a3.py`

```
Φ_t = W_c [ e_r(φ(r_t)) + e_q(q_t) + γ·e_β(φ(β_t)) + e_on(flag_t) ]      # 式 (4)
H0_t = Σ_k E_k(x̃_t^k) + P_t + a · s_t · Φ_t                             # 式 (5)
s_t = 1[t∈M]（scope=mask）或 1（scope=all）
```

- `e_on` 只在 `--chord-onset` 時存在；`γ=1` 只在 `--chord-bass` 時。
- 和弦 dropout 不變：每個樣本 `a ~ Bernoulli(0.85)`，`a=0` 時整段 Φ 都不加。
- CA 不動（記憶體本來就只有哼唱，式 11）。序列長度不變（不插入和弦 token）。
- `--chord-scope`：`mask`（預設，同舊版）＝ 乘上 mask，只有遮罩格有和弦；`all` ＝ 每一格都加當下和弦（A、C 也加）。`all` 列為選做 ablation，要和 `mask` 在同一 arch、同一 seed 下比較，並看式 (18) 的 ΔNLL_chord 與 R9。
- k*（式 26）的「和弦內音」特徵改成查第 j 小段所在格 `c_{⌊u_j⌋}` 的和弦。

自我檢查：同一小節內兩個和弦的測資，`chord_at_cells` 前 8 格與後 8 格要不同；`--chord-path bar` 時輸出與 V5A2 逐位元相同。

## 3. 改動 B：POP909_CL（式 1、29）

POP909_CL 出自 BACHI（arXiv 2510.06528）：專業樂手逐首修正 POP909 的和弦、節拍、調性、拍號（論文列出原版約 40.6% 起拍錯位、14.2% 漏標轉調、2.6% 拍號錯）。和弦拆成 root / quality / bass。論文寫「將會釋出」，**釋出狀態、檔案格式與授權都是 `TODO(CL)`**，請使用者提供實際檔案後再寫 parser。

### 3.1 `dataloader/POPloader_v5a3.py`

```python
class Pop909CLSource:
    """讀 POP909_CL 的修正版 beat / downbeat / key / time signature / chord。
    MIDI 音符仍來自原 POP909（假設 CL 只改標記；TODO(CL) 確認）。"""
```

- 格點化：第 k 拍到第 k+1 拍之間等分 4 格（式 29），小節起點 = 修正後的強拍。
- 只保留 4/4 小節組成的視窗；被排除的小節數與歌曲數寫進 run 紀錄。
- **歌曲切分**：POP909 與 POP909_CL 用**同一份** song id 清單（存成 `splits/pop909_song_split.json`，記錄 seed 與檔案雜湊）。這樣「換資料」只換標記，不換歌。
- `--dataset pop909` 時完全走 V5A2 舊路徑。
- 快取檔名要含資料集名稱與切分雜湊，避免讀到舊快取。

### 3.2 換資料後必須重跑的基準（全部在 POP909_CL val 上）

規則法（貼上＋自動對調）、V5A1、V5A2（最佳設定）。這三個數字是之後所有 V5A3 比較的分母。

## 4. 改動 C：Run 紀錄（式 34）

### 4.1 `src/runlog_v5a3.py`

每個 run 建 `runs/<run_name>/`：

| 檔案 | 內容 | 何時寫 |
|---|---|---|
| `config.json` | 全部 CLI 參數（含預設值）、資料集名稱、切分雜湊、quality 合併表 | 開始 |
| `env.json` | git commit hash、`git diff` 是否乾淨（髒就另存 `diff.patch`）、seed、torch / CUDA 版本、GPU 型號、開始時間 | 開始 |
| `metrics.csv` | 每 epoch 一列（欄位見下） | 每 epoch 結束 |
| `best.pt`、`last.pt` | 權重（best 依 val 總 NLL） | — |
| `val_final.json` | 最佳權重在 val 上的完整指標 | 訓練結束 |
| `test.json` | TEST 指標 | **只在最後跑一次**，另一個指令觸發 |

`metrics.csv` 欄位（固定順序，缺的值留空）：

```
epoch, step, wall_sec, lr, lambda_style,
train_ce, train_ce_melody, train_ce_bass, train_ce_harm, train_ce_vel, train_style,
val_nll, val_nll_melody, val_nll_bass, val_nll_harm, val_nll_vel,
val_nll_m1 … val_nll_m8,                 # 各遮罩長度 m 的 NLL
val_pitch_acc, val_onset_f1, val_onset_f1_tol1, val_d_contour, val_seam_jump,
val_ctr_melody_single, val_ctr_melody_multi, val_ctr_bass_single, val_ctr_bass_multi,
val_ctr_harm_single, val_ctr_harm_multi,  # 式 (33)
val_gain_hum,                             # NLL(無哼唱) − NLL(有哼唱)
tanh_alpha_mean, w_timebias, g_t_mean     # 監看量
```

- run 名稱 = 所有非預設開關 + seed，例如 `v5a3_cl_token_all_bass_free_s1`。
- 附一個 `src/compare_runs_v5a3.py`：讀多個 `runs/*/metrics.csv`，輸出比較表（最佳 epoch 的 val 指標）與 loss 曲線圖。
- `--wandb` 只是額外同步，本機 CSV 一定要寫。

## 5. 改動 D：速度變形開關 `--hum-timing`（式 32）

| | `free`（= V5A2） | `aligned`（切幾格填幾格） |
|---|---|---|
| 訓練：速度變形 | `warp_tempo`（式 23） | 不做（η=0） |
| 對齊 | `align_head_tail`：剪頭尾靜音、等分成 J 段 | **不剪靜音**，第 t 格的時間區間 `[θ_t, θ_{t+1})` 再等分成 K 小段 |
| 位置 | `u_j = 16m(j−½)/J` | `u_j = (t−s) + (i−½)/K`；K＝1（`--arch v5a1`）時用整數 `t−s`，與 V5A1 的位置編碼相同 |
| n 與 m | m 可 ≠ n（`splice`） | 強制 m = n |
| 推論的哼唱 | 自由哼唱，不需起點 | 跟著 B 段節拍哼；需 `--hum-start` 或用 `best_lag` 找起點 |
| `warp_*` 參數 | 必填（`TODO(F5)`，同 V5A2） | 忽略；若有給就警告 |

- `aligned` 和 V5A1 的逐格對齊相同概念，但可搭配 `--hum-res K`、`--time-bias`、`--pitch-copy`。
- 實作成 `dataloader/hum_warp_v5a3.py` 的一個函式 `place_hum(hum, mode, m, n, K, cell_starts, ...)`，訓練與推論共用。
- 我們對使用者這句話的理解是：關掉時「切幾格就填幾格、哼唱逐格對齊」。實作前請使用者確認。

## 6. 回歸測試（必寫）

1. `--arch v5a2 --dataset pop909 --chord-path bar --chord-scope mask`：固定 seed 下一個 batch 的 logits 要和 V5A2 一模一樣。
2. `--arch v5a1 --dataset pop909 --chord-path bar --chord-scope mask`：固定 seed 下一個 batch 的 logits 要和 V5A1 一模一樣（含哼唱特徵逐格對齊）。
3. `chord_at_cells` 在每小節只有一個和弦的歌上，結果要和 `longest_overlap` 一致。

## 7. 實驗順序（建議 C → B → A → D，每次只動一個變因；全部看 val）

| # | 工作 | 需要訓練 | 通過標準 |
|---|---|---|---|
| 1 | 加 run 紀錄，在 POP909 上重跑 V5A2 最佳設定 | 是 | 數字和既有 V5A2 結果一致（容許 seed 差） |
| 2 | 換 POP909_CL，重跑規則法、V5A1、V5A2 | 是 | 得到新資料上的三個基準 |
| 3 | 逐格和弦 2×2：`--arch {v5a1,v5a2}` × `--chord-path {bar,token}`（scope 固定 mask）；選做：`token` 下再比 `--chord-scope all`、±bass | 是 | 多和弦小節的 bass/harm 和弦音比例（式 33）提升，單和弦小節不下降超過 0.01（建議值） |
| 4 | `--arch v5a1` vs `v5a2`（都用 token）2×2 交叉測：訓練模式 × 測試哼唱是自由或逐格；必要時用子開關逐項加回 | 是 | 回答「自由變形讓逐格哼唱掉多少」與「aligned 模型遇到自由哼唱掉多少」 |
| 5 | ≥3 seeds、聽測 | 部分 | 結論跨 seed 一致 |

## 8. 已知風險

| 風險 | 要記錄的東西 |
|---|---|
| R6 逐格和弦讓遮罩區訊息變多、模型更依賴和弦而少看哼唱 | 式 (18) 的 ΔNLL_chord 與式 (33) 的和弦音比例，`bar` vs `token` |
| R7 POP909_CL 未公開或格式不同 | 先只寫介面，parser 等檔案；資料集名稱與雜湊寫進紀錄 |
| R8 只留 4/4 視窗後資料變少 | 排除的小節數、歌曲數 |
| R9 scope=all 讓模型只靠和弦、少看前後文 | ΔNLL_chord 在 all vs mask 下的差 |

## 9. 實作前要先問使用者的事

1. POP909_CL 檔案從哪裡拿、格式、授權；MIDI 音符是否也有修正。
2. `--hum-timing aligned` 的理解是否正確（見第 5 節），以及 `--arch v5a1` 是否要連 `--mask-bars {2,4}` 也一起還原。
3. quality 詞彙表要合併到幾類。
4. V5A2 第 7 節尚未回答的四個問題（warp 掃描範圍、`--kstar-wrong-p`、`hum_pitch_j` 定義、Ā 的投影）仍然有效。
