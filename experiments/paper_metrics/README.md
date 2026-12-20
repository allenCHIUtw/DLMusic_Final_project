# 論文指標評估（paper_metrics）

這組程式用十篇論文的指標評估 v35 主幹 a_c，指標定義見專案根目錄的「評估指標_十篇論文_公式與物理意義.md」。
它不訓練，也不改動模型和主程式，只讀取 checkpoint 做推論。

    HUMTRANS_ROOT=~/data/HumTrans POP909_ROOT=~/data/POP909-Dataset/POP909 \
        ~/.venvs/humnoise/bin/python experiments/paper_metrics/evaluate.py --split TEST --out runs/paper_metrics/TEST.json
    ~/.venvs/humnoise/bin/python experiments/paper_metrics/metrics.py        # 指標的自我檢查

選項：
- `--conds a_c clean_c`：同時比較多個模型
- `--limit 20`：先用少量資料試跑
- `--skip frontend` 或 `--skip generation`：只跑其中一部分
- `--listening 結果.csv`：計算聽測結果

配對方式、格點、cal5 延遲校正和推論前吸附，都和 experiments/align_calib 相同。所以 a_c 的 hum_acc 應該接近 runs/align_calib/TEST.json 的 cal5（0.335），可以當作重現檢查。

## 在 main 上執行

這組程式只依賴 main 上就有的 dataloader、models 和 src。align_calib 的延遲校正和 hum_snap 的吸附已經複製進 evaluate.py，逐格比對過，結果和原版完全相同。

需要準備：
- **checkpoint**：用 `--models` 指定資料夾，裡面放 `a_c_s0`、`a_c_s1`、`a_c_s2`（預設是 runs/clean_c/models，不在 git 裡）。
- **資料**：用環境變數指定路徑。
  - `HUMTRANS_ROOT`：HumTrans（TEST 和 VALID）
  - `POP909_ROOT`：POP909
  - `HUMTRANS_FULL`：HumTrans TRAIN，建校正檔時才需要
  - `HUMTRANS_FILTERED`：Dynamic HumTrans 的 filtered_test 標註，預設 ~/data/HumTrans_cnn/filtered_test
- **校正檔**：有 runs/align_calib/calib.json 就直接讀；沒有的話，會從 TRAIN 每位歌手取 5 段，建立 runs/paper_metrics/calib.json。

## 指標對照

| 部分 | 指標 | 出處 | 程式 |
|---|---|---|---|
| 前端（哼唱 → 音符） | COn、COnP、COnPOff、只看音高的 P／R／F1 | #1 Molina、#2 Dynamic HumTrans | `metrics.note_prf`、`frontend_scores` |
| | 容許差八度（論文的設定）、容許整段移調（v35 只用相對音高） | #2 | 同上 |
| | 錯誤分類：ND、PU、Split、Merged（簡化版） | #1 | `error_types` |
| 生成（遮罩區） | hum_acc、和弦音比例、接縫跳進 | v35 原有 | `src/real_hum_v3`、`src/validate_v3`、`src/eval_utils` |
| | H1：調性清晰度 | #4 Jazz Transformer | `pc_entropy` |
| | dH1：補全段和前後文的 H1 差；gs_cross：補全段和前後文小節的律動相似度 | #5 VLI | `context_scores` |
| | D_P、D_D：和原曲同一段比較的音高、音長分布重疊 | #6 Polyffusion | `polyffusion_oa` |
| | 各特徵（PC、NC、PR、PI、IOI、PCH、NLH）的 OA、KLD，以及多樣性比 | #3 Yang & Lerch | `sample_features`、`set_oa_kld` |
| 聽測 | Bradley-Terry、MOS | #7、#5 | `bradley_terry`、`mos` |
| 音訊／符號嵌入 | Fréchet 距離、FAD∞ | #8、#9、#10 | `frechet_distance`、`frechet_inf`（需要另外提供嵌入，目前沒有接上） |

## 生成端的四個比較組

| 組別 | 內容 | 用途 |
|---|---|---|
| original | 原曲該段 | 真實音樂的參考值 |
| paste | 把另一首 POP909 歌曲同長度的原曲片段直接貼進遮罩區 | 不經模型、最陽春的 A B′ C 基準 |
| a_c/hum | 真人哼唱＋和弦 | 主幹模型的實際使用情境 |
| a_c/nohum | 只給和弦 | 不跟哼唱時的對照 |

**怎麼判斷好壞：** 指標越接近 original、越遠離 paste，代表換進去的片段越自然。hum_acc 則要比 nohum 高，才代表模型真的跟著哼唱走。

## 前端的兩種參考答案

- **raw**：HumTrans 的原始 MIDI，共 769 段，在 MIDI 時間軸上比較。格點的速度和位置也取自這份 MIDI，所以分數偏樂觀。
- **filtered**：Dynamic HumTrans 修正過起訖時間的 440 段，在錄音時間軸上比較，**可以和論文的表直接比較**。論文結果：起音＋音高 F1 0.673，只看音高 F1 0.850（都是容許差八度的版本）。

## 限制

- 前端用的是 v35 實際的流程：pYIN 擷取音高，再用 MIDI 的速度量化到 16 分格。這等於「速度已知」的情況，而且起音會被吸到格點上。論文的方法則是逐幀的 CNN，兩者不是同一種系統。
- 錯誤分類和 D_P／D_D 的細節是依論文描述實作的簡化版，見 metrics.py 的 docstring。
- 沒有實作 CPI（和弦是模型的輸入，不是輸出）、SI（16 小節的視窗太短）、FAD／FMD（需要安裝 CLAP、MERT 或 CLaMP 等嵌入模型）。NLL 已經在 src/validate_v3.py 裡。
