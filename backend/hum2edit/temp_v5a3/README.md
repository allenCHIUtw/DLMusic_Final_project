# V5A3 臨時前端接線與修改紀錄

這個實驗使用本目錄的 `v5a3_cl_best.pt`，提供與既有前端相同的
`POST /api/generate`，固定不提供和弦，並已複製加入
`POST /api/humming/transcribe`。一個 `8010` 後端同時提供轉譜與生成，
不再需要另外啟動 `8000`。原本正式前後端的程式均不修改；臨時檔案可獨立移除。

## 快速啟動

在專案根目錄執行：

```bash
bash hum2edit/temp_v5a3/run.sh
```

這會載入既有 `env.sh` 的 Python/Node 環境，先啟動 V5A3 後端
`http://127.0.0.1:8010`，再用臨時設定啟動 Vite。開啟 **這次終端機顯示的前端網址**；
如果原本的 Vite 還在跑，它不會自動換設定，新的 Vite 通常會選下一個可用連接埠。
按 Ctrl+C 停止這次啟動的服務。腳本不會停止其他既有服務。

### 使用原本的前端網址／5173

這份設定載入的就是原本的 React 前端，沒有另一套 UI。若要維持既有網址，
先停止原本占用 5173 的 Vite，再於專案根目錄啟動：

```bash
bash hum2edit/temp_v5a3/run.sh --host 0.0.0.0 --port 5173 --strictPort
```

原本轉發到 `localhost:5173` 的 tunnel 可維持不變。開啟原網址並重新整理，
即可使用原本介面呼叫 V5A3。`--strictPort` 避免無聲切換到其他連接埠。
原本的 `npm run dev` 不會自行讀取臨時設定，後續重啟時需使用上面的指令。

前端上傳來源 MIDI、選取小節，再上傳哼唱 MIDI 或錄音轉譜，按「使用這段旋律」。
生成與轉譜模式在臨時 Vite 設定中固定為 `remote`，不必改 `.env` 或前端原始碼。

錄音／音訊轉譜已複製到臨時後端 `127.0.0.1:8010`，與 V5A3 一起載入。
不會呼叫 `8000` 的服務；原本後端可以保持關閉。轉譜 adapter 是
`backend/humtrans.py` 的副本，仍讀取專案內既有 HumTrans 程式與權重，
不額外複製大型模型檔。`source env.sh` 會提供這些路徑，也可自行指定：

```bash
export HUMTRANS_SOURCE=/absolute/path/to/humming_transcription
export HUMTRANS_CHECKPOINT=/absolute/path/to/harmonic_cqt.pt
```

`HUMTRANS_MODEL` 沿用既有的 `harmonic_cqt`／`cqt_1d` 選項。
轉譜模型依原有行為優先使用 CUDA，無 CUDA 時用 CPU。
若轉譜權重缺失，生成仍可用，但轉譜 API 明確回傳 503，不會使用 mock。
`8010` 被占用時可指定：

```bash
V5A3_PORT=8011 bash hum2edit/temp_v5a3/run.sh
```

V5A3 生成預設在 CPU 執行；`V5A3_DEVICE` 只影響生成模型。如需 GPU：

```bash
V5A3_DEVICE=cuda bash hum2edit/temp_v5a3/run.sh
```

## 分開啟動／調整抽樣

第一個終端機，從專案根目錄啟動整合後端（轉譜＋生成）：

```bash
source env.sh
python -m hum2edit.temp_v5a3.server --port 8010 --device cpu --temperature 0.2 --rounds 10
```

第二個終端機，從專案根目錄啟動前端：

```bash
source env.sh
cd app
npm run dev -- --config vite.temp-v5a3.config.ts --host 0.0.0.0 --port 5173 --strictPort
```

可用 `--checkpoint /absolute/path/to/another_v5a3.pt` 更換 V5A3 權重；
`--rounds 0` 為由左到右生成，其餘為 MaskGIT 輪數。自訂後端連接埠時，
前端也要以相同的 `V5A3_PORT` 啟動。權重不相容或安全載入失敗會直接阻止啟動，
不會切回 mock。

確認連線：

```bash
curl http://127.0.0.1:8010/api/pipeline/status
curl http://127.0.0.1:8010/health
# 經 Vite 代理；將連接埠替換成這次 Vite 顯示的值
curl http://127.0.0.1:5173/api/pipeline/status
```

應看到 `configured: true`、`architecture: "V5A3"`、`chord_on: false`。
`/api/pipeline/status` 的 `configured` 檢查生成，`transcription_ready` 檢查轉譜；
`/health` 的 `ready` 檢查轉譜，`generation_ready` 檢查生成。
兩者及所有 `/api` 請求經臨時 Vite 設定都會走同一個 `8010` 後端。

## 新增檔案與作用

| 新增路徑 | 作用 |
|---|---|
| `hum2edit/temp_v5a3/bridge.py` | 安全載入權重、原生 V5A3 編碼／生成／解碼，以及既有 MIDI 合併與完整性驗證 |
| `hum2edit/temp_v5a3/server.py` | 整合 FastAPI 服務；V5A3 與轉譜模型只在啟動時載入一次 |
| `hum2edit/temp_v5a3/humtrans.py` | 由原 `backend/humtrans.py` 複製的安全轉譜模型 adapter |
| `hum2edit/temp_v5a3/transcription.py` | 複製並包裝原轉譜 API，加入請求序列化與取消時的暫存檔保護 |
| `hum2edit/temp_v5a3/run.sh` | 啟動臨時整合後端與前端並清理這次啟動的程序 |
| `hum2edit/temp_v5a3/vendor/` | 上游原始碼的固定版本副本，執行時不需 GitHub 或 POP909 資料集 |
| `hum2edit/temp_v5a3/vendor/UPSTREAM.json` | 上游 commit 與每個原始檔的 SHA-256，供核對來源 |
| `hum2edit/temp_v5a3/test_integration.py` | 使用本地真實 checkpoint 的 HTTP 與 MIDI 整合測試 |
| `hum2edit/temp_v5a3/test_transcription.py` | 轉譜 API、音訊解碼、錯誤處理及暫存檔清理測試 |
| `hum2edit/temp_v5a3/__init__.py` | 臨時 Python 套件入口 |
| `hum2edit/temp_v5a3/.gitignore` | 僅忽略這個目錄中的本地權重，不修改根目錄的 ignore 設定 |
| `app/vite.temp-v5a3.config.ts` | 沿用原 Vite 設定，將 `/api`、`/health` 轉到臨時後端，固定啟用 remote 轉譜與生成 |
| `hum2edit/temp_v5a3/README.md` | 本份修改與操作文件 |

既有的 `backend/server.py`、`app/vite.config.ts`、前端 services、模型訓練與 checkpoint
loader 均不修改，也不覆寫或轉換使用者放入的 checkpoint。

轉譜整合這一輪僅修改本目錄內的臨時 server、啟動腳本、測試與文件，
新增 `humtrans.py`／`transcription.py`／`test_transcription.py`；
目錄外只調整先前新增的 `app/vite.temp-v5a3.config.ts`。

## 音訊轉譜流程

前端音訊 → `8010/api/humming/transcribe` → ffmpeg 轉成 44.1 kHz 單聲道 PCM WAV →
既有 Dynamic HumTrans 模型 → MIDI → 原本前端的預覽／拍點處理 →
`8010/api/generate` → V5A3。轉譜使用 HumTrans 權重，不是 V5A3 checkpoint。

- 表單欄位維持 `audio`，回傳 `audio/midi`、`X-Humtrans-Model` 與 `X-Processing-Ms`。
- 上限維持 25 MB、60 秒；ffmpeg 解碼逾時為 30 秒。
- 無模型／解碼器回傳 503，不合法音訊回傳 400，過大或過長回傳 413，
  未偵測到音符回傳 422，推論內部錯誤回傳 500。
- 轉譜請求序列化；客戶端取消時等背景解碼／推論完成再刪除暫存檔。
- 模型與 API 是本地副本，無須啟動或匯入原本的 `backend/server.py`。

上游：[allenCHIUtw/DLMusic115-1_FinalProject_Xpe](https://github.com/allenCHIUtw/DLMusic115-1_FinalProject_Xpe)，
固定 commit：`ef0c26ae526ef31c5749cff3b8a0d333123befeb`。
vendor 保留原始檔，包含其資料集／評估函式，但這個服務不執行那些入口。
也不呼叫上游使用 pickle 的 `load_model`；本 adapter 直接以
`torch.load(..., weights_only=True)` 讀取 checkpoint，使用 `model_args` 建模後嚴格載入權重。

## 資料流程與臨時限制

1. API 與既有前端一致：multipart 欄位 `source_midi`、`humming_midi`、`start_bar`、
   `end_bar`，另支援 `seed`（預設 0）。小節為 0 起算、結尾不包含。
2. 來源須為 4/4、有完整小節與唯一 `MELODY`／`BRIDGE`／`PIANO` 角色的 MIDI，
   每個角色只有一個 channel。前端既有程式會替 1–3 個音符軌標註角色、補空角色軌；
   若直接呼叫 API，需自行提供這些軌名。其他拍號或未對應音軌會回傳 422。
3. 使用原生 V5A3 四串流 tokenizer 和 16 小節視窗；視窗不足處以休止填滿。
   僅編碼可見的前後文，選取區 B 全部為 MASK，沒有讀取其原始旋律作條件。
4. checkpoint 為 V5A3、POP909-CL、epoch 76，`hum_k=4`、`hum_layers=2`、
   `time_bias=True`、`copy=True`、`hum_timing=free`。訓練補全長度為 **2、4 小節**，
   建議先用這兩種；其他長度最多 16 小節可試跑，但品質未驗證。
5. 模型 `chord_on=False`，`pack_hum`／自動移調 k* 也只收到全零和弦。
   k* 可參考可見旋律；原曲伴奏作為音樂前後文仍會保留。沒有前後文時調性判定沒有保證。
6. 哼唱 MIDI 必須單音、無重疊。`free` 模式裁掉頭尾無聲、保留中間休止，
   以 MIDI 拍數將有聲跨度拉到 B；每個小段取 5 個點，以多數有聲及中位音高取樣。
   這是 MIDI 輸入橋接，不重新跑 pYIN，也不還原前端轉譜時已量化掉的細節。
   `aligned` checkpoint 則保留起始無聲與拍位置，超過 B 的哼唱會拒絕。
7. 解碼沿用 V5A3 的音高／和聲規則；BASS 路由到 BRIDGE，HARM 到 PIANO。
   這會替換 B 中的旋律及伴奏，不只替換旋律。PR 和聲是音級集合，不能保留原和聲的完整配器。
8. 合併採既有 `replace-gap-truncate-left-drop-right-tails-v1`：從 A 進入 B 的音符
   在 B 開頭截斷，從 B 延伸到 C 的舊音尾不還原。生成 B 若以 HOLD 延續 A，
   臨時解碼器會在 B 起點重新起音。完全不碰 B 的原始音符、metadata、CC 與事件順序
   由既有完整性驗證器檢查；這不保證跨邊界音符或踏板聲響與原曲相同。
9. 原有前端會依哼唱長度先調整選區及後續段落，再送來後端；這裡維持這項既有行為。
10. 生成請求有鎖避免模型同時推論；Vite 生成代理逾時設定為 300 秒。
    預設服務只監聽本機，這是本地測試工具。

成功回應為 `audio/midi`，包含 `X-Hum2Edit-Model: V5A3`、
`X-Hum2Edit-Chord-On: false` 與 `X-Hum2Edit-Kstar` 等 header。
後端紀錄會輸出每次生成的 MIDI 完整性檢查結果。

## 驗證與回復

```bash
backend/.venv/bin/python -m pytest -q hum2edit/temp_v5a3/test_integration.py hum2edit/temp_v5a3/test_transcription.py
```

測試以真實 checkpoint 在 CPU 生成，包含 HTTP 狀態、完全關閉和弦、
更換 B 的原始旋律仍得到相同結果（排除目標洩漏）、檔案頭尾補全、
選區外音符與 metadata 保留，以及不合法輸入。
這些檢查確認功能接通，不代表人工聽感或完整瀏覽器錄音流程已驗證。

第一版驗證結果（2026-12-21，當時尚未整合轉譜）：

- 臨時整合測試：8 項通過，使用這份 checkpoint 在 CPU 實際生成。
- 原有 `backend/test_server.py` 與 `tests/test_pipeline_api.py`：合計 8 項通過。
- 以 `run.sh --host 127.0.0.1 --port 5174 --strictPort` 實際啟動臨時服務，
  `GET /api/pipeline/status` 經 Vite 回傳 V5A3 ready；`POST /api/generate`
  經 Vite 回傳 HTTP 200、有效的 `audio/midi`，模型 header 為 V5A3。
- Vite 轉換後的前端模組確認 `VITE_GENERATION_MODE=remote`；`/health` 仍走原有
  轉譜服務並回報 ready。測試結束後已停止這次新增的服務；既有服務維持運行。
- Shell 語法與新增 Python 模組編譯檢查通過。未安裝新依賴、未變更環境套件。

轉譜整合後驗證：新增轉譜 API 測試 8 項、原 V5A3 整合測試 8 項、
原有後端／API 回歸測試 8 項，合計 24 項通過。
轉譜 API 測試使用替代模型及真實 ffmpeg；它們驗證 API、解碼與清理，
不代表轉譜音準。完整瀏覽器錄音與人工聽感仍需另行確認。

另已實際啟動整合後端與臨時 Vite，以合成的三個音符音訊測試真實模型：
`/api/humming/transcribe` 回傳 HTTP 200、有效 MIDI（3 個起音），
再將這份 MIDI 送至 `/api/generate`，V5A3 回傳 HTTP 200 及有效生成 MIDI。
兩個請求均經 Vite 代理到同一個 `8010`，當時沒有啟動 `8000`；
前端兩個模式也確認為 remote。測試結束已關閉這次啟動的服務。

回到原本模式：停止臨時啟動腳本，使用原本 `npm run dev` 啟動前端即可。
清除實驗時，移除 `app/vite.temp-v5a3.config.ts` 和本目錄中的新增程式／vendor／文件；
**自行保留 `v5a3_cl_best.pt`**，不必刪除 checkpoint。原本專案不需復原任何程式碼。
