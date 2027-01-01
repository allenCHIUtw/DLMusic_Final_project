# Hum2Edit 16-layer Overleaf 專案

主檔：`main.tex`。請在 Overleaf 將 Main document 設為此檔案。

- `main.tex`：論文正文與結果表。
- `figures/fig1_pipeline.tex`：流程圖的 LaTeX 引用與圖說。
- `figures/fig2_architecture.tex`：16 層架構圖的 LaTeX 引用與圖說。
- `refs.bib`：參考文獻。
- `ismir.sty`、`cite.sty`、`IEEEtran.bst`：原模板依賴。
- `cc_by.*`：原模板的授權標誌圖片，模板從根目錄載入，請保留位置。

兩張圖沿用原始 Overleaf SVG 的配色與流程圖版面，內容已更新為目前的 16 層模型。`figures/*.svg` 為可編輯來源，`*.pdf` 為 LaTeX 載入的向量圖，`*.png` 為預覽。修改 SVG 後，需重新輸出同名 PDF。架構圖採跨雙欄排版，以維持文字可讀性。

可將此目錄內容上傳至既有 Overleaf 專案；若使用 ZIP 匯入新專案，解壓後主檔位於根目錄。
原始 ZIP、審查資料與先前產出的版本均保留。目前版本包含更新後的圖、正文與指標附錄；實驗數值均取自既有評估紀錄。

CA2 結果來源：`experiments/ca2_results/20261230_full/summary.csv`（僅 16bars、successful_only）。品質分數以有效生成結果計算；CA2 僅收錄已測的音符類指標；FAD／FMD／ACS 僅列 reference、heuristic baselines 與 Hum2Edit。未加入 8 小節或 corpus 指標。

精簡 16 小節核心指標附錄（19 個指標、4 張表格）：`tables/metrics_16bars.tex`，以單欄跨頁表格排版；`metrics_16bars.json` 與 `metrics_16bars.csv` 保留數值、既有信賴區間與 seed 摘要。CA2 僅採 successful_only，未納入 v5a3。附錄依正文首次引用排序：哼唱模擬設定、網頁介面截圖與說明、精簡 16 小節核心指標。
