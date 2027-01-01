# 專題報告（`report/`）

本目錄收錄 **Hum2Edit**（DLMusic Final Project — Group 15）最終繳交版 ISMIR 格式論文 PDF 與完整 Overleaf-ready LaTeX 原始碼。

## 目錄內容

| 路徑 | 說明 |
|---|---|
| `Hum2Edit_Final_Report.pdf` | 最終編譯完成的 ISMIR 格式專題報告 PDF（14 頁含附錄 A–D） |
| `latex/main.tex` | 論文主稿（主文 6 頁含 13 篇參考文獻 + 單欄 Appendix A–D） |
| `latex/appendix_b.tex` | 獨立的 **Appendix B**（前端操作流程截圖與功能總表） |
| `latex/refs.bib` | BibTeX 參考文獻（搭配官方 `ismir.sty` / `IEEEtran.bst`） |
| `latex/tables/metrics_16bars.tex` | **Appendix C** 完整 16 小節評估數據表 |
| `latex/metrics_16bars.{json,csv}` | 完整評估紀錄原始檔（含各 seed 與補充指標） |
| `latex/figures/fig1_pipeline.*` | 圖 1：推論與訓練流程圖（對齊內文符號的 `.svg` / `.pdf` / `.png`） |
| `latex/figures/fig2_architecture.*` | 圖 2：16 層雙向條件 Transformer 架構圖（`.svg` / `.pdf` / `.png`） |
| `latex/figures/fig_app_step*.png` | Appendix B 實機擷取的 3 張 Hum2Edit UI 流程截圖 |

## 重新編譯方式

將 `report/latex/` 整個資料夾壓縮為 `.zip`，上傳至 Overleaf（`Main document: main.tex`、`Compiler: pdfLaTeX`）即可編譯。
