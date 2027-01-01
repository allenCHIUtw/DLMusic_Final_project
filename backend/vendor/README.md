# 外部轉譜模型（Dynamic HumTrans）放置說明

為避免在主 repo 內嵌第三方 Git repository 或大型權重檔，本目錄預設**不包含** `humming_transcription` 原始碼與 `.pt` 權重。

## 取得方式

從本目錄（`backend/vendor/`）執行：

```bash
git clone https://github.com/shubham-gupta-30/humming_transcription.git
git -C humming_transcription checkout 55cddcbba13b22e6e979ce9f4f6e43100130e137
```

## 權重說明

- **`cqt_1d.pt`**：已包含於上方官方 repo 內，可搭配 `HUMTRANS_MODEL=cqt_1d` 直接使用。
- **`harmonic_cqt.pt`**：官方 repo 因 Git LFS 上傳問題未公開提供；若取得組員本地訓練版本，請放置於：
  `backend/vendor/humming_transcription/harmonic_cqt.pt`
  並設定 `HUMTRANS_MODEL=harmonic_cqt`（或透過 `HUMTRANS_CHECKPOINT` 指定絕對路徑）。

> `backend/vendor/humming_transcription/` 已加入根目錄 `.gitignore`，不會誤提交至 Git。
