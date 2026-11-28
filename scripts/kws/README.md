# 標準語音關鍵字辨識比賽（Speech Commands v2，12 類）

這組腳本讓我們的模型和常見的小型關鍵字辨識模型，用同一份輸入、同一套切分、同一台機器比準確率、參數量、記憶體與延遲。

## 檔案

| 檔案 | 做什麼 |
|---|---|
| `prepare.py` | 從 Speech Commands v2 與官方 v0.02 測試集產生 40 個 log-mel 頻帶 × 98 幀的特徵，寫成 `train.seq`、`valid.seq`、`test.seq`（COIMSEQ1 格式，說明在檔頭）。只需要 numpy。 |
| `baselines.py` | 訓練並評分對手：BC-ResNet-1（9,232 參數）、DS-CNN-S（23,180）、GRU、LSTM。驗證集最好的 epoch 才拿去測試集評分，`--onnx` 匯出給延遲量測。 |
| `latency.py` | 用 ONNX Runtime、單執行緒、一次一筆量 ONNX 模型的延遲中位數與程序最高記憶體。 |
| `race.sh` | 把下載、建環境、學習率掃描、多種子訓練、我們的模型、延遲量測和總結串起來，每個階段可以單獨跑、中斷後重跑會跳過已完成的部分。 |

我們的模型用 `examples/seqkmnist --seq --data-dir <feats>` 讀同一份特徵，`valid.seq` 是它的驗證集。`--cols N` 把相鄰 N 幀併成一步（N 要整除 98）。

## 每個模型都照同一套做法比

- 切分照官方清單：`validation_list.txt`、`testing_list.txt`，測試集則用另外發布的 v0.02 測試集（4,890 筆，含真實的靜音與未知字）。
- 學習率只看驗證集挑，每個模型各自掃描，不看測試集。
- 每個模型跑多個種子，報平均與標準差。
- 延遲是單執行緒、一次一筆、固定在同一顆 CPU 核心上量，每個模型在自己的程序裡跑，交錯量多輪取中位數。對手用 ONNX Runtime，我們用 `learning.FastPredictor`。

## 在 ubuntu-1 跑完整比賽

所有東西都放在 `$WORK`（預設 `/mnt/ssd1/coimnet-work/kws`），Python 環境是 `$WORK/venv` 的 uv 環境，不安裝任何全域套件。

```bash
scripts/kws/race.sh setup sweep seeds
OURS_FLAGS="<我們的配方旗標>" scripts/kws/race.sh ours latency summary
```

`race.sh` 開頭的註解列出所有環境變數（訓練裝置、學習率清單、種子數、epoch 數、延遲輪數）。
