# 記憶體與執行時間

目前已量測 CPU 人工範例訓練、官方連線表的完整讀取、接線圖建構、保存與讀回，以及 2026-09-24 真實 MaleCNS 全圖的一次更新短訓練與保存恢復（見[全圖一次更新實測](#完整圖一次更新短訓練2026-09-24)）。**完整圖到達標成績所需的更新次數與時間仍無數字。** 以下資料可用於判斷開發與資料檢查成本，不能換算成訓練完整模型需要多久。

## PPO 人工走廊訓練（2026-09-22）

`coimnet examples run gridnav --method ppo` 使用 12 個連續動態節點、96 條連線、156 個可訓練參數，三個 seed 各更新 200 次，每個 seed 在訓練前後各評估 40 個 episode。這是 CPU 範例，沒有載入 MaleCNS，也沒有使用稀疏 GPU 核心。

每台以同一份 439 檔來源建置後，啟動兩個獨立程序量測。時間包含初始化、收集、訓練、評估與 JSON 輸出，不含編譯；沒有清除快取或隔離其他系統工作。macOS 使用 `/usr/bin/time -l` 的 bytes，Ubuntu 使用 `/usr/bin/time -v` 的 KiB 再乘 1024。原始日誌、程式與來源指紋、逐次耗時及最高程序 RSS 見 [LRN-09 量測紀錄](../evidence/LRN-09/verification.json)。

同平台兩次完整報告須逐位一致，跨平台的快照摘要不要求相同。這個範例只比較固定小型任務的訓練前後回報，不能推算完整果蠅圖的訓練時間、記憶體或達標預算。

| 平台 | 第一次／第二次耗時 | 第一次／第二次最高程序 RSS |
| --- | --- | --- |
| Mac Apple M3，CPU | 0.33／0.33 秒 | 26,296,320／26,427,392 bytes（最高約 25.2 MiB） |
| Ubuntu 1，CPU | 1.52／1.56 秒 | 28,905,472／28,807,168 bytes（最高約 27.6 MiB） |

兩台的硬體與執行環境不同，此表不作同等硬體的效能排名。

## ASR 人工音調範例（2026-09-23）

`coimnet examples run asr` 在 Mac Apple M3 的 CPU 上產生四組共 40 筆人工音調，依說話者／場次分成 30 筆訓練、10 筆測試，訓練 10 個 epoch。測試音訊共 2.64 秒，串流分塊為 173 個樣本。它沒有載入 MaleCNS，也沒有使用自然語音。以同一份獨立建置的執行檔連跑兩次；牆鐘時間包含程序啟動、資料生成、訓練、評估與 JSON 輸出，不含編譯。未清除快取或隔離其他工作；量測前的 `uptime` load average 為 8.56／14.10／10.80，兩次耗時差異不能單獨歸因於程式。[指令、組態與原始日誌](../evidence/TSK-02/verification.json)

| Mac 執行 | 完整程序牆鐘時間 | 最高程序 RSS | 報告內訓練時間 | 10 筆串流離線計算時間 |
| --- | --- | --- | --- | --- |
| 第一次 | 0.80 秒 | 29,097,984 bytes（約 27.8 MiB） | 0.242 秒 | 0.0286 秒 |
| 第二次 | 0.30 秒 | 28,868,608 bytes（約 27.5 MiB） | 0.245 秒 | 0.0290 秒 |

串流數字只計本機逐塊推論，不含麥克風、音訊傳輸或現場等待；最慢單次 `Feed` 分別約 0.42／0.39 毫秒，不代表字詞對齊精度或可部署服務延遲。這些數字不能推算自然語音資料集或完整果蠅圖的訓練需求；`ReadDataset` 預設有每檔 64 MiB 原始資料、512 MiB 處理緩衝估算、全批 2 GiB 處理緩衝估算限制，但仍會把所有處理後樣本留在記憶體，限制也不是程序 RSS 上限。`Stream.Save`／`LoadStream` 的完整檔案上限為 64 MiB，這是檔案格式界線，不是保存或讀取時的程序 RAM 上限；超過此大小的個體快照目前不能用這組 API 落盤。

## Mini LibriSpeech 真實語音小樣本（2026-09-24）

從 [OpenSLR SLR31](https://www.openslr.org/31/) 的 CC BY 4.0 發布包選六筆語音，轉成 16 kHz 單聲道 PCM16 WAV，以 `examples/realasr` 匯入、按說話者／場次分成四筆訓練與兩筆保留、每筆只更新一次，之後做獨立推論及評估。Mac Apple M3 上一個已建置程式的完整程序耗時 1.10 秒、最高 RSS 31,621,120 bytes（約 30.2 MiB）；另一次重跑的 JSON 位元組相同。耗時包含程序啟動、匯入、一次訓練和評估，不含下載、轉檔與編譯，未清除快取。保留集 CER 0.943 → 0.981、WER 1.0 → 1.0，沒有學習改善。[來源、設定、指紋、命令與報告](../evidence/TSK-11/real-asr-20260924/verification.json)只支持小型真實資料流程，不可換算成完整語音模型或 MaleCNS 全圖訓練的時間與記憶體。

## 真實文字與單字元 OCR 小樣本（2026-09-24）

以下都在 Mac Apple M3 以已建置執行檔各量一次完整程序，未清除快取或隔離其他工作；時間含匯入、訓練、保留集評估與輸出，不含下載及編譯。兩個範例各自以相同執行檔重跑，JSON 逐位元組一致。原始資料留在 Git 外，數值僅代表固定小樣本的工程驗收。

| 範例與資料 | 訓練／保留範圍 | 更新 | 牆鐘時間 | 最高 RSS | 保留集觀察 |
| --- | --- | ---: | ---: | ---: | --- |
| [Gutenberg 英文文字](../evidence/TSK-11/real-text-20260924/verification.json) | 三本書各 8 KiB，兩個來源訓練、一個來源保留 | 390 | 8.13 秒 | 79,134,720 bytes | 困惑度 260.18 → 14.18；前 1,024 bytes 的下一字節正確數 1 → 306 |
| [KMNIST 單字元 OCR](../evidence/TSK-11/real-ocr-20260924/verification.json) | 官方 60,000／10,000 筆中各選 1,000／200 筆 | 1,000 | 1.47 秒 | 133,070,848 bytes | 單字元 CER 4.74 → 0.90；完全正確比例 0 → 0.10 |

文字生成的留出困惑度下降，但實際續寫仍是破碎片段；KMNIST 每張圖只有一個字，不能當整頁 OCR 的速度或品質。兩者也沒有使用 MaleCNS 全圖。Insyra 曾在文字執行日誌顯示 Metal session，但這不是 CoImNet 稀疏核心或文字模型使用 GPU 的證據。

## KMNIST 跨框架量測（2026-10-18）

雲端 VM（Intel Xeon、單執行緒）上，CoImNet 單字元 OCR 與同參數量的 PyTorch MLP 各在新程序量 2,000 張測試圖。CoImNet 71.25%、23,568 參數、程序 RSS 峰值 57.8 MiB、p50 0.155 ms；PyTorch 71.75%、22,926 參數、242.9 MiB、p50 0.018 ms。CoImNet 只有記憶體較少，且其中約 20 MiB 是 Go 垃圾回收餘裕（`GOGC=25` 時 41.1 MiB）。同日加入推論張量快取後 CoImNet p50 降為 0.084 ms，正確率不變。量測方式見 ENG.md，證據與重跑命令見 [bench-kmnist-20261018](../evidence/bench-kmnist-20261018/README.md)。

## KMNIST float32 快速推論（2026-11-06）

`learning.Network.CompileFastPredict` 是選用的推論路徑：核心改用 float32（`dynamics.Infer32`，每個節點的入邊連續存放、四個累加器），輸入投影與讀出仍是 Insyra float32 矩陣乘法、不建 tape。量測環境為雲端 4 核 Xeon（AVX2／AVX-512），Go 1.26.9，`seqkmnist --load --bench` 的 batch 1、單執行緒協定，2,000 張、暖身 50 張。模型是 n512、k36、512 個讀出節點、softsign 閘門與活化的 29,184 參數模型，在同一台機器訓練 3 個 epoch（測試集 0.9070）。

| 路徑 | p50 | p90 | p99 |
| --- | --- | --- | --- |
| `Trainer.Predict`（float64 核心） | 0.611 ms | 0.659 ms | 1.707 ms |
| `FastPredictor`（float32 核心） | 0.413 ms | 0.612 ms | 0.807 ms |

整個測試集 10,000 張的 argmax 與 `Trainer.Predict` 全部一致，logit 最大差 3.81e-6；正確率同為 0.9070。只看核心（`dynamics` 的 `BenchmarkInfer32K22`／`K36`，n512、28 步）：k22 280→245 µs、k36 550→363 µs。純量 gather 每條邊約 0.6–0.7 ns，已接近讀取上限，batch 1 要再快需要改接線（例如 `seqkmnist --wiring block8`）讓向量指令不必 gather。

## 語音配方的快速推論（2026-11-08）

語音指令的勝出配方（swap 接線、自環、sigmoid 閘門、tanh 活化，416 個節點、約 22,500 條邊、28 步）在 ubuntu-1 單執行緒 batch 1 量到 `FastPredictor` 1.9 ms，GRU h84 是 1.23 ms。剖析後核心時間約一半是邊的加總，約四成是每顆神經元每步各一次的 sigmoid 與 tanh（原本以 float64 的 `math.Exp`、`math.Tanh` 計算）。

- sigmoid 改成 float32 的 `expNeg32`（Cephes expf 多項式），以位元遮罩選正負號，沒有分支；相對誤差 1.9e-7。
- tanh 改成 13/6 次有理函數（Eigen 的 float tanh 近似），不用指數函數；絕對誤差 3.6e-7。`TestFloat32TanhAndSigmoidAreAccurate` 在 ±30 的密集格點上釘住這兩個誤差。
- sigmoid 閘門配 tanh 的組合另有展開的迴圈 `stepSigmoidTanh`；每條邊的權重與來源包成一個 64 位元字，加總時每條邊少讀一次記憶體。
- `dynamics` 的 `BenchmarkInfer32Speech`（同形狀、隨機參數）在雲端 4 核 Xeon 上，最佳值從 0.775–0.789 ms 降到 0.547–0.559 ms，約快 1.42 倍。ubuntu-1 的新數字待量測。

2026-11-11 在 ubuntu-1（AMD FX-4300）量真正訓練好的 checkpoint（seed 2，test .9524）：`FastPredictor` 1.75 ms，GRU h84 1.22–1.27 ms。剪掉一半的邊只省約 20% 的時間，所以那台機器上大部分時間花在每一步、每顆神經元固定要做的閘門與活化計算，不在邊上。這段在 amd64 上改用 SSE2 一次算 4 顆神經元（`stepSigmoidTanhSSE`，組合語言，每一步運算與 Go 迴圈同序，`TestSSEStepIsBitIdentical` 檢查結果逐位元相同；有 `gate_state` 的模型與其他架構仍走 Go 迴圈）。雲端 Xeon 上 `BenchmarkInfer32SpeechParts/step` 從 9.7 µs 降到 2.5 µs，整個核心從 0.55 ms 降到約 0.44 ms。

2026-11-28 ubuntu-1 量 6ea7cd50：延遲仍是 1.755 ms，因為實際訓練的語音模型用 softsign 活化，SSE2 路徑只接了 tanh；那台機器上核心約 1 ms（每步沿邊加總 29.7 µs、閘門與活化 6.6 µs），核心以外約 0.75 ms。之後 SSE2 路徑也支援 softsign（`stepSigmoidSSE`，雲端 `step-softsign` 8.0 → 1.7 µs），`FastPredictor` 的輸入投影與讀出改成 float32 迴圈、只配置回傳的 logits（每次呼叫 26 次配置、34 KB 降到 1 次、80 B）。雲端 `BenchmarkFastPredictSpeech`（同形狀、隨機參數、softsign）從 0.75–0.84 ms 降到 0.43–0.53 ms。

`learning.Network.CompileFastPredictPruned(p, drop)` 會在編譯時略去 |有效權重| 最小的 `drop` 比例核心邊（權重 float32 為 0 的邊 `Infer32` 一律不加總），加總的工作量隨保留的邊數下降。剪過的是不同的模型，準確率要另外量測：`seqkmnist --load CKPT --fast-predict --prune 0.25 --val-count N` 會印出驗證集與測試集準確率，以及和未剪模型的 argmax 一致數；加上 `--bench` 時模型名稱標上剪掉的邊數，參數量也扣掉它們。

## 標準語音關鍵字比賽的流程（2026-11-28）

之前的語音結果用的是我們自己的特徵（每筆 28 步、28 個 uint8 值），沒辦法和論文上的模型直接比。`scripts/kws/` 改用標準做法：Speech Commands v2 的 12 類、官方切分清單、另外發布的 v0.02 測試集、40 個 log-mel 頻帶 × 98 幀。我們的模型用 `seqkmnist --seq` 讀同一份檔案，對手是 BC-ResNet-1、DS-CNN-S、GRU、LSTM，延遲在 ONNX Runtime 單執行緒一次一筆量。做法與指令見 [scripts/kws/README.md](../scripts/kws/README.md)。

雲端 4 核 Xeon 只用來確認流程能跑：每個對手訓練 1 個 epoch 都能學（驗證集 39%–80%），ONNX Runtime 單筆延遲 BC-ResNet-1 0.45 ms、DS-CNN 0.37 ms、GRU h80 與 LSTM h80 約 0.18 ms。ONNX Runtime 的 GRU 比之前拿來比的 PyTorch GRU 快很多，而 98 步的輸入會讓我們的模型每筆多做約 3.5 倍的步數，所以延遲要在 ubuntu-1 用這套流程重新比，之前 28 步的勝負不能沿用。

## 區塊接線的向量加總（2026-12-01）

標準語音特徵上，我們的模型（每步併 2 幀，49 步）在 ubuntu-1 單筆要 2.27 ms，ONNX Runtime 的 GRU h80 只要 0.48 ms。時間大多花在沿邊加總：每條邊都要按來源編號去讀一個位置不固定的輸出，向量指令幫不上忙。`Infer32` 現在會把一顆節點「來自同一個對齊 8 格窗口的 8 條邊」整理成一個區塊，加總時連續讀 8 個輸出和 8 個權重，在 amd64 上用 SSE 一次乘加 4 個（`blockDotSSE`，結果和 Go 迴圈逐位元相同）。其他邊照舊逐條加總，所以任何接線都能用，只有 `seqkmnist --wiring block8` 這種整窗接線才會變快。雲端 Xeon 上 416 節點、每節點 56 條入邊、49 步：隨機接線 0.68–0.77 ms，block8 0.34–0.36 ms，約快 2 倍。雲端用標準特徵訓練（seed 0、每步併 2 幀、lr 0.01、416 節點、每節點 56 條入邊）：隨機接線 val .9420、test .9452、單筆 0.83 ms，block8 val .9440、test .9442、單筆 0.52 ms，準確率沒有變差。

`seqkmnist --wiring tile8` 更進一步：每 8 顆對齊的相鄰節點共用同一組窗口，邊就排成一塊塊 8×8 的小矩陣。`Infer32` 把這種小矩陣存成一塊，一個來源讀一次就同時乘給 8 顆節點（`tileDotSSE`，同樣與 Go 迴圈逐位元相同）。雲端同形狀的核心 benchmark 在背景有訓練時量到 block8 0.44 ms、tile8 0.24–0.34 ms，tile8 用同樣設定訓練：val .9393、test .9417，比隨機接線低約 0.3 個百分點（只有 1 個種子）。端對端單筆延遲：隨機 0.83 ms、block8 0.52 ms、tile8 0.38 ms。之後 `FastPredictor` 的輸入投影和讀出改用 SSE（`axpy32`，與 Go 迴圈逐位元相同），tile8 再降到 0.28 ms，比隨機接線快約 3 倍。

## 部署時的記憶體量法（2026-12-05）

ubuntu-1 上 tile8 語音模型的記憶體峰值是 361 MB，ONNX Runtime 的 GRU 只有 131 MB。差距大多不在模型本身：`--load` 會把整個測試集讀成 float64（4,890 筆 × 98 幀 × 40 值，約 153 MB），還會建一份訓練用的 float64 模型去評分，Go 的垃圾回收又會讓記憶體長到存活資料的大約兩倍。對手的 `scripts/kws/latency.py` 只把測試集存成 float32。

`seqkmnist --lean`（搭配 `--seq --load --fast-predict --bench`）改成部署時的做法：解開存檔後只編出 float32 的 `FastPredictor`，測試集存成一整塊 float32，用 `FastPredictor.Predict32` 直接吃 float32 輸入來評分和計時，不建訓練用的模型。雲端同一個 tile8 存檔：記憶體峰值 353 MB → 169 MB，準確率 .9417 與延遲都和原本的路徑相同。`scripts/kws/race.sh` 的延遲階段改用 `--lean`。

## 自迴路改成一次向量加（2026-12-06）

tile8 模型開了 `--self-loops`，每顆節點除了 8×8 方塊之外，還剩一條連回自己的邊。這條邊讓 `Infer32` 每一步都得逐顆節點跑一次通用的單邊迴圈，剖析顯示這段迴圈約佔預測時間的 25%。`CompileInfer32` 現在把方塊和區塊打包完之後剩下的自迴路收進一個逐節點的權重向量；如果剩下的就只有自迴路，每一步用一次 SSE 向量加（輸入 + 自迴路 × 輸出 + 方塊總和）收尾，不再逐顆跑迴圈。向量加和 Go 迴圈的結果逐位元相同。雲端同一個 tile8 存檔交錯量 3 輪：0.33–0.34 ms → 0.24–0.28 ms，準確率 .9417 不變。

`FastPredictor` 的輸入層（80 個輸入 × 77 顆輸入節點）原本對每個輸入值各呼叫一次 axpy，77 個輸出要來回讀寫記憶體 80 次。現在改成 `gemv32`：每次把 16 個輸出留在暫存器裡，把 80 個輸入一路加完才寫回，每個輸出相加的順序跟原本一樣，結果逐位元相同。只量輸入層時，雲端從每步約 1.15 µs 降到 0.65 µs，一筆 49 步約省 25 µs。讀出層也用同一個函式。

每一步更新完電壓之後，原本還要用 Go 再掃一遍全部節點，檢查有沒有出現 NaN 或無限大，這一遍約佔核心時間的 12%。現在改在 SSE 更新電壓時順手記下有沒有不正常的值，只有真的出現時才回頭找是哪一顆。

8×8 方塊原本每個來源要先從記憶體讀一個值、再複製到四個位置、再複製一份給後四顆節點。現在一次讀進方塊的 8 個來源，再用 PSHUFD 直接從暫存器複製到兩個位置，每個方塊少 8 道指令，相加順序不變，結果逐位元相同。核心基準測試的中位數從約 190 µs 降到 169 µs（雲端，6 輪交錯）。

## KMNIST 部署後邊用邊學對決（2026-10-18）

雲端 VM 單執行緒，3 個初始值。新類別情境（預先訓練只看 5 類）中，CoImNet 逐筆梯度更新學完後測試 57.9%，PyTorch MLP 逐筆 SGD 52.5%；圖片反相情境 PyTorch 略好（反相測試 16.0% 對 13.3%）。CoImNet 局部可塑性兩個情境都沒有幫助。消融顯示新類別的差距主要來自有效學習率，兩邊各自挑過學習率後打平（54.7% 對 54.9%）。每次更新 CoImNet 約 3.8 ms、PyTorch 約 0.6 ms；`learning.Individual` 路徑的預測 2.9 ms。證據與重跑命令見 [online-kmnist-20261018](../evidence/online-kmnist-20261018/README.md)。

## 真實影音小樣本（2026-09-25）

`examples/realmedia` 從兩部有授權的影片匯入四段各 2 秒片段，將影像縮為 8×8、每秒 4 格，並取 8 kHz 單聲道音訊。兩段訓練、同來源一段驗證、另一部影片一段測試；60 輪共 120 次更新。Mac Apple M3 上，一次已建置程式的完整程序耗時 2.15 秒、最高 RSS 117,506,048 bytes（約 112.1 MiB），含本機匯入、解碼、訓練、推論與輸出 PNG／WAV／MP4，不含下載與編譯。未清除快取或隔離負載；另一程序的指標與輸出檔指紋相同。[來源指紋、命令、原始日誌與報告](../evidence/TSK-11/real-media-20260925/verification.json)。

訓練組平衡 MSE 0.01848 → 0.00536，但獨立來源測試組 0.06606 → 0.06654，逐格變化 MSE 0.001921 → 0.001981；輸出畫面幾乎全黑，與白兔及草地描述不符。這筆量測只證明小型真實影音資料流程的成本，不能代表有可用的生成品質，也不能推算完整果蠅圖或正式影音模型的訓練需求。

## 真實果蠅軌跡單步預測小樣本（2026-09-25）

`examples/realnav` 匯入 231,130 筆軌跡列、39 個試次，只用重定位後的連續觀測，按試次分成 26 個訓練與 13 個保留試次；訓練／保留樣本分別為 60,252／39,372。兩輪共 490 次更新。Mac Apple M3 上，一次已建置程式的完整訓練程序耗時 1.38 秒、最高 RSS 420,495,360 bytes（約 401.0 MiB）；另一個程序載入快照並推論耗時 0.78 秒、最高 RSS 318,373,888 bytes（約 303.6 MiB）。時間含本機匯入、處理與評估，不含下載、編譯；未清除快取，量測時未執行其他本專案測試。[來源、固定設定、指紋、原始日誌與報告](../evidence/TSK-11/real-nav-20260925/verification.json)。

保留集下一步位移 MSE 由 0.009513 升至 0.010153，方向延續基準為 0.009513；平均角度誤差由 0.25536 升至 0.27972 弧度。這是觀測式單步預測，沒有閉環回巢成功率，也沒有使用 MaleCNS 接線；不能用這筆速度推算完整果蠅模型的訓練資源。

## 已量測的工作

2026-09-13，使用通過 Mac／Ubuntu 驗證的 v4 來源建置程式。來源封存 SHA-256 為 `b88dc61a1ce062a1f9ce93311e8252888f4293cd653667eda1c2988a23372141`。每個工作使用三個獨立程序，沒有清除作業系統檔案快取，也沒有隔離其他桌面工作。時間包含程序啟動和輸出，不含編譯與下載。

| 工作 | 環境與設定 | 三次耗時範圍／中位數 | 三次最高程序 RSS |
| --- | --- | --- | --- |
| 人工延遲關聯訓練並保存快照 | Mac Apple M3，16 GiB 統一記憶體，CPU；3 節點、5 個時間步，600 次更新 | 0.048–0.105 秒／0.049 秒 | 22.92 MiB |
| 同一人工範例訓練並保存快照 | Ubuntu 1，約 32 GiB RAM、4 個邏輯 CPU；600 次更新，使用 CPU | 0.144–0.180 秒／0.144 秒 | 19.24 MiB |
| 完整讀取官方 weights Feather | 同一台 Mac，151,856,684 列、2,318 批，逐批檢查 | 2.030–2.239 秒／2.054 秒 | 76.94 MiB |

RSS 是作業系統報告的程序駐留記憶體峰值。此處使用 macOS `/usr/bin/time -l`，其 RSS 單位為 bytes。它和 Arrow allocator 的配置量不同，也不是顯示卡記憶體。每次命令、時間、程式指紋、完整輸出與原始量測日誌見[資源量測紀錄](../evidence/resource-profile-20260913/macos/report.json)，硬體與依賴見 [doctor](../evidence/cpu-reference-20260913/macos-v4/doctor.json)。這是局部觀察，尤其小範例受啟動與系統負載影響，不是效能保證。

Ubuntu 使用 GNU `/usr/bin/time -v`，原始 RSS 乘以 1024 換算成 bytes。三次命令與日誌見 [Ubuntu 量測紀錄](../evidence/resource-profile-20260913/ubuntu/summary.json)。兩平台的硬體、作業系統與程序啟動成本不同，此表不作同等硬體的速度排名。

600 次更新是範例命令的預設學習流程。它不等於三組 seed 加凍結／打亂對照的完整 `examples run delayed`，也沒有操作真實果蠅圖。讀取 weights 的程序則不建立完整訓練圖、不訓練模型。

### 標準化接線圖建構（單次量測）

2026-09-13 以 `data import` 在同一台 Mac 由三份官方原件建立 `raw_segments` 與 `annotated_neurons` 視圖，程式指紋見 [binary.sha256](../evidence/malecns-source-20260913/graph-v1/binary.sha256)，命令、時間與報告見 [graph-v1 驗證紀錄](../evidence/malecns-source-20260913/graph-v1/verification.json)。這是一次量測，不是三次中位數，且量測時同一台機器正在跑另一個工作階段的測試（load average 約 31–98），同一轉換器在較輕負載下的前一次執行為 176.38 秒、RSS 3,521,937,408 bytes，計數與 hash 相同。

| 項目 | 數值 |
| --- | --- |
| 牆鐘時間 | 410.19 秒（user 276.71、sys 13.05） |
| 最高程序 RSS | 3,396,730,880 bytes（約 3.16 GiB） |
| 外部排序 run 數／暫存寫入量 | 7 個 run，4,108,079,877 bytes，結束後暫存目錄為空 |
| 帳面保留峰值／實際持有高水位 | 4,294,967,296 bytes（`--max-memory-bytes` 4 GiB，排序緩衝依設計吃滿剩餘額度）／3,829,528,665 bytes |

時間包含前後兩次三份原件的 SHA-256（約 1.03 GiB）、三次逐批掃描與三條排序合併。這個流程只產生視圖與報告，不建立訓練核心；把 25,563,197 條選入邊接上動態核心的記憶體另依下節估算。重跑方式為 `scripts/graph-evidence.sh NEW_OUTPUT_DIRECTORY`。

### 圖儲存落盤與讀回（單次量測）

同一台 Mac 以 `scripts/graph-evidence.sh ... data/malecns-v1.0/graph-v1.coimgraph` 在建構後直接落盤，再於新程序 `data validate` 讀回，紀錄見 [graph-store-v1](../evidence/malecns-source-20260913/graph-store-v1/verification.json)。量測時 load average 約 6–21。

| 項目 | 數值 |
| --- | --- |
| 建構＋落盤牆鐘時間／最高 RSS | 158.97 秒／2,932,719,616 bytes |
| store 大小 | 664,407,846 bytes（edges 區段 639,079,925、node_meta 23,979,615、node_ids 1,320,976） |
| 讀回驗證牆鐘時間／最高 RSS | 2.63 秒／752,779,264 bytes |

讀回只做逐段 SHA-256、結構檢查與三個結果 hash 重算，不重讀 1.05 GB 原件；之後串流 raw view 才需要原件。

### 圖檔跨平台驗證（v7 來源，單次量測）

接手修正後，兩平台使用同一份 95 檔來源，以及上節已保存的 664,407,846 bytes 圖檔。CLI 從同次讀取計算整檔 SHA-256，另以 SDK 讀回並保存到新檔，獨立 SHA-256 均與原件相等，原件保持不變。[完整紀錄與重現命令](../evidence/malecns-source-20260913/graph-store-v2/verification.json)

| 工作 | Mac 耗時／最高 RSS | Ubuntu 耗時／最高 RSS |
| --- | --- | --- |
| 新程序讀回並驗證 | 2.91 秒／752,107,520 bytes | 34.05 秒／747,655,168 bytes |
| SDK 讀回＋重新保存 | 6.30 秒／1,376,894,976 bytes | 61.56 秒／1,363,136,512 bytes |

各命令只執行一次，未清除快取或隔離其他工作，Mac 部分量測時間另有 Windows 交叉編譯。兩台主機不同，不能作為同等硬體的速度比較。時間包含啟動及輸出，不含編譯。Ubuntu 未重新掃描原始 weights，也未執行 GPU 或模型訓練。

`data validate --max-memory-bytes` 會在配置前計入圖陣列、metadata、字串暫存、JSON 輸入及其讀取副本、區段緩衝。它不包含 Go 配置餘量、解碼後 JSON 物件與執行環境，因此不是程序 RSS 的硬上限。讀取圖檔也不能代替整個訓練器的容量估算。

### ALIN 真實子圖建構（單次量測）

2026-09-14 在 Mac 以 `annotations.class == "ALIN"` 選取全部符合條件的節點，從三份官方原件重新匯入並保存新圖。結果為 24 個節點、110 條連線、33,857 bytes 圖檔，獨立逐批掃描的節點與邊指紋相等。[建構命令與日誌](../evidence/real-subgraph-20260914/build/command.txt)、[獨立稽核](../evidence/real-subgraph-20260914/audit.json)

| 項目 | 數值 |
| --- | --- |
| 建構＋保存耗時 | 126.08 秒 |
| 最高程序 RSS | 2,716,434,432 bytes（約 2.53 GiB） |
| 排序暫存寫入量 | 3,339,130,942 bytes，完成後暫存目錄為空 |
| 帳面記憶體限制／排序緩衝 | 2 GiB／512 MiB |

子圖很小，但這次建構仍掃描全部來源並統計原始視圖，因此資料準備成本不能依 110 條連線推算。帳面限制不含 Go 配置餘量與執行環境，並非 RSS 上限。量測沒有清除快取或隔離其他工作，僅作一次執行的觀察。三份原件及既有完整圖的前後 SHA-256 相等。

### ALIN 子圖短訓練（v10 來源，兩次量測）

讀取上述圖檔並執行 20 次人工脈衝更新，設定為 24 節點、110 邊、4 個時間步、DT=0.1、tau=1、tanh、零延遲，僅更新核心連線權重。兩台都使用 CPU。[設定、完整輸出與量測日誌](../evidence/real-subgraph-20260914/verification.json)

| 平台 | 第一次／第二次耗時 | 第一次／第二次最高 RSS |
| --- | --- | --- |
| Mac Apple M3 | 0.58／0.01 秒 | 21,626,880／21,643,264 bytes |
| Ubuntu 1 | 0.02／0.02 秒 | 17,301,504／17,563,648 bytes |

時間包含程序啟動、圖檔讀取、初始化、更新與 JSON 輸出，不含編譯。未清除快取或隔離其他工作，Mac 第一次執行較久，原因沒有另外量測。這兩次觀察不能當成效能保證或完整模型需求。

兩平台的平均訓練損失都是從 `0.03927585110068321` 變為 `0.039046503603458405`。兩個人工樣本也用於損失比較，沒有保留測試集。每台各自重跑的 JSON 完全一致，跨平台的部分逐次指標有差異，最大絕對差為 `4.163336342344337e-17`，最後參數指紋不同。固定參數的前後指紋在各平台都相同。這些結果只驗證範例整合，沒有建立跨平台參數誤差上限或生物行為成績。

## 完整圖一次更新短訓練（2026-09-24）

真實 MaleCNS 全圖（165,122 節點、25,563,197 邊，24 個 ALIN 輸入節點與 1,314 個讀出節點）跑一次反向更新：16 個模擬步、8 步梯度窗，並以 AdamW 更新全部可訓練群組，並在 4,096 條讀出邊上執行由一個化學通道閘控的 Hebbian 可塑性。三種 bundle（model／individual／training）以原子方式落盤後，新程序恢復並續跑 4 步，接續摘要與一次跑完逐位相同。這是執行力的證明，不是訓練結果，也不代表任何行為或成績。

訓練前依[估算](#訓練記憶體如何估算)檢查的預估值為 7,570,712,728 bytes（CLI 顯示為 7,220 MiB），主要花在反向歷史（6,544,178,432 bytes）與最佳化器（613,516,728 bytes）。同一台 Mac Apple M3（16 GiB）用預設 Go GC 與設 `GOMEMLIMIT=8GiB` 各實測一次：

| 執行 | 牆鐘時間 | 最高 RSS | 峰值足跡 |
| --- | --- | --- | --- |
| 預設 Go GC | 85 秒（接續 25 秒） | 6.74 GiB | 12.22 GiB |
| `GOMEMLIMIT=8GiB` | 72 秒（接續 24 秒） | 7.76 GiB | 8.01 GiB |

RSS 與足跡分別是 macOS `/usr/bin/time -l` 回報的 maximum resident set size 與 peak memory footprint。兩者的記帳方式不同，也都不是 Go heap 的上限。預設 GC 下足跡約為預估值的 1.73 倍。設 `GOMEMLIMIT=8GiB` 後足跡壓在上限附近（約 1.13 倍），執行照常完成。兩次執行的接續摘要雜湊相同。耗時只是同一台共用 Mac 上的觀察，不代表硬體上限，不能乘上更新次數當成達標時間，也不代表 GPU 後端或自然任務的速度。完整命令、環境、指紋與數字見 [evidence/OPS-07/verification.json](../evidence/OPS-07/verification.json)。

同一台機器另以 `coimnet benchmark --store` 對全圖量測六個階段（匯入、前向、反向、局部可塑性、調節、快照）各自的初始化／傳輸／暖機／穩態時間與前向活動量（8 步、2 次重複、設 `GOMEMLIMIT=8GiB`，全程 180 秒、最高 RSS 7.09 GiB、峰值足跡 8.06 GiB）。CPU 路徑的傳輸一律 0 ms，能耗一律記為未量測。全圖每階段只有一次穩態 run，耗時只是共用機器的觀察。見 [evidence/OPS-08/verification.json](../evidence/OPS-08/verification.json)。

## 資料檔與平台

三份已取得的 MaleCNS v1.0 原件共 **1,109,008,094 bytes（約 1.03 GiB）**。這是磁碟檔案大小。逐批讀取不需將所有原件常駐記憶體，後續圖建構、排序暫存與模型訓練會另外使用資源。原件大小與完整性見[官方資料驗證](../evidence/malecns-source-20260913/cli-v4/verification.json)及其中指向的讀取報告。

Mac 的 CPU 路徑已通過完整驗證。Ubuntu 1 的 CPU 路徑也已通過，環境為約 32 GiB RAM、4 個可見邏輯 CPU，附 RTX 4070 約 12 GB 顯示記憶體。[Ubuntu 環境紀錄](../evidence/cpu-reference-20260913/ubuntu-v4/doctor.json) Mac Apple M3 Metal 已實測 [WebGPU 稀疏 drive](../evidence/OPS-05/sparse-drive-20260924/verification.json)、[局部反向導數及零延遲連續核心 adapter](../evidence/OPS-05/sparse-backward-20260925/verification.json)，以及[可選 GPU episode 訓練器](../evidence/OPS-05/gpu-trainer-20260925/verification.json)。130 節點、910 邊的原語單次主機計時：初始化 3.08 ms、編譯 0.58 ms、拓樸傳輸 0.10 ms、暖機 2.14 ms，每次輸入傳輸 0.035 ms、dispatch 0.088 ms、讀回 0.323 ms；測試內 float32 CPU 對照最大絕對差 0。這不是 GPU 計時器或 CPU 加速比。既有 `NewGPUTrainer` 在 4 節點、5 邊的 fixture 上通過 `Step`／`StepFrom`、host AdamW 狀態與新程序 JSON 快照續訓對照，**尚未量 GPU 記憶體或完整模型速度**。新增的 `NewGPUDeviceTrainer`／`RestoreGPUDeviceTrainer` 只把 float32 AdamW 的 p/m/v/count 更新放到裝置，成功候選仍 readback 到 host mirror；神經狀態、活化與稀疏權重傳輸仍在 host，編碼器與讀出仍走既有 Insyra 路徑，未確認這兩部分是否在裝置執行。裝置 AdamW 更新與新程序恢復已有下節的小圖實測，全圖的 GPU 容量、訓練加速與實際顯示記憶體配置仍未量測。Apple 統一記憶體由系統與程式共用，不能當成額外一份獨立顯示記憶體相加。

批次連續核心（`webgpu.ContinuousBatch`、`dynamics.NewGPUContinuousBatch`、`learning.NewGPUBatchTrainer`，範例 `examples/seqkmnist --gpu`）**已實作，尚未在硬體上驗證**。它把整個 minibatch 的 B 條序列 × T 步留在裝置：一次提交跑完所有步的前向，電位、輸出、drive 與閘門歷史常駐，再跑完整反向並在裝置上歸約權重、bias、log_tau、閘門參數與逐步輸入梯度，只讀回讀出節點與最後的梯度；編碼器、讀出與 AdamW 仍在 host 的 Insyra／float64 路徑，批次梯度以同一個累積視窗取平均。整個 minibatch 的編碼器與讀出各只跑一次 Insyra 乘法（輸入全是 one-hot 時改用 `Tape.Embedding` 查表），這兩組梯度在乘法內以 float32 加總。2026-10-20 在雲端 Xeon 以瞬間回傳的假核心量 host 端工作（單執行緒）：TinyStories 設定（batch 64、64 步、字表 96）每次更新 765 → 約 210 ms，KMNIST 設定（batch 128、28 步）每批 213 → 約 75 ms；剩下的主要是 Insyra 稠密乘法，追蹤 [insyra#494](https://github.com/HazelnutParadise/insyra/issues/494)。限純量、零延遲、完整 BPTT（Truncation 0）、新鮮 episode，其餘設定會明確拒絕，沒有 CPU 回退。本機沒有 GPU：數值只在 gogpu 軟體轉接器（CPU 上解譯同一份 SPIR-V，僅測試可用，正式建構子拒絕）上與 float64 `dynamics.Continuous` 對照通過，這不是硬體結果。以 seqkmnist 的 512 節點、每節點 24 條入邊、28 步、batch 128 估算，常駐緩衝約 80 MB（logical size 的算術估計）；RTX 4070 上的正確性、速度與顯示記憶體用量都還沒量。

選哪張 GPU：所有 WebGPU 執行器預設開高效能的獨立顯示卡；環境變數 `COIMNET_GPU_ADAPTER=integrated` 改開內建顯示晶片，`discrete` 則明確要求獨立顯示卡。指定了卻找不到那種顯示晶片時會直接報錯，不會改用另一張。同時有內顯和獨顯的機器（例如 Windows 桌機的 UHD 770 加 GT 1030）因此可以各跑一個訓練程序。

### 2026-10-12 小圖裝置 AdamW 緩衝區量測

本次量測使用 [bundle-run-final/verification.json](../evidence/OPS-05/device-training-20261012/bundle-run-final/verification.json)、[root-final-metal.json](../evidence/OPS-05/device-training-20261012/root-final-metal.json) 與 [root-final-metal.log](../evidence/OPS-05/device-training-20261012/root-final-metal.log)。固定 4 節點稀疏 fixture 的新建構、裝置更新、完整候選 readback、保存與新程序恢復均在 Apple M3 的 Metal 後端（Adapter `Apple M3`、Backend `Metal`）receipt 中回報 `passed: true`；`same_prediction`、`same_snapshot`、`same_steps` 都是 `true`，累積更新數是 2，CPU 參數最大絕對差為 `2.798762427369539e-7`。這是小圖與 task bundle 流程證據，不是全腦或有用模型證據。

| 項目 | receipt 數值 |
| --- | ---: |
| construction | 0.052793875 s |
| initialization / compilation | 46,136,916 ns / 3,225,041 ns |
| initial transfer / warmup | 3,292 ns / 11,915,459 ns |
| transfer / dispatch / readback | 58,333 ns / 50,041 ns / 687,751 ns |
| `AllocatedBytes` / `BytesUploaded` / `BytesReadBack` | 1,548 / 1,028 / 748 |
| values / chunks | 23 / 1 |

`AllocatedBytes` 與 `maxOptimizerBytes` 都是 logical buffer／預算數字，不是 allocator VRAM 或程序 RSS。root final 的指定 WebGPU、dynamics、learning 測試命令 exit 0，耗時 6.929304122 s，日誌 SHA-256 為 `b634146a4993716a706b4160d8e546d0e3b94d89aaf87e129037e22ba0acfdaf`；這些數字只是本機本次觀察，沒有速度或其他平台的推論。候選讀回與 host mirror 不代表神經狀態、activation、稀疏權重傳輸或 Insyra 編碼器／讀出已在裝置執行。

Windows 已交叉編譯，尚未在 PC 上執行。PC 顯示卡型號與資源需求均未實測。[Windows 建置紀錄](../evidence/cpu-reference-20260913/macos-v4/windows-crossbuild.json)

## 訓練記憶體如何估算

用 `N` 表示選入節點數、`E` 表示實際運算邊數、`T` 表示序列長度、`B` 表示同時處理的個體數、`C` 表示每個節點的狀態維度。原始表格列數、突觸接點數與最終運算邊數必須分開，不能直接套用新聞中的神經元或突觸數。

目前純量 CPU 實作使用 float64。在 64 位元平台，每份來源、目標、延遲索引需 `24E` bytes。`learning.NewNetwork` 保存核心與網路設定兩份拓撲，因此目前訓練網路的拓撲為 `48E`。每邊獨立訓練時，權重、梯度、Adam 一階與二階狀態需 `32E`，每參數更新計數另需 `8E`。這些邊相關項目合計是 `88E` 的部分成本，**尚未包含**節點參數、輸入／讀出、參數與快照副本、交易式更新暫存、歷史與 Go 執行環境。完整 Adam 狀態應以所有參數數量 `P` 計算，為 `24P`，不能只用邊數代替。[網路建構](../learning/network.go)、[拓撲與 trace](../dynamics/continuous.go)、[Adam 狀態](../learning/trainer.go)

若輸入通道數為 `I`、指定輸入節點數為 `K`、讀出節點數為 `R`、輸出通道數為 `O`，外圍參數有 `IK + RO` 個，float64 保存值占 `8(IK + RO)` bytes，Adam 狀態另占 `24(IK + RO)`。`InputNodes` 沒有指定時 `K=N`。指定集合可減少輸入投影參數與編碼結果，核心的 `N` 個節點及完整歷史仍需保留。投影 JSON 限制為 16 MiB、1,048,576 個係數，這些是格式及邏輯容量限制，不是整個模型的 RAM 上限。[投影映射](signal-projections.md)

目前前向 trace 保存電位、輸出及驅動歷史，這三組數值陣列本身占 `8N(3T+2)` bytes。時間係數 `lambda`／`alpha` 另占 `16N`。反向緩衝、輸入與編碼結果、切片表頭及參數副本另計。目前截斷視窗控制梯度可以往前傳多遠，**不會縮短前向已保存的歷史**。要減少核心反向歷史可選 `Options.Recompute`，其 fixture 等價與記憶體量測見[LRN-02 證據](../evidence/LRN-02/verification.json)。

`Individual.Advance` 的持續神經狀態只保留必要延遲輸出史，數值儲存量為 `8N(min(steps, maxDelay)+2)` bytes，另計當次輸入／輸出與候選狀態副本。它的 `TrainEpisode` 仍使用上述完整 trace。各矩陣／歷史的元素上限及保存限制見[個體狀態](individual-state.md#延遲與容量)。

PPO 更新與音訊串流還有額外副本成本。`rl.Update` 保留原個體、建立訓練器與候選個體，並保存 rollout 的觀察及梯度，不能只按單一個體估算。`asr.Stream.Feed`／`Flush` 為了在錯誤時還原狀態，每次呼叫會先保存個體與音訊緩衝的快照，因此很小的區塊會反覆付出複製成本。這是依實作判讀的配置行為。完整圖的 RSS 與足跡見[全圖一次更新實測](#完整圖一次更新短訓練2026-09-24)，現場串流延遲與達標時間尚未量測。測試日誌中的秒數是測試套件耗時，不是模型訓練速度。[PPO 實作](../learning/rl/update.go)、[串流實作](../tasks/asr/stream.go)

以下是部分配置的算術估算，不是程序 RSS 或硬體需求。第二列使用已驗證全圖的邊數，但 `88E` 仍只涵蓋部分成本：

| 假設 | 計入的部分 | 數量 |
| --- | --- | --- |
| `E=15,000,000`，現有 float64 逐邊訓練 | 上述 `88E` | 1.32 GB，約 1.229 GiB |
| 將目前選入圖的 25,563,197 列各轉成一條運算邊 | 上述 `88E`，已實作的全圖訓練轉接 | 2,249,561,336 bytes，約 2.095 GiB，另計持有原圖與其餘訓練需求 |
| 把官方 151,856,684 列各當一條運算邊 | 同上，未驗證的建圖假設 | 約 12.45 GiB，尚未計入其餘訓練需求 |
| `N=100,000, T=128`，純量 CPU trace | `8N(3T+2)` | 308.8 MB，約 294.5 MiB |
| 未來每邊額外保存兩個 float64 狀態，`E=15,000,000, B=1, T=128` | 只算邊狀態的完整歷史 `16BET` | 30.72 GB，約 28.61 GiB |

最後一列說明局部可塑性或調節若引入逐邊、逐個體的歷史，記憶體可能遠高於只有權重的模型。是否真的需要保存這些歷史，由各機制的反向與重算實作決定。共享參數與反向重算已有 fixture 驗證，但節省量仍須按實際設定量測；降低數值精度及其他分塊方案不能當成已支援能力。

### 分段重算補充量測（2026-10-11）

有限序列的分段前向已移除持續狀態容量限制，保留完整輸出及必要延遲前史。LIF 另有 O(T) 列指標成本，因此重算沒有提供整個訓練器的固定記憶體上限。[容量與記憶體驗收](../evidence/LRN-02/sequence-capacity-20261011/verification.json)

| 人工核心 | 節點／邊 | 完整歷史尖峰 RSS | 重算尖峰 RSS |
| --- | --- | --- | --- |
| 連續 | 50,000／400,000 | 968.47 MiB | 732.47 MiB |
| LIF | 20,000／160,000 | 756.50 MiB | 575.47 MiB |

序列 256 步，重算段長 16，在 TimdeAir 的 CPU 及原生磁碟執行。每組僅一次獨立程序量測，參數指紋、梯度量及更新量相同。這是人工圖局部觀察，沒有量測全圖的重算表現。

### 分段活化共用量測（2026-10-11）

連續核心在同一段內共用已活化的神經元輸出，連續相同目標的連線在本機變數累加，保持連線順序。2,048 節點、131,072 邊、64 步、段長 16，固定參數與輸入，在 Apple M3／16 GiB／Go 1.26.5 darwin arm64 量測。每種版本七個獨立程序交錯配對，另保留一組暖機，GOMAXPROCS=1，每個案例執行三次。下表為時間中位數，八組均通過事前設定的至少降低 15% 門檻。[完整配對量測](../evidence/LRN-02/activation-reuse-20261011/performance/comparison.json)

| 活化／延遲／方向 | 原版 ms/op | 改善後 ms/op | 耗時降低 |
| --- | --- | --- | --- |
| tanh／0／前向 | 30.700 | 9.742 | 68.27% |
| tanh／0／反向 | 142.185 | 57.359 | 59.66% |
| tanh／3／前向 | 30.892 | 9.482 | 69.31% |
| tanh／3／反向 | 142.419 | 58.569 | 58.88% |
| softplus／0／前向 | 138.425 | 11.887 | 91.41% |
| softplus／0／反向 | 582.343 | 62.599 | 89.25% |
| softplus／3／前向 | 138.562 | 12.148 | 91.23% |
| softplus／3／反向 | 584.574 | 63.452 | 89.15% |

每次呼叫的配置量在延遲 0／3 分別增加：前向 67,200／214,848 bytes，反向 2,231,552／2,526,848 bytes。這是整次呼叫累計配置量，不是同時存活的記憶體。單段輸出暫存至多段長加必要延遲前史與起點列，例如段長 16、延遲 3、2,048 節點為 327,680 bytes 數值及 480 bytes 列表頭。檢查點只保存電位，RecomputeStats 的列數仍只計電位。

整個 benchmark 程序的尖峰 RSS 中位數由 36.11 增至 39.00 MiB，包含全部案例、fixture 與 Go 回收。零邊控制的配置量與配置次數完全相同，時間變化從加速 3.31% 到變慢 7.02%。每節點一邊的控制從加速 23.36% 到變慢 1.19%，因此不能保證稀疏圖也有密集圖的加速。共用桌面負載有記錄但沒有控制，且相鄰目標共用的收益取決於既有連線順序。這份結果是人工 CPU 圖的實測，完整圖對照另見下節。GPU 或其他處理器的加速尚未驗收。[配置量與 RSS](../evidence/LRN-02/activation-reuse-20261011/performance-summary.json)

## 真實全腦分段活化共用量測（2026-10-11）

沿用完整 MaleCNS v1.0 圖的 165,122 節點、25,563,197 邊及原始 source-major 連線順序。Apple M3、16 GiB RAM、Go 1.26.5，16 步、段長 8、截斷窗 8、tanh、CPU float64，GOMAXPROCS=1、GOMEMLIMIT=8GiB，啟動環境宣告 GOGC=100。八組交錯獨立程序，排除第一組暖機後正式比較七組。來源與完整參數保持，只有兩份分段核心檔以 Go overlay 比較修改前版本。

| 公開呼叫 | 修改前中位數（秒） | 修改後中位數（秒） | 配對耗時減少 |
| --- | ---: | ---: | ---: |
| 分段前向 | 2.774 | 0.948 | 66.24% |
| 分段反向 | 11.935 | 4.335 | 63.06% |
| 完整 Trainer.Step 更新 | 18.300 | 8.460 | 52.56% |

配對減幅使用每組新／舊時間比例的中位數。直接用兩個時間中位數相除，減幅依序為 65.82%、63.68%、53.77%。載入、建構、明示 GC、快照與摘要在階段計時外；Trainer.Step 包含編碼、反向、裁剪、AdamW 與更新後預測。十六次全部輸出、五項核心梯度、五組更新參數及 Adam 狀態完全相同，且核心輸出與五項梯度皆非零。

前向每次累計配置增加 2,654,656 B，反向增加 47,776,640 B，完整更新增加 50,431,296 B。整個程序尖峰 RSS 中位數由 3.720 增至 3.760 GiB，尖峰記憶體足跡由 5.535 增至 5.567 GiB。累計配置量不是同時存活量，整個程序的尖峰包含載入、建構與摘要，不是單一階段的峰值。共用桌面負載未隔離，RSS 及時間的全部波動保留。

這次驗收涵蓋真實接線規模下的短序列分段訓練效能與數值一致，刺激、動態純量及目標仍是工程設定。它不能證明學習達標時間、任務實用性、其他段長／核心／處理器或 GPU 加速，也沒有功率量測。[完整結果與重現](../evidence/LRN-02/fullgraph-activation-reuse-20261011/README.md)、[原始七組統計](../evidence/LRN-02/fullgraph-activation-reuse-20261011/performance-summary.json)。

## 完整模型會跑多久

目前只有一次更新的實測，沒有「訓練到指定成績要幾步或多久」的數字。固定圖、純量動態的前向與完整反向工作量大致隨 `T(N+E)` 增長，訓練總時間還要乘上更新次數。向量狀態、外圍網路、資料處理、調節與裝置傳輸會改變成本；達到指定成績所需的更新次數需要實驗，不能只靠運算複雜度推算，也不能拿[全圖一次更新](#完整圖一次更新短訓練2026-09-24)的耗時乘上更新次數當成達標時間。

2026-09-24 的實測已逐階段量測全圖的初始化、前向、反向、更新、保存與恢復，並做了保存恢復的兩次程序對照，但只覆蓋一次更新。效能驗收仍應以固定圖視圖、節點與邊數、精度、時間步、序列長度、可訓練群組及啟用機制，多次量測並記錄峰值 RAM／裝置記憶體、資料與程式指紋。短訓練只能證明執行能力，學習達標時間必須另外實驗與報告。

OPS-06 已提供依展開組態估算啟動前記憶體並在超額時拒絕執行的入口；估算涵蓋已宣告的配置，並非程序 RSS 的硬上限。完整圖一次更新與保存恢復、逐階段效能量測已於 2026-09-24 實測（[OPS-07](../evidence/OPS-07/verification.json)、[OPS-08](../evidence/OPS-08/verification.json)）。LRN-02 的完整圖分段重算已另以 16 步、段長 8、截斷窗 8 驗收效能與數值一致，見上節；多次更新的長訓練與達標時間仍須另行驗收。`data inspect` 的容量限制只涵蓋讀取流程，不是整個訓練器的容量保證。

## 重現局部量測

依 README 建置後，macOS 可執行：

```sh
run_dir=$(mktemp -d)
/usr/bin/time -l ./bin/coimnet train delayed --steps 600 \
  --checkpoint "$run_dir/example.json" > "$run_dir/result.json" 2> "$run_dir/time.log"
```

Linux 使用 GNU `/usr/bin/time -v`，其 maximum resident set size 單位為 KiB，轉成 bytes 時乘以 1024。每次使用新目錄，連做至少三次，保留全部結果及 `coimnet doctor`。檢查資料時改用 `data inspect` 及實際原件路徑，記錄檔案指紋與快取條件。量測結果和範例快照留在指定目錄，不作使用者的模型發布。
