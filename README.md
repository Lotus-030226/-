# 心臟 MRI 分割輔助診斷（研究用）

以 2D U-Net 分割 ACDC 心臟 MRI 的左心室、右心室與心肌，計算臨床指標（EDV、ESV、EF、心肌質量）與 AHA 17 區域壁厚，再以隨機森林輸出五類疾病候選。結果僅供研究，不是臨床診斷。

## 結構

```text
src/cmr/
  data/       ACDC 讀取與 v2 前處理
  seg/        2D U-Net、訓練、調參、推論、分割指標
  clinical/   臨床指標與 G11 特徵
  aha/        AHA 16 區定位、拉普拉斯壁厚、群組差異分析（第 17 區不可用）
  disease/    疾病候選分類器
  tracking/   通用實驗追蹤、本機匯入同步、多種子群組、Optuna 調參、統計比較與報表匯出（無心臟領域相依）
  viz/        靶心圖、遮罩對比圖、訓練曲線等
  utils/      裝置偵測（CUDA／MPS／CPU）
  pipeline.py、report.py、cli.py
configs/
  default.yaml   預設參數
  tune.yaml      Optuna 搜尋空間與目標設定
scripts/         Mac 與 PC 之間的同步、唯讀檢視 SSH 通道、結果拉取與遠端訓練／調參
tests/           合成資料測試
```

## 雙機環境

- **Mac（MPS）**：開發、測試、小樣本檢查，也是**唯一永久保存區**（檢查點、訓練紀錄、MLflow 資料庫 `outputs/mlflow/`、Optuna 資料庫 `outputs/optuna/`）。長時間在 Mac 訓練時請加上 `caffeinate -i` 避免休眠：
  `caffeinate -i uv run cmr train --name mac-seed42`
- **訓練用 PC（WSL2 Ubuntu、CUDA 12.8；SSH 別名由環境變數設定）**：僅用於正式訓練與調參，紀錄暫存於 PC 專案內 `outputs/`，PC 上不常駐 MLflow server。
- 每台機器各自維護 `.env`（由 `.env.example` 複製），資料、權重與 `*.db` 都不進 Git 與 rsync。

```sh
uv sync                                # 建立環境（Mac 裝 MPS 版、PC 裝 cu128 版 torch）
uv run python -m cmr.utils.device      # 確認裝置
uv run pytest -q --tb=short            # 測試
scripts/sync_to_pc.sh --dry-run        # 檢查要同步的程式碼
scripts/push_data_to_pc.sh             # 第一次：把 data/ACDC 送到 PC
scripts/run_remote_train.sh --name <run> [--wait]         # 在 PC tmux 執行訓練（--wait 會維持 Mac 喚醒、輪詢 TRAIN_EXIT 後自動拉回）
scripts/run_remote_train.sh --tune --study <name> --trials 20 --epochs 30  # 在 PC tmux 執行調參
scripts/tunnel.sh                      # 訓練期間唯讀檢視 PC：TensorBoard (6006)、PC mlflow ui (5001)、Optuna (8080)
scripts/pull_results.sh <run> [--cleanup-remote]          # 拉回暫存至 outputs/_incoming/pc/、SHA-256 驗證並匯入 Mac MLflow
```

## 指令

```sh
uv run cmr preprocess                  # ACDC → 256×256 切片（data/ACDC_preprocessed_2D_v2）
uv run cmr train --name <run>          # 輸出 outputs/runs/<run>/ 並記錄至本機 MLflow（含每 epoch 效能與系統資源指標）
uv run cmr train --seeds 42 43 44 --group baseline   # 多種子重複訓練並彙總 mean ± SD
uv run cmr train --name <run> --register             # 訓練並註冊模型版本 cmr-unet2d@champion
uv run cmr tune --study <name> --trials 10 --epochs 30 [--limit 16]  # Optuna 調參（僅用驗證集，不用測試集）
uv run cmr fit-classifier [--register] # 輸出 checkpoints/disease-classifier.joblib（可選註冊 cmr-disease-rf）
uv run cmr evaluate --split testing --name <name> [--checkpoint models:/cmr-unet2d@champion]
uv run cmr predict patient101 [--checkpoint models:/cmr-unet2d@champion]
uv run cmr tracking status             # 檢視本機 MLflow 狀態與實驗數
uv run cmr tracking sync --from outputs/_incoming/pc/mlflow [--dry-run]  # 將拉回的 PC 紀錄冪等匯入 Mac 主庫（標記 cmr.synced_from=pc）
uv run cmr tracking ui                 # 在 Mac 本機啟動 MLflow UI（127.0.0.1:5001）
uv run cmr compare <run_or_group_a> <run_or_group_b>  # 配對 Wilcoxon 檢定與 bootstrap 95% CI
uv run cmr export --runs <r1> <r2> --out docs/results/<name>/ [--study <study>]  # 匯出報表 CSV/MD 與圖表
uv run cmr analyze-groups              # 計算各疾病組相對 NOR 之 AHA 16 區差異（Mann-Whitney U + BH-FDR）
```

`evaluate` 輸出臨床指標表與摘要、疾病候選表、分割指標表與分期／結構摘要、AHA 逐區 MAE 表、`summary.json`，以及病人的 AHA17 靶心圖與遮罩對比圖。`predict` 輸出 `case.json`（臨床指標、AHA17、疾病候選）、兩張表、`aha17.png`、`mask_overlay.png` 與遮罩檔。

## 完整流程：cmr diagnose 與 RAG（需自行準備指引與模型）

```bash
uv sync --extra dicom --extra rag
uv run cmr diagnose <DICOM 資料夾|zip|NIfTI> --out <輸出資料夾> --height-cm <身高> --weight-kg <體重> --arm none   # 不呼叫語言模型
```

- 本倉庫**不含**指引原文與檢索索引（有版權）。請自行取得 ESC／AHA／SCMR 指引 PDF，放進自己的資料夾後執行 `uv run --extra rag cmr rag build-index`（用法見 `--help`）建立索引。
- 語言模型只使用本機服務（OpenAI 相容介面，預設 `127.0.0.1:8000`），設定見 `configs/rag_arms.yaml`；金鑰與位址放在 `.env`（範本 `.env.example`），不進 Git。
- 檢索預設為向量加 BM25 的混合檢索（`configs/diagnose.yaml` 的 `retrieval`）。送進語言模型的內容一律先經去識別化出口（`src/cmr/rag/prompt.py`）。
- `cmr.module5.generate(module5_input)` 是給網頁端串接的報告生成函式，測試用 `uv run --extra rag pytest tests/cmr/module5`。
- 這是研究用原型，輸出為研究候選與草稿，非診斷。

## 網頁介面（Web app）

在本機瀏覽器填寫病患資料、上傳短軸 cine MRI（DICOM 資料夾 zip、多個 DICOM 檔、NIfTI），網頁顯示每個分析步驟與經過時間，完成後顯示結構化報告（檢查資訊、左右心室指標與參考範圍、AHA 17 節段、研究候選、結論與建議），並可開啟完整報告、下載 PDF、Markdown、JSON。第四節的文字在產生後會自動整理版面（標題、條列），只改換行與符號，不增減文字與數字，整理後的文字與原文不一致時改用原文。

```bash
uv sync --extra web --extra rag --extra dicom
scripts/web.sh start     # 啟動，開啟 http://127.0.0.1:8786
scripts/web.sh status    # 查看狀態
scripts/web.sh stop      # 停止
```

### 第一次使用（從 GitHub 取得程式後）

倉庫不含權重、指引與索引，網頁要先備齊下列項目。缺權重時分析會失敗；缺索引時只有第四節不產生。

1. 安裝 [uv](https://docs.astral.sh/uv/)（Python 3.12 以上），在專案根目錄執行上面的 `uv sync --extra web --extra rag --extra dicom`。
2. 權重放進 `checkpoints/`（向專案負責人取得，或用 `cmr train`、`cmr fit-classifier` 自行訓練）：
   - `unet2d-final-s43.pt`：分割模型（最終模型，ACDC 加 M&Ms，種子 43，來自 `outputs/runs/final-cand-s43/best.pt`）。
   - `disease-classifier.joblib`：疾病候選模型。它用 ACDC 訓練集 100 例的**標註遮罩**算出 11 個臨床特徵來訓練，不依賴任何 U-Net 權重，換 U-Net 不必重訓。沒有這個檔時，用 ACDC 自行建立：`uv run cmr fit-classifier`（輸出到 `checkpoints/`，不加 `--checkpoint` 就不需要 U-Net）。
   - U-Net 可以換成自己訓練的權重（同一個 2D U-Net 架構，`cmr train` 的輸出 `best.pt`）：放進 `checkpoints/`，把 `configs/default.yaml` 的 `infer.default_checkpoint` 改成該檔名。網頁與 `cmr diagnose` 都讀這個設定；每個病例的 `run_log.json` 會記下所用權重的 SHA-256 前 12 碼。
   - 兩個檔名都可在 `configs/default.yaml` 更改。
3. 指引索引（第四節的檢索用）：自行取得 ESC／AHA／SCMR 指引 PDF，放進 `data/rag/corpus/`，執行 `uv run --extra rag cmr rag build-index --embedding-device mps`（非 Mac 改 `cpu` 或 `cuda`）。第一次會從 Hugging Face 下載嵌入模型 `BAAI/bge-m3`（約 2 GB，需要網路）。沒有索引時第四節無法產生，其餘報告照常。
4. 啟動 `scripts/web.sh start`，開啟 http://127.0.0.1:8786 。`web.sh` 是 bash 指令稿；沒有 bash 時直接執行 `uv run cmr web`。
5. 到「設定」頁選語言模型（可略過，選「不使用 AI」即可看到完整的數值與圖）：
   - oMLX：先在本機啟動 oMLX 並載入模型，網址通常是 `http://127.0.0.1:8000/v1`，填入 API 金鑰後按「列出模型」選模型，再按「測試連線」。API 格式選 OpenAI 或 Claude（Anthropic）。
   - Ollama：先 `ollama serve` 並下載模型，網址 `http://127.0.0.1:11434`。
   - Gemini API：填入自己的金鑰（只存在本機 `outputs/web/settings.json`）。
   - 本機網址只允許 127.0.0.1 與 localhost。
6. 試跑：沒有影像時，把 ACDC 放在 `data/ACDC/`（自行下載，見下方授權），頁面會出現示範病例按鈕。
7. 第四節是否通過檢查取決於模型，小模型可能多次被擋；失敗時報告會寫明原因，其餘內容不受影響。可在設定頁的「進階」調整等待時間（預設 300 秒）與回覆長度上限（預設 2048 token，範圍 512 到 8192；結論被截斷或模型會先思考時調高）。

- 直接在專案環境執行（`uv run cmr web`），Mac 上用 MPS。只綁 `127.0.0.1`，預設埠 8786（`CMR_WEB_PORT` 可改）。pid 檔與紀錄在 `outputs/web/`。
- 所有數值與圖都來自分析流程（`cmr diagnose` 的輸出檔）。語言模型只寫報告第四節「結論與建議」的文字（`cmr.module5.generate`，混合檢索）。
- 「設定」頁：
  - AI：oMLX（本機）、Ollama（本機，OpenAI 相容路徑）、Gemini API（雲端）或不使用 AI，可列出模型、測試連線。Gemini API 模式把去識別化的病例摘要送到 Google 產生第四節；檢查適應症與病史只在病例頁勾選同意、且通過身分資訊掃描（姓名、出生日期、日期、電話、編號、院所名稱）後才送出，單獨的年份需使用者看過提示後才送出。不使用 AI 時，第四節顯示未產生的原因。本機網址只允許 127.0.0.1、localhost。設定檔 `outputs/web/settings.json`，權限 0600，API 不回傳金鑰。
  - 外觀：跟隨系統、淺色、深色。語言：繁體中文、English。兩者都只存在這個瀏覽器。分析流程與語言模型產生的報告內容維持繁體中文。
- 病歷號、姓名、出生日期只寫進該病例的報告檔（`outputs/web/cases/<隨機編號>/report/`），不進語言模型提示詞、紀錄、`job.json`、`run_log.json` 或路徑。上傳檔名在瀏覽器端就改成固定名稱，上傳的影像分析後刪除。
- PDF 用本機的 Chrome 或 Edge 無頭列印；找不到時改用 weasyprint 或 fpdf2，都沒有時請開啟完整報告用瀏覽器列印。
- `data/ACDC/` 有資料時才顯示示範病例按鈕。
- 研究用原型，非醫療器材。候選結果需醫師複核。

## 權重與資料

- 權重不隨倉庫提供。請用 `cmr train` 自行訓練（設定見 `configs/default.yaml`）；最終模型在 ACDC 測試集的逐體積平均 Dice 為 0.913（3 個種子）。
- `data/ACDC/`：ACDC 原始資料，CC BY-NC-SA 4.0，僅限非商業研究。引用：Bernard et al., IEEE TMI 37(11), 2514–2525, 2018。
- 資料、權重、輸出、資料庫（`*.db`）與環境都不進 Git。舊版程式與研究成果見 Git 歷史與工作區封存資料夾。

## 授權與資料來源

- 程式碼採 MIT 授權（[LICENSE](LICENSE)，公開後生效）。**MIT 授權僅適用於本專案程式碼，ACDC 資料集與範例影像仍受其原始 CC BY-NC-SA 4.0 條款規範。**
- 本倉庫不含任何 ACDC 原始檔案、前處理樣本或其衍生資料。請前往 ACDC 官方網站（https://www.creatis.insa-lyon.fr/Challenge/acdc/）同意條款後自行下載。
- 使用 ACDC 請引用：O. Bernard, A. Lalande, C. Zotti, F. Cervenansky, et al., "Deep Learning Techniques for Automatic MRI Cardiac Multi-Structures Segmentation and Diagnosis: Is the Problem Solved?", IEEE Transactions on Medical Imaging (IEEE TMI), vol. 37, no. 11, pp. 2514–2525, 2018. doi:10.1109/TMI.2018.2837502
- 資料集條款與第三方來源見 [THIRD_PARTY.md](THIRD_PARTY.md)。若要在 README 加入以 ACDC 影像畫出的分割對比圖，圖檔放在 `docs/figures/`，且圖的正下方必須寫明資料來源（ACDC）、引用 Bernard et al.（IEEE TMI 2018），並重複上面標粗體的那一句；`scripts/make_release.sh` 會檢查。
