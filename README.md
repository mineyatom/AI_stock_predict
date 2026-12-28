# AI Stock Predictor｜AI 股票預測系統

以台灣股票市場為目標的隔日漲跌方向預測與績效驗證平台。整合市場行情、法人籌碼、技術指標、機器學習、資料庫、自動化排程與 React 儀表板，提供可追蹤、可驗證的模型預測結果。

本專案以研究預測能力及系統工程為核心，並非自動交易系統，也不保證投資收益。

## 目前狀態

- 正式預測核心：XGBoost，既有預測、驗證及排程流程維持運作。
- 開發分支：`develop/v12-multimodel`；正式分支為 `master`。
- 多模型研究：六個機器學習及三個深度學習模型已完成本機獨立運行、共用架構與 60 日 Walk-Forward 回測。
- 深度學習：LSTM、GRU、TCN 已在 RTX 2080 上完成 GPU 訓練及預測驗證；尚未接入正式排程。
- 研究架構重構：舊研究程式已封存；重構後九模型輸出一致（以顯示精度為準），本機正式網站運行正常。
- Transformer、動態模型選擇、集成學習及管理員權限為後續規劃。

## 系統架構

```mermaid
flowchart TD
    A[台股、美股、法人籌碼] --> B[資料清洗與特徵工程]
    B --> C[正式 XGBoost 預測]
    C --> D[SQLite 預測紀錄]
    D --> E[FastAPI]
    E --> F[React 儀表板]
    G[排程與實際結果驗證] --> D
    B --> H[研究：時間對齊稽核]
    H --> I[ML 與 DL 候選模型]
    I --> J[Walk-Forward 與模型評估]
    J --> K[獨立研究 SQLite]
    J -. 後續驗證 .-> L[動態模型選擇與集成]
```

## 功能

| 模組 | 說明 |
|---|---|
| 市場儀表板 | 加權指數 K 線、盤面類股強弱、外資買賣超、美科技股動能、新聞與 AI 市場摘要；顯示資料日期及來源 |
| 股票預測 | 單股方向、模型機率、參考價格區間與既有解釋資訊 |
| 預測績效 | 股票排行與歷史紀錄合併為同一入口，支援日期、股票、驗證狀態、信心值篩選及分頁 |
| 模型評估 | Accuracy、Precision、Recall、F1、混淆矩陣、信心區間準確率與模型健康指標 |
| 自動化排程 | 每日預測、結果驗證及缺漏補預測 |
| 模型研究 | 逐日樣本外回測、基準比較、模型互補性、獨立研究資料庫 |

歷史績效使用 SQLite 既有預測紀錄；已驗證資料才納入準確率，未驗證資料不計。歷史 AI 摘要按需讀取既存結果，不為查看歷史紀錄而重新生成。React 頁面目前與原有 FastAPI/Jinja2 路由並存。

## 技術與資料

- **前端：** React、TypeScript、Vite、Lightweight Charts
- **後端：** Python、FastAPI、Uvicorn、Pandas、NumPy、APScheduler
- **模型：** XGBoost、LightGBM、CatBoost、scikit-learn、PyTorch
- **資料庫：** SQLite；正式預測與研究資料庫分離，不新增 CSV 持久化流程
- **資料來源：** FinMind（台股、美股及法人資料）、TWSE（市場與類股資料）；新聞由既有新聞模組提供
- **AI 文字分析：** OpenAI API；文字摘要不負責決定機器學習預測方向
- **部署：** Zeabur；研究中的 GPU 訓練先於本機執行

### 特徵與時間對齊

目前研究沿用正式預測的 17 項輸入特徵：五日均量、當日及落後報酬率、KD、四類法人買賣超、大盤報酬率/RSI/波動率、NVDA/SOX/QQQ 報酬率。

研究資料以台北時間 21:00 為決策截點，美股收盤按美東時區及發布緩衝對齊；訓練標籤必須在當輪決策時已知。深度學習採連續 30 個市場交易日的序列，缺失窗口不跳日拼接，標準化只使用訓練窗口。這些是研究資料稽核規則，尚未證實歷史供應商發布時間與修訂完全符合假設，亦未替換既有正式特徵管線。

## 候選模型

| 類型 | 模型 | 狀態 |
|---|---|---|
| ML | XGBoost | 正式核心／研究已測 |
| ML | LightGBM、CatBoost、Random Forest、Logistic Regression、SVM | 初步回測已完成 |
| DL | LSTM、GRU、TCN | GPU 運行與初步歷史回測完成 |
| DL | Transformer | 規劃中 |

### 初步研究結果

2026-12-28，台積電（2330），60 個交易日 expanding-window 樣本外回測。標籤為上漲 / 非上漲（含持平）。

| 模型 | Accuracy | F1 | Brier | Log Loss |
|---|---:|---:|---:|---:|
| XGBoost | 50.00% | 0.5000 | 0.2905 | 0.7865 |
| LightGBM | 46.67% | 0.3846 | 0.2878 | 0.7820 |
| CatBoost | 41.67% | 0.4262 | 0.2600 | 0.7142 |
| Random Forest | 50.00% | 0.4643 | 0.2538 | 0.7016 |
| Logistic Regression | 51.67% | 0.4314 | 0.2580 | 0.7121 |
| SVM | 33.33% | 0.3939 | 0.2541 | 0.7014 |
| 訓練多數類別基準 | 33.33% | 0.3333 | 0.2510 | 0.6951 |
| 固定非上漲基準 | 60.00% | 0.0000 | 0.4000 | 14.4175 |

六模型至少一個預測正確的事後覆蓋率為 83.33%；多數決為 45.28%（53 個非平票日）。這些結果不代表可事前達成該理論上限。目前沒有模型在本測試區間超越固定非上漲基準的方向準確率；仍需多股票、長期間與獨立樣本驗證。模型輸出的原始機率不等於實際準確率。

### 九模型共用回測（2026-12-29）

台積電（2330），60 個交易日（特徵日期 2026-09-24 至 2026-12-23），共 540 次候選模型訓練與預測。ML 使用當日 17 項特徵，DL 使用連續 30 日序列；兩者共用訓練日期終點（617 至 676 筆），DL 固定 15 epochs。由於訓練終點限制，與前一日六模型回測並非完全相同的訓練條件。

| 模型 | Accuracy | F1 | Brier | Log Loss |
|---|---:|---:|---:|---:|
| XGBoost | 48.33% | 0.4561 | 0.2888 | 0.7862 |
| LightGBM | 50.00% | 0.4643 | 0.2900 | 0.7873 |
| CatBoost | 43.33% | 0.4138 | 0.2630 | 0.7198 |
| Random Forest | 50.00% | 0.4444 | 0.2535 | 0.7002 |
| Logistic Regression | 53.33% | 0.5000 | 0.2637 | 0.7237 |
| SVM | 50.00% | 0.4643 | 0.2487 | 0.6905 |
| LSTM | 41.67% | 0.4615 | 0.2667 | 0.7271 |
| GRU | 46.67% | 0.4667 | 0.2677 | 0.7307 |
| TCN | 46.67% | 0.4667 | 0.3160 | 0.8794 |
| 訓練多數類別基準 | 53.33% | 0.2222 | 0.2499 | 0.6930 |
| 固定非上漲基準 | 60.00% | 0.0000 | 0.4000 | 14.4175 |
| 固定上漲基準 | 40.00% | 0.5714 | 0.6000 | 21.6262 |

Logistic Regression 方向準確率最高（與訓練多數類別基準相同），SVM 的 Brier / Log Loss 略低於訓練多數類別基準。所有九個候選模型方向準確率均未超過固定非上漲基準；DL 尚未優於最佳 ML，需擴大獨立樣本驗證。此次模型運算時間合計約 326 秒（不含其他流程開銷），不代表雲端部署效能。原始機率未校準，正式預測仍為 XGBoost。

## 專案結構（主要檔案）

```text
AI_stock_predict/
├── app.py                         # FastAPI 入口
├── predictor.py                   # 既有正式預測核心
├── scheduler.py                   # 自動預測與驗證
├── prediction_repository.py       # SQLite 資料存取
├── log_manager.py
├── market_data.py
├── market_factors.py
├── market_news.py
├── market_summary.py
├── llm_client.py
├── prediction_api.py
├── ranking_api.py
├── history_api.py
├── evaluation_api.py
├── frontend/                     # React 前端
├── ml/                           # 共用研究模型
│   ├── model_factory.py
│   ├── deep_models.py
│   └── sequence_pipeline.py
├── experiments/
│   ├── model_trial.py            # 統一候選模型測試
│   └── benchmark.py              # 統一 Walk-Forward 回測
├── evaluation/                   # 既有正式模型評估
├── archive/                      # 歷史版本封存
│   ├── legacy_benchmark/
│   ├── legacy_research/
│   └── legacy_trials/
├── benchmark_results/             # 本機研究資料庫，不上傳
├── prediction.db                 # 本機正式紀錄
└── README.md
```

## 本機啟動（Windows PowerShell）

以下以既有專案環境為例：Python 3.11、Conda 環境 `stock_ai`。新環境須依專案的實際依賴及本機 GPU 設定安裝套件；不要為了研究而覆蓋正式部署依賴。API Key 和資料服務憑證應設定於本機環境變數或 .env，不提交 Git。

### 後端

```powershell
cd D:\AI_stock_predict
D:\conda_envs\stock_ai\python.exe -m uvicorn app:app --reload
```

本機 API：`http://127.0.0.1:8000`。

### 前端

另開 PowerShell：

```powershell
cd D:\AI_stock_predict\frontend
npm ci
npm run dev
```

依 Vite 終端顯示的網址開啟（既有環境曾使用 5174）。預測績效為 `/#/performance`；舊 `/#/ranking` 和 `/#/history` 作為相容入口。

### API 測試

- `/api/dashboard`
- `/api/market/candles/TAIEX?days=90`
- `/api/system/status`
- `/api/history?page=1&page_size=20`
- `/api/ranking`
- `/api/evaluation`

### ML / DL 本機研究

在已安裝相關模型套件且有既有稽核快照的環境：

```powershell
cd D:\AI_stock_predict
$db = Get-ChildItem .\benchmark_results\v12_6models_2330_*.sqlite3 | Sort-Object LastWriteTime -Descending | Select-Object -First 1
D:\conda_envs\stock_ai\python.exe -m experiments.model_trial 2330 --from-audit $db.FullName --model all --device cuda
D:\conda_envs\stock_ai\python.exe -m experiments.benchmark 2330 --from-audit $db.FullName --model all --test-days 60 --epochs 15 --device cuda
```

使用 `--model all` 測試九個模型，`--model ml` 或 `--model dl` 指定類別，`--device cpu` 以 CPU 執行 DL。已驗證 PyTorch 2.7.1+cu126、RTX 2080 GPU 訓練與九模型回測。預設窗口 30、epochs 15；重用既有稽核快照時不下載行情或修改正式資料庫。單次運行測試不是最新行情或歷史準確率；Benchmark 另存新研究 SQLite。

## 自動化排程

依既有 scheduler（台灣時間 Asia/Taipei）：

| 時間 | 任務 |
|---|---|
| 15:00 | 驗證已到期的股票預測 |
| 21:00 | 進行下一交易日預測 |
| 00:30 | 檢查缺漏並補預測 |

排程正常只代表任務已註冊，仍需檢查預測日期、資料完整性及實際執行結果。模型研究不改動上述正式排程。

## 開發規劃

- [x] React 四大頁面與 SQLite 預測歷史
- [x] 六模型初步回測、時間對齊稽核與互補性分析
- [x] 建立共用 ML/DL 研究模組及本機驗證
- [x] LSTM、GRU、TCN 本機 GPU 運行驗證
- [x] 九模型統一 ML/DL Walk-Forward Benchmark（60 日）
- [x] 舊研究程式封存、重構後九模型及網站回歸測試
- [ ] Transformer 導入與十模型評估
- [ ] 九模型或十模型互補性分析
- [ ] 多股票、長期間獨立樣本評估與機率校準
- [ ] 動態模型選擇、Soft Voting、Weighted Voting、Stacking
- [ ] 多模型 SQLite 資料架構、模型版本與 Drift 監控
- [ ] Shadow Mode 影子預測及獨立前瞻驗證
- [ ] ADMIN 模型管理權限、正式預測引擎整合與部署驗證

## 版本管理與限制

使用開發分支進行研究；通過驗證後再考慮合併正式分支。避免將 .env、正式 DB、研究 DB、Log、備份、node_modules 與大型模型權重提交 Git。已被 Git 追蹤的資料不會因 .gitignore 自動解除追蹤，需另外規劃安全遷移與備份。

歷史頁面的現有查詢適用小型資料集；資料規模成長時可改用 SQL 條件分頁與索引。市場資料可能延遲或缺漏，模型也可能受到市場結構變化及過擬合影響。尚無證據證明增加模型數量可以穩定提升準確率，所有預測結果僅供研究及資訊分析。

