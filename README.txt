AI Stock Predictor — 預測績效頁面 / 四大 React 頁面累積更新
========================================================
合併「股票排行」「歷史紀錄」為一個「預測績效」入口，保留各自頁籤。
包含先前已完成的單股預測、排行及模型評估 API/頁面，方便一次更新。
仍需原專案的市場資料、新聞、市場狀態等 MOCK 清理版模組、CandlestickChart、App.tsx 與原有 CSS。

安裝：
1. 備份 app.py 與 frontend/src/pages 原檔（尤其自行修改過的檔案）。
2. 停止後端 Ctrl+C，將壓縮檔的 .py 檔和 frontend 資料夾依原相對路徑
   合併到 D:\AI_stock_predict（不是整個替換專案資料夾）。
   若 app.py 自行修改過，不要直接覆蓋；保留原有 router 註冊，再加入：
   from history_api import router as history_api_router
   app = FastAPI() 後其他 router 註冊旁加：
   app.include_router(history_api_router)
3. 後端：
   cd D:\AI_stock_predict
   D:\conda_envs\stock_ai\python.exe -m uvicorn app:app --reload
4. 測試：
   http://127.0.0.1:8000/api/history?page=1&page_size=20
   http://127.0.0.1:8000/api/ranking
   http://127.0.0.1:8000/api/evaluation
5. 前端：
   cd D:\AI_stock_predict\frontend
   npm run dev
6. 開啟 http://localhost:5174/#/performance
   點擊「歷史紀錄」頁籤；或在股票排行點擊股票代號/名稱，
   自動切換歷史並精確篩選該股票。
   舊 React hash #/ranking、#/history 仍作為相容入口；
   原有 FastAPI /history、/ranking、/evaluation Jinja2 路由不改動。

歷史紀錄：
- 只讀取既有 SQLite Prediction 資料表；日期為預測日期。
- 搜尋代號或名稱、開始/結束日期（含當日）、驗證狀態及最低信心值。
- 最新預測日優先，同日按資料庫 ID 降序；每頁可選 20/50/100 筆。
- 查詢結果統計只計算符合條件的資料，頁面頂端為既有排行全體統計。
- 已驗證正確/錯誤納入準確率，未驗證排除；無有效樣本顯示 —。
- 點「查看」按需從 DB 讀取當時儲存的 AI 摘要，不重新生成。
- 不新增 CSV 儲存或匯出，不修改 DB、排程和預測核心。
- 目前為現有小型資料集，後端讀取必要明細欄位後做篩選分頁，摘要另按需查詢；
  未來大量多模型資料可將條件與分頁改為 SQL 查詢配合索引。

驗證：Python 語法、TSX/CSS 轉譯、模擬歷史資料的查詢/分頁/日期/信心/狀態/
既存摘要讀取/例外回應均通過。未在你的 Windows 實際資料庫與完整前端專案 build 驗證。
