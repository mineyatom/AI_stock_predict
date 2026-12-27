from fastapi import FastAPI, Request, Form
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles

from market_data import(
    get_market_data,
    get_sector_strength,
)

from market_factors import get_market_factors, unavailable_market_factors
from market_news import get_market_news
from market_session import get_market_session

from evaluation.model_monitor import get_model_monitor

from predictor import predict_stock
from prediction_api import router as prediction_api_router
from ranking_api import router as ranking_api_router
from evaluation_api import router as evaluation_api_router
from history_api import router as history_api_router

from log_manager import(
    get_latest_prediction,
    get_prediction_history,
    update_prediction_result,
    get_accuracy_chart_data,
    get_confidence_stats,
    get_recent_accuracy_stats,
    get_high_confidence_accuracy,
    save_prediction_log,
    
    )

from market_price import(
    get_stock_price
)

from scheduler import start_scheduler, scheduler

from ollama_analyzer import analyze_prediction_with_ollama

from feature_description import explain_feature_list

from confidence_manager import get_confidence_level
from market_summary import generate_market_summary

from summary_manager import (
    get_today_prediction_summary,
    get_market_signal,
    get_model_confidence
)

from stock_chat import chat_with_model

from model_evaluator import (
    evaluate_model,
    evaluate_confidence_bins,
    evaluate_stock_accuracy
)



from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text as sql_text





app = FastAPI()
app.include_router(prediction_api_router)
app.include_router(ranking_api_router)
app.include_router(evaluation_api_router)
app.include_router(history_api_router)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5174",
        "http://127.0.0.1:5174",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
from database import engine
from models import Base

Base.metadata.create_all(bind=engine)
latest_prediction_result = None


@app.on_event("startup")
def startup_event():
    start_scheduler()


app.mount(
    "/static",
    StaticFiles(
        directory="static"
    ),
    name="static"
)


templates = Jinja2Templates(directory="templates")


@app.get("/api/dashboard")
def dashboard_api():
    """
    提供 React Dashboard 使用的即時資料。
    """

    try:
        history_data = get_prediction_history()

        history = history_data.get(
            "history",
            []
        )

        # ==========================
        # 沒有任何預測資料
        # ==========================

        if not history:
            return {
                "latest_date": None,
                "prediction_count": 0,
                "high_confidence_count": 0,
                "accuracy": 0,
                "validated_count": 0,
                "total_count": 0,
                "predictions": [],
                "market_factors": unavailable_market_factors(),
            }

        # ==========================
        # 找出最新預測日期
        # ==========================

        valid_dates = [
            item.get("預測日期")
            for item in history
            if item.get("預測日期")
        ]

        latest_date = max(valid_dates)

        # ==========================
        # 最新日期的所有預測
        # ==========================

        today_predictions = [
            item
            for item in history
            if item.get("預測日期") == latest_date
        ]

        # ==========================
        # 高信心預測 >= 70%
        # ==========================

        high_confidence_count = sum(
            1
            for item in today_predictions
            if float(
                item.get("信心值") or 0
            ) >= 70
        )

        # ==========================
        # React 使用格式
        # ==========================

        predictions = []

        for item in today_predictions:

            stock_code = str(
                item.get("股票代號", "")
            )

            # 舊資料可能有 2330.TW
            stock_code = (
                stock_code
                .replace(".TW", "")
                .replace(".TWO", "")
            )

            predictions.append({
                "code": stock_code,
                "name": item.get(
                    "股票名稱",
                    ""
                ),
                "direction": item.get(
                    "預測結果",
                    ""
                ),
                "confidence": float(
                    item.get("信心值") or 0
                ),
                "up_probability": float(
                    item.get("上漲機率") or 0
                ),
                "down_probability": float(
                    item.get("下跌機率") or 0
                ),
                "predict_close": item.get(
                    "隔日預測參考價"
                ),
                "lower_price": item.get(
                    "預測區間下緣"
                ),
                "upper_price": item.get(
                    "預測區間上緣"
                ),
            })
        # ==========================
        # AI 市場展望
        # ==========================

        up_count = sum(
            1
            for item in today_predictions
            if item.get("預測結果") == "上漲"
        )

        down_count = sum(
            1
            for item in today_predictions
            if item.get("預測結果") == "下跌"
        )

        prediction_summary = {
            "total_stocks": len(today_predictions),
            "up_count": up_count,
            "down_count": down_count,
            "high_confidence_count": high_confidence_count,
        }

        market_signal, market_signal_class = get_market_signal(
            prediction_summary
        )

        model_confidence, model_confidence_class = get_model_confidence(
            prediction_summary
        )

        market_data = []
        try:
            market_data = get_market_data()

            market_summary = generate_market_summary(
                market_data=market_data,
                prediction_summary=prediction_summary,
                prediction_date=latest_date,
            )

        except Exception as e:
            print(
                f"[ERROR] AI 市場展望產生失敗：{e}"
            )

            market_summary = "AI 市場分析暫時無法產生。"

        try:
            market_factors = get_market_factors(market_data)
        except Exception as e:
            print(f"[WARN] 市場因子取得失敗：{e}")
            market_factors = unavailable_market_factors()

        return {
            "latest_date": latest_date,

            "prediction_count": len(
                today_predictions
            ),

            "high_confidence_count":
                high_confidence_count,

            "accuracy": round(
                float(
                    history_data.get(
                        "accuracy",
                        0
                    ) or 0
                ),
                2
            ),

            "validated_count":
                history_data.get(
                    "validated_count",
                    0
                ),

            "total_count":
                history_data.get(
                    "total_count",
                    0
                ),

            "predictions": predictions,
            

            "market_signal": market_signal,
            "market_signal_class": market_signal_class,

            "model_confidence": model_confidence,
            "model_confidence_class": model_confidence_class,

            "market_summary": market_summary,
            "market_factors": market_factors,

            "market_outlook": {
                "up_count": up_count,
                "down_count": down_count,
                "high_confidence_count": high_confidence_count,
                "total_stocks": len(today_predictions),
            },
        }

    except Exception as e:

        print(
            f"[ERROR] Dashboard API 取得失敗：{e}"
        )

        return {
            "error": str(e)
        }


@app.get("/")
def home(request: Request):
    update_prediction_result()

    market_data = get_market_data()

    history_data = get_prediction_history()

    latest_prediction = get_latest_prediction()

    accuracy_chart = get_accuracy_chart_data()

    confidence_stats = get_confidence_stats()

    recent_accuracy_stats = get_recent_accuracy_stats()

    high_confidence_accuracy = get_high_confidence_accuracy()


    

    current_stock_price = None

    market_summary = None

    prediction_summary = get_today_prediction_summary()

    market_signal, market_signal_class = get_market_signal(
        prediction_summary
    )

    model_confidence, model_confidence_class = get_model_confidence(
        prediction_summary
    )

    try:
        summary_dates = [
            item.get("預測日期")
            for item in history_data.get("history", [])
            if item.get("預測日期")
        ]

        summary_prediction_date = (
            max(summary_dates)
            if summary_dates
            else None
        )

        if summary_prediction_date:
            market_summary = generate_market_summary(
                market_data=market_data,
                prediction_summary=prediction_summary,
                prediction_date=summary_prediction_date,
            )
        else:
            market_summary = "目前沒有可用的預測資料。"

    except Exception as e:
        print("AI 市場分析產生失敗：", e)
        market_summary = "AI 市場分析暫時無法產生。"

   

    if latest_prediction:
        current_stock_price = get_stock_price(
            latest_prediction["stock_id"]
        )

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "market_data": market_data,
            "market_summary": market_summary,
            "accuracy": history_data["accuracy"],
            "validated_count": history_data["validated_count"],
            "total_count": history_data["total_count"],
            "latest_prediction": latest_prediction,
            "accuracy_chart": accuracy_chart,
            "current_stock_price": current_stock_price,
            "confidence_stats": confidence_stats,
            "recent_accuracy_stats": recent_accuracy_stats,
            "high_confidence_accuracy": high_confidence_accuracy,
            
            "market_signal": market_signal,
            "market_signal_class": market_signal_class,
            "model_confidence": model_confidence,
            "model_confidence_class": model_confidence_class,
            
        }
    )

@app.get("/predict")
def predict_page(request: Request):

    return templates.TemplateResponse(
        request=request,
        name="predict.html",
        context={
            "result": None
        }
    )


@app.post("/predict")
def run_predict(
    request: Request,
    stock_id: str = Form(...)
):
    global latest_prediction_result

    result = predict_stock(stock_id)

    confidence_level = get_confidence_level(
        result.get("confidence", 0)
    )

    result["confidence_level"] = confidence_level

    latest_prediction_result = result

    ai_analysis = analyze_prediction_with_ollama(
        result
    )

    positive_factors = explain_feature_list(
        result.get("positive_factors", [])
    )

    negative_factors = explain_feature_list(
        result.get("negative_factors", [])
    )

    return templates.TemplateResponse(
        request=request,
        name="predict.html",
        context={
            "result": result,
            "ai_analysis": ai_analysis,
            "positive_factors": positive_factors,
            "negative_factors": negative_factors,
            "confidence_level": confidence_level,
        }
    )


@app.post("/chat")
def chat_model(
    stock_id: str = Form(...),
    question: str = Form(...)
):
    global latest_prediction_result

    if latest_prediction_result is None:
        return {
            "answer": "請先完成股票預測後，再使用 AI 模型助手。"
        }

    result = latest_prediction_result

    if result.get("stock_id") != stock_id:
        return {
            "answer": "目前 AI 模型助手只能解釋剛剛完成的股票預測結果。"
        }

    answer = chat_with_model(
        question=question,
        prediction_data=result
    )

    return {
        "answer": answer
    }
    


@app.get("/history")
def history_page(
    request: Request
):

    data = (
    get_prediction_history()
    )   
   
    return templates.TemplateResponse(
        request=request,
        name="history.html",
        context={
           "history": data["history"],
            "accuracy": data["accuracy"],
            "validated_count":
                data["validated_count"],
            "total_count":
                data["total_count"]
        }
    )


@app.get("/ranking")
def ranking_page(request: Request):

    stock_accuracy = evaluate_stock_accuracy()

    return templates.TemplateResponse(
        request=request,
        name="ranking.html",
        context={
            "stock_accuracy": stock_accuracy
        }
    )


@app.get("/evaluation")
def evaluation_page(request: Request):

    model_metrics = evaluate_model()

    confidence_bins = evaluate_confidence_bins()

    monitor = get_model_monitor()

    return templates.TemplateResponse(
        request=request,
        name="evaluation.html",
        context={
            "model_metrics": model_metrics,
            "confidence_bins": confidence_bins,
            "monitor": monitor,
        }
    )




@app.get("/api/system/status")
def get_system_status():
    """
    Dashboard 系統狀態。

    檢查：
    1. 資料更新：是否存在最新預測資料
    2. 預測模型：核心 predict_stock callable 是否可用
    3. 資料庫連線：實際執行 SELECT 1
    4. 排程任務：APScheduler 是否 running，且必要 jobs 存在
    """

    checks = []

    # ==========================
    # 資料更新
    # ==========================
    try:
        history_data = get_prediction_history()
        history = history_data.get("history", [])

        valid_dates = [
            item.get("預測日期")
            for item in history
            if item.get("預測日期")
        ]

        latest_date = (
            max(valid_dates)
            if valid_dates
            else None
        )

        if latest_date:
            checks.append({
                "key": "data_update",
                "name": "資料更新",
                "status": "normal",
                "label": "正常",
                "detail": f"最新預測：{latest_date}",
            })
        else:
            checks.append({
                "key": "data_update",
                "name": "資料更新",
                "status": "warning",
                "label": "待更新",
                "detail": "目前沒有預測資料",
            })

    except Exception as e:
        checks.append({
            "key": "data_update",
            "name": "資料更新",
            "status": "error",
            "label": "異常",
            "detail": str(e),
        })

    # ==========================
    # 預測模型
    # ==========================
    try:
        model_ready = callable(predict_stock)

        checks.append({
            "key": "prediction_model",
            "name": "預測模型",
            "status": "normal" if model_ready else "error",
            "label": "正常" if model_ready else "異常",
            "detail": (
                "預測核心已載入"
                if model_ready
                else "predict_stock 無法使用"
            ),
        })

    except Exception as e:
        checks.append({
            "key": "prediction_model",
            "name": "預測模型",
            "status": "error",
            "label": "異常",
            "detail": str(e),
        })

    # ==========================
    # SQLite 資料庫
    # ==========================
    try:
        with engine.connect() as connection:
            connection.execute(
                sql_text("SELECT 1")
            )

        checks.append({
            "key": "database",
            "name": "資料庫連線",
            "status": "normal",
            "label": "正常",
            "detail": "SQLite 可正常查詢",
        })

    except Exception as e:
        checks.append({
            "key": "database",
            "name": "資料庫連線",
            "status": "error",
            "label": "異常",
            "detail": str(e),
        })

    # ==========================
    # APScheduler
    # ==========================
    try:
        required_jobs = {
            "daily_validation_job",
            "daily_prediction_job",
        }

        jobs = scheduler.get_jobs()
        job_ids = {
            job.id
            for job in jobs
        }

        missing_jobs = sorted(
            required_jobs - job_ids
        )

        scheduler_running = bool(
            getattr(scheduler, "running", False)
        )

        if scheduler_running and not missing_jobs:
            status = "normal"
            label = "正常"
            detail = f"排程運作中 · {len(jobs)} 個任務"

        elif scheduler_running:
            status = "warning"
            label = "注意"
            detail = (
                "缺少排程："
                + ", ".join(missing_jobs)
            )

        else:
            status = "error"
            label = "停止"
            detail = "Scheduler 未啟動"

        checks.append({
            "key": "scheduler",
            "name": "排程任務",
            "status": status,
            "label": label,
            "detail": detail,
        })

    except Exception as e:
        checks.append({
            "key": "scheduler",
            "name": "排程任務",
            "status": "error",
            "label": "異常",
            "detail": str(e),
        })

    overall = (
        "error"
        if any(
            item["status"] == "error"
            for item in checks
        )
        else "warning"
        if any(
            item["status"] == "warning"
            for item in checks
        )
        else "normal"
    )

    return {
        "overall": overall,
        "checks": checks,
    }


@app.get("/api/health")
async def health():
    # 僅檢查 FastAPI 能否回應；不呼叫 DB、FinMind 或 OpenAI。
    return {"status": "online", "service": "AI Stock Predictor"}


@app.get("/api/market/status")
def market_status():
    return get_market_session()


@app.get("/api/market/news")
def get_news():
    return get_market_news()


@app.get("/api/market/sectors")
def get_market_sectors():
    """
    TWSE 官方盤後產業類股強弱 Top 5。
    """
    try:
        return get_sector_strength(top_n=5)

    except Exception as e:
        print(
            f"[ERROR] 類股強弱 API 失敗：{e}"
        )

        return {
            "date": None,
            "source": "TWSE",
            "strong": [],
            "weak": [],
            "available_count": 0,
            "cached": False,
            "error": str(e),
        }


@app.get("/api/market/candles/{stock_id}")
def get_stock_candles(stock_id: str, days: int = 90):
    """
    取得股票 K 線資料
    提供 React 前端繪製互動式 Candlestick Chart
    """
    try:
        from FinMind.data import DataLoader
        from datetime import datetime, timedelta

        # 最多先限制 5 年，避免一次抓太大量資料
        days = max(30, min(days, 1825))

        end_date = datetime.now().date()
        start_date = end_date - timedelta(days=days)

        api = DataLoader()

        # 如果專案環境變數已有 FINMIND_API_TOKEN，可登入
        import os

        token = os.getenv("FINMIND_API_TOKEN")
        if token:
            api.login_by_token(api_token=token)

        df = api.taiwan_stock_daily(
            stock_id=stock_id,
            start_date=start_date.strftime("%Y-%m-%d"),
            end_date=end_date.strftime("%Y-%m-%d"),
        )

        if df is None or df.empty:
            return {
                "stock_id": stock_id,
                "count": 0,
                "data": [],
            }

        candles = []

        for _, row in df.iterrows():
            candles.append({
                "date": str(row["date"]),
                "open": float(row["open"]),
                "high": float(row["max"]),
                "low": float(row["min"]),
                "close": float(row["close"]),
                "volume": int(row["Trading_Volume"]),
            })

        return {
            "stock_id": stock_id,
            "count": len(candles),
            "data": candles,
        }

    except Exception as e:
        print(f"[ERROR] K線資料取得失敗 {stock_id}: {e}")

        return {
            "stock_id": stock_id,
            "count": 0,
            "data": [],
            "error": str(e),
        }