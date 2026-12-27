from apscheduler.schedulers.background import BackgroundScheduler

from predictor import predict_stock

import gc

from ollama_analyzer import analyze_prediction_with_ollama

from log_manager import (
    save_prediction_log,
    update_prediction_result,
    prediction_exists_for_date,
    get_prediction_stock_codes_for_date,
    shift_untraded_prediction_dates,
)

from pytz import timezone
from datetime import datetime, timedelta
import traceback

from market_calendar import get_next_trade_day


# ==========================
# Scheduler
# ==========================

TAIPEI_TZ = timezone("Asia/Taipei")


def taipei_now() -> datetime:
    """取得台北時間，並轉為 naive datetime 以相容既有日期比較邏輯。"""
    return datetime.now(TAIPEI_TZ).replace(tzinfo=None)


scheduler = BackgroundScheduler(
    timezone=TAIPEI_TZ
)


# ==========================
# 熱門股票
# ==========================

HOT_STOCKS = [
    "2330",
    "2454",
    "2317",
    "3661",
    "6669",
    "2382",
    "3231",
    "2356",
    "3017",
    "3443",
    "2308",
    "3711",
    "3037",
    "2379",
    "2408",
    "2337",
    "2357",
    "1303",
    "0050",
    "2345",
    "2303",
]


# ==========================
# 取得下一交易日
# ==========================

def get_next_trade_date(
    now: datetime | None = None
) -> str:

    """
    取得下一個真實交易日。
    """

    if now is None:
        now = taipei_now()

    market_close_time = now.replace(
        hour=13,
        minute=30,
        second=0,
        microsecond=0
    )

    if now >= market_close_time:

        start_date = (
            now + timedelta(days=1)
        )

    else:

        start_date = now

    next_trade_day = get_next_trade_day(
        start_date
    )

    return next_trade_day.strftime(
        "%Y-%m-%d"
    )


# ==========================
# 每日自動預測
# ==========================

def run_daily_prediction(
    target_date=None,
    stock_ids=None,
):

    """
    執行每日股票預測。

    target_date:
        None
            → 正常排程模式，自動取得下一交易日

        "2026-08-14"
            → 手動補跑模式，強制將預測日期寫成指定日期
    """

    # ==========================
    # 決定本輪預測日期
    # ==========================

    if target_date is None:

        target_date = get_next_trade_date()

    print(
        f"開始自動預測："
        f"{taipei_now()}"
    )

    print(
        f"[INFO] 本輪預測日期："
        f"{target_date}"
    )

    # ==========================
    # 決定本輪要跑哪些股票
    # ==========================

    stocks_to_run = (
        HOT_STOCKS
        if stock_ids is None
        else list(stock_ids)
    )

    print(
        f"[INFO] 本輪股票數："
        f"{len(stocks_to_run)}"
    )

    # ==========================
    # 逐檔預測
    # ==========================

    for stock_id in stocks_to_run:

        # 每一檔股票重新初始化
        # 避免保留上一檔股票的參考
        result = None
        ai_analysis = None
        lower_price = None
        upper_price = None

        try:

            # ==========================
            # 模型預測
            # ==========================

            print(
                f"[RUN] 開始預測 {stock_id}"
            )

            result = predict_stock(
                stock_id
            )
            # XGBoost / SHAP 預測完成後先清理無用物件
            gc.collect()
            print(
            f"[MEM] {stock_id} "
            f"模型完成，已先執行記憶體清理"
            )
            # ==========================
            # AI 分析
            # ==========================

            ai_analysis = (
                analyze_prediction_with_ollama(
                    result
                )
            )

            # ==========================
            # 預測價格區間
            # ==========================

            lower_price, upper_price = (
                result["price_range"]
                .split(" ~ ")
            )

            # ==========================
            # 寫入 SQLite
            # ==========================

            save_prediction_log(

                predict_date=target_date,

                stock_code=result[
                    "stock_id"
                ],

                stock_name=result[
                    "stock_name"
                ],

                prediction_text=result[
                    "direction"
                ],

                confidence=result[
                    "confidence"
                ],

                up_probability=result[
                    "up_probability"
                ],

                down_probability=result[
                    "down_probability"
                ],

                predict_close=result[
                    "latest_close"
                ],

                lower_price=lower_price,

                upper_price=upper_price,

                ai_summary=ai_analysis,

            )

            print(
                f"[OK] {stock_id} "
                f"預測完成，"
                f"預測日期：{target_date}，"
                f"AI摘要已保存"
            )

        except Exception as e:

            print(
                f"[ERROR] {stock_id} "
                f"預測失敗：{e}"
            )

            traceback.print_exc()

        finally:

            # ==========================
            # 每檔股票結束後清理記憶體
            # ==========================

            result = None
            ai_analysis = None
            lower_price = None
            upper_price = None

            gc.collect()

            print(
                f"[MEM] {stock_id} "
                f"預測結束，已執行記憶體清理"
            )

    print(
        f"本輪自動預測完成，"
        f"預測日期：{target_date}"
    )


# ==========================
# 補跑遺漏預測
# ==========================

def recover_missing_prediction():
    target_date = get_next_trade_date()

    print(
        f"[CHECK] 檢查預測完整性：{target_date}"
    )

    existing_codes = set(
        get_prediction_stock_codes_for_date(
            target_date
        )
    )

    missing_stocks = [
        stock_id
        for stock_id in HOT_STOCKS
        if stock_id not in existing_codes
    ]

    completed_count = len(HOT_STOCKS) - len(missing_stocks)

    print(
        f"[INFO] {target_date} 預測完成度："
        f"{completed_count}/{len(HOT_STOCKS)}"
    )

    if not missing_stocks:
        print(
            f"[OK] {target_date} 全部 "
            f"{len(HOT_STOCKS)} 支已完成，不需補跑"
        )
        return

    print(
        f"[WARN] {target_date} 缺少 "
        f"{len(missing_stocks)} 支："
        f"{', '.join(missing_stocks)}"
    )

    try:
        run_daily_prediction(
            target_date=target_date,
            stock_ids=missing_stocks,
        )

        final_codes = set(
            get_prediction_stock_codes_for_date(
                target_date
            )
        )

        still_missing = [
            stock_id
            for stock_id in HOT_STOCKS
            if stock_id not in final_codes
        ]

        final_completed = len(HOT_STOCKS) - len(still_missing)

        if still_missing:
            print(
                f"[WARN] {target_date} 補跑後完成度："
                f"{final_completed}/{len(HOT_STOCKS)}，"
                f"仍缺：{', '.join(still_missing)}"
            )
        else:
            print(
                f"[OK] {target_date} 補跑完成："
                f"{len(HOT_STOCKS)}/{len(HOT_STOCKS)}"
            )

    except ValueError as e:
        print(f"[WARN] 補預測略過：{e}")

    except Exception as e:
        print(f"[ERROR] 補預測失敗：{e}")
        traceback.print_exc()


def safe_recover_missing_prediction():
    """
    每日補漏的安全包裝。
    Recovery 發生例外時只記錄錯誤，
    不影響 FastAPI / Zeabur 服務。
    """

    try:

        recover_missing_prediction()

    except Exception as e:

        print(
            f"[ERROR] 00:30 補預測失敗：{e}"
        )

        traceback.print_exc()


# ==========================
# 每日驗證流程
# ==========================

def run_daily_validation():

    print(
        f"[INFO] 開始每日休市檢查："
        f"{taipei_now().strftime('%Y-%m-%d %H:%M:%S')}"
    )

    # ==========================
    # 處理休市日期
    # ==========================

    shift_untraded_prediction_dates()

    print(
        f"[RUN] 開始每日預測驗證："
        f"{taipei_now().strftime('%Y-%m-%d %H:%M:%S')}"
    )

    # ==========================
    # 更新實際結果
    # ==========================

    update_prediction_result()

    print(
        "[OK] 每日驗證流程完成"
    )


# ==========================
# 啟動 Scheduler
# ==========================

def start_scheduler():

    # ==========================
    # 啟動時先執行驗證
    # ==========================

    run_daily_validation()

    # ==========================
    # 每日 15:00 驗證
    # ==========================

    scheduler.add_job(

        run_daily_validation,

        trigger="cron",

        hour=15,

        minute=0,

        id="daily_validation_job",

        replace_existing=True,

    )

    # ==========================
    # 每日 21:00 預測下一交易日
    # ==========================

    scheduler.add_job(

        run_daily_prediction,

        trigger="cron",

        hour=21,

        minute=0,

        id="daily_prediction_job",

        replace_existing=True,

    )

    # ==========================
    # 每日 00:30 補預測
    # ==========================

    scheduler.add_job(

        safe_recover_missing_prediction,

        trigger="cron",

        hour=0,

        minute=30,

        id="prediction_recovery_0030",

        replace_existing=True,

    )

    # ==========================
    # 啟動 Scheduler
    # ==========================

    scheduler.start()

    print(
        f"[INFO] 排程已建立："
        f"{taipei_now().strftime('%Y-%m-%d %H:%M:%S')}"
    )

    print(
        f"[OK] Scheduler 已啟動："
        f"{taipei_now().strftime('%Y-%m-%d %H:%M:%S')}"
    )

    # ==========================
    # 顯示所有排程
    # ==========================

    print("=" * 60)
    print("[INFO] Scheduler Jobs")
    print("=" * 60)

    for job in scheduler.get_jobs():

        print(
            f"[JOB] id={job.id} | "
            f"next_run_time={job.next_run_time}"
        )

    print("=" * 60)