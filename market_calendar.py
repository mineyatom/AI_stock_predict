# market_calendar.py

from datetime import datetime, timedelta
from FinMind.data import DataLoader
from taiwan_holidays.taiwan_calendar import TaiwanCalendar


calendar = TaiwanCalendar()

# 2027 年（民國 116 年）證交所公告之集中市場預定休市日。
# https://www.twse.com.tw/zh/trading/holiday.html
# 每年須核對並更新；臨時休市仍須依實際市場資料確認。
TWSE_CALENDAR_SOURCE = "https://www.twse.com.tw/zh/trading/holiday.html"
TWSE_CLOSED_2027 = frozenset({
    "2027-01-01",
    *(f"2027-02-{day:02d}" for day in range(2, 11)),
    "2027-02-28", "2027-03-01",
    "2027-04-04", "2027-04-05", "2027-04-06",
    "2027-04-30", "2027-05-01", "2027-06-09",
    "2027-09-15", "2027-09-28",
    "2027-10-10", "2027-10-11", "2027-10-25",
    "2027-12-24", "2027-12-25", "2027-12-31",
})


def get_market_data_status(
    date_value: datetime | str,
    stock_id: str = "2330"
) -> bool | None:
    """
    查詢指定日期是否有台股成交資料。

    回傳：
    True  = 有交易資料
    False = 沒有交易資料
    None  = FinMind 查詢失敗
    """

    if isinstance(date_value, datetime):
        date_str = date_value.strftime("%Y-%m-%d")
    else:
        date_str = str(date_value)

    api = DataLoader()

    try:
        df = api.taiwan_stock_daily(
            stock_id=stock_id,
            start_date=date_str,
            end_date=date_str
        )

        return not df.empty

    except Exception as e:
        print(
            f"[market_calendar] FinMind 查詢失敗："
            f"{date_str}，原因：{e}"
        )
        return None


def has_market_data(
    date_value: datetime | str,
    stock_id: str = "2330"
) -> bool:
    """
    提供原本的市場資料判斷功能。
    """

    status = get_market_data_status(
        date_value=date_value,
        stock_id=stock_id
    )

    return status is True


def is_scheduled_trade_day(date_value: datetime | str) -> bool:
    """
    判斷是否為預期交易日。
    用於未來日期，例如：明天、下一個預測日。
    """

    if isinstance(date_value, str):
        date_obj = datetime.strptime(date_value, "%Y-%m-%d")
    else:
        date_obj = date_value

    date_str = date_obj.strftime("%Y-%m-%d")

    # 未取得新年度官方開休市表時，不猜測未來的交易日。
    if date_obj.year >= 2028:
        raise ValueError(f"尚未更新 {date_obj.year} 年證交所交易日曆")

    if date_obj.weekday() >= 5:
        return False

    if date_obj.year == 2027:
        return date_str not in TWSE_CLOSED_2027

    # 舊年度沿用原有套件，但資料不足時不再預設為交易日。
    try:
        return not calendar.is_holiday(date_str)
    except ValueError as e:
        raise ValueError(f"無法確認 {date_str} 是否為交易日：{e}") from e


def get_next_trade_day(
    start_date: datetime | str
) -> datetime:
    """
    取得下一個預期交易日。

    用於預測日期判斷：
    - 排除週末
    - 排除國定假日
    - 不使用 FinMind 判斷今天，因為開盤前本來就沒有成交資料

    颱風假與臨時休市由每日 15:00 的
    shift_untraded_prediction_dates() 負責處理。
    """

    if isinstance(start_date, str):
        current_date = datetime.strptime(
            start_date,
            "%Y-%m-%d"
        )
    else:
        current_date = start_date

    for _ in range(30):

        if is_scheduled_trade_day(
            current_date
        ):
            return current_date

        current_date += timedelta(days=1)

    raise ValueError(
        "30 天內找不到下一個預期交易日"
    )

def can_verify_market_data(
    date_value: datetime | str,
    now: datetime | None = None
) -> bool:
    """
    判斷指定日期是否已經可以用 FinMind
    確認實際交易狀態。

    規則：
    - 過去日期：可以確認
    - 今天：15:00 後可以確認
    - 未來日期：不能確認
    """

    if now is None:
        now = datetime.now()

    if isinstance(date_value, str):
        date_obj = datetime.strptime(
            date_value,
            "%Y-%m-%d"
        )
    else:
        date_obj = date_value

    target_date = date_obj.date()
    today = now.date()

    if target_date < today:
        return True

    if target_date > today:
        return False

    verify_time = now.replace(
        hour=15,
        minute=0,
        second=0,
        microsecond=0
    )

    return now >= verify_time


def is_real_trade_day(date_value: datetime | str) -> bool:
    """
    判斷指定日期是否真的有交易。
    用於驗證，不用於未來預測。
    """
    return has_market_data(date_value)