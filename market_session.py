"""TWSE 普通交易時段（預定狀態，非交易所即時撮合訊號）。"""
import json
import threading
import time as monotonic_time
import urllib.parse
import urllib.request
from datetime import date, datetime, time, timedelta, timezone

TAIPEI = timezone(timedelta(hours=8))
CALENDAR_URL = "https://www.twse.com.tw/rwd/zh/holidaySchedule/holidaySchedule"
CALENDAR_PAGE = "https://www.twse.com.tw/zh/trading/holiday.html"

# 證交所公告 115、116 年開休市資料的備援快照（2026-12-27）。
# 僅列休市日期與例外開市日；不是測試或模擬資料。
# 來源：TWSE 年度開休市表；未含臨時停市或日後公告調整。
_SNAPSHOTS = {
    2026: {
        "closed": """01-01 02-12 02-13 02-15 02-16 02-17 02-18 02-19 02-20
                     02-27 02-28 04-03 04-04 04-05 04-06 05-01 06-19
                     09-25 09-28 10-09 10-10 10-25 10-26 12-25""",
        "open": "01-02 02-11 02-23",
    },
    2027: {
        "closed": """01-01 02-02 02-03 02-04 02-05 02-06 02-07 02-08 02-09 02-10
                     02-28 03-01 04-04 04-05 04-06 04-30 05-01 06-09
                     09-15 09-28 10-10 10-11 10-25 12-24 12-25 12-31""",
        "open": "01-04 02-01 02-11",
    },
}
_lock = threading.Lock()
_cache = {}


def _snapshot(year):
    raw = _SNAPSHOTS.get(year)
    if not raw:
        return None
    return {
        "closed": {date.fromisoformat(f"{year}-{d}"): "TWSE 公告休市" for d in raw["closed"].split()},
        "open": {date.fromisoformat(f"{year}-{d}") for d in raw["open"].split()},
        "calendar_source": "TWSE 年度公告快照（2026-12-27）",
    }


def _parse_calendar(payload, year):
    if str(payload.get("stat", "")).lower() != "ok":
        raise ValueError("開休市表 API 未成功")
    rows = payload.get("data")
    if not isinstance(rows, list) or not rows:
        raise ValueError("開休市表沒有資料")
    if "queryYear" in payload and str(payload["queryYear"]) not in {str(year), str(year-1911)}:
        raise ValueError("開休市表年份不符")
    fields = payload.get("fields", [])
    if not isinstance(fields, list):
        raise ValueError("開休市表欄位格式錯誤")
    di, ni = fields.index("日期"), fields.index("名稱")
    si = fields.index("說明") if "說明" in fields else None
    closed = {}
    opened = set()
    for row in rows:
        day = date.fromisoformat(str(row[di]).strip())
        if day.year != year:
            raise ValueError("開休市表含其他年度")
        name = str(row[ni]).strip()
        description = str(row[si]) if si is not None else ""
        if any(word in name for word in ("開始交易", "最後交易日", "補行交易", "補行開市")):
            opened.add(day)
        elif any(word in name + description for word in ("休市", "放假", "補假", "無交易", "不交易")):
            closed[day] = name
        else:
            # 不認識的公告不盲目判成開市，改用已核對過的快照或未知狀態。
            raise ValueError(f"無法辨識的開休市公告：{name}")
    if not closed or not opened or set(closed) & opened:
        raise ValueError("開休市表不完整或互相矛盾")
    return {"closed": closed, "open": opened, "calendar_source": "TWSE 官方開休市 API"}


def _fetch_calendar(year):
    params = urllib.parse.urlencode({"queryYear": year-1911, "response": "json"})
    request = urllib.request.Request(CALENDAR_URL + "?" + params, headers={
        "User-Agent": "Mozilla/5.0", "Accept": "application/json",
    })
    with urllib.request.urlopen(request, timeout=5) as response:
        body = response.read(512 * 1024 + 1)
    if len(body) > 512 * 1024:
        raise ValueError("開休市表過大")
    return _parse_calendar(json.loads(body), year)


def _calendar(year):
    with _lock:
        entry = _cache.get(year)
        now = monotonic_time.monotonic()
        if entry and now < entry["retry_at"]:
            return entry["data"]
        try:
            data = _fetch_calendar(year)
            ttl = 6 * 3600
        except Exception as exc:
            print(f"[MARKET WARN] {year} 開休市表取得失敗：{exc}")
            data = (entry["data"] if entry else None) or _snapshot(year)
            if data and data["calendar_source"] == "TWSE 官方開休市 API":
                data = {**data, "calendar_source": "TWSE 官方開休市 API 舊快取"}
            ttl = 1800
        _cache[year] = {"data": data, "retry_at": monotonic_time.monotonic() + ttl}
        return data


def classify_session(now, calendar):
    """依官方年度交易日及普通盤 09:00–13:30 判斷，不涵蓋盤後或臨時停市。"""
    if now.tzinfo is None:
        raise ValueError("需要帶時區的時間")
    now = now.astimezone(TAIPEI)
    day = now.date()
    clock = now.time()
    if calendar is None:
        return "unknown", "狀態待確認", "尚未取得本年度證交所開休市表"
    if day in calendar["closed"]:
        return "holiday", "Market Holiday", calendar["closed"][day]
    if day.weekday() >= 5 and day not in calendar["open"]:
        return "holiday", "Market Holiday", "週末休市"
    if clock < time(9, 0):
        return "preopen", "Pre-Market", "普通交易尚未開始"
    if clock < time(13, 30):
        return "open", "Market Open", "依交易日程，普通交易時段"
    return "closed", "Market Closed", "普通交易時段已結束"


def get_market_session():
    now = datetime.now(TAIPEI)
    year = now.year
    calendar = _calendar(year)
    # 網路查詢可能跨越時間邊界，使用取得資料後的時鐘重新判斷。
    now = datetime.now(TAIPEI)
    if now.year != year:
        calendar = _calendar(now.year)
    status, label, detail = classify_session(now, calendar)
    return {
        "status": status,
        "label": label,
        "detail": detail,
        "checked_at": now.isoformat(timespec="seconds"),
        "timezone": "Asia/Taipei",
        "session": "09:00–13:30",
        "calendar_source": calendar["calendar_source"] if calendar else None,
        "source_url": CALENDAR_PAGE,
        "scheduled_only": True,
    }
