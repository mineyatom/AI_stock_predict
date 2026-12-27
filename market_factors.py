"""首頁市場觀察標籤：使用已公布的市場資料，不呼叫 LLM。"""

import json
import re
import threading
import time
import urllib.parse
import urllib.request
from datetime import date
from math import isfinite

from market_data import get_sector_strength

_FOREIGN_CACHE = {}
_FOREIGN_LOCK = threading.Lock()
_US_NAMES = ("SOX 指數", "NVDA", "QQQ")


def _factor(key, label, status, detail, data_date, source):
    return {
        "key": key,
        "label": label,
        "status": status,
        "detail": detail,
        "date": data_date,
        "source": source,
    }


def unavailable_market_factors():
    return [
        _factor("semiconductor", "半導體資料不足", "unknown",
                "目前無法取得半導體類指數漲跌幅", None, "TWSE"),
        _factor("foreign", "外資資料不足", "unknown",
                "目前無法取得上市外陸資買賣超", None, "TWSE"),
        _factor("technology", "美科技股資料不足", "unknown",
                "需取得同一交易日的 SOX、NVDA、QQQ", None, "FinMind"),
    ]


def _number(value):
    try:
        n = float(str(value).replace(",", "").replace("%", "").strip())
        return n if isfinite(n) else None
    except (ValueError, TypeError):
        return None


def _direction(n):
    return "positive" if n > 0 else "negative" if n < 0 else "neutral"


def _parse_twse_foreign(payload, requested_date):
    """核對報表日期，避免網站回傳其他交易日的數值卻標成指定日期。"""
    if payload.get("stat") != "OK":
        return None
    report_date = str(payload.get("date", ""))
    title = str(payload.get("title", ""))
    if re.fullmatch(r"\d{8}", report_date):
        actual_date = f"{report_date[:4]}-{report_date[4:6]}-{report_date[6:]}"
    elif re.fullmatch(r"\d{4}-\d{2}-\d{2}", report_date):
        actual_date = report_date
    else:
        match = re.search(r"(\d{2,4})年(\d{1,2})月(\d{1,2})日", title)
        if not match:
            return None
        year, month, day = map(int, match.groups())
        try:
            actual_date = date(year + 1911 if year < 1911 else year,
                               month, day).isoformat()
        except ValueError:
            return None
    if actual_date != requested_date:
        return None

    fields = payload.get("fields") or []
    rows = payload.get("data") or []
    try:
        name_index = fields.index("單位名稱")
        net_index = fields.index("買賣差額")
    except ValueError:
        return None
    for row in rows:
        if len(row) <= max(name_index, net_index):
            continue
        label = re.sub(r"\s+", "", str(row[name_index])).replace("（", "(").replace("）", ")")
        if label == "外資及陸資(不含外資自營商)":
            return _number(row[net_index])
    return None


def _foreign_net(trading_date):
    # 只查類股報表的交易日，避免跨日期混用。
    # 成功與失敗皆短暫節流，下一次仍可更新正式盤後金額。
    with _FOREIGN_LOCK:
        now = time.monotonic()
        cached = _FOREIGN_CACHE.get(trading_date)
        if cached and now - cached[0] < (1800 if cached[1] is not None else 120):
            return cached[1]
        params = urllib.parse.urlencode({
            "dayDate": trading_date.replace("-", ""),
            "type": "day",
            "response": "json",
        })
        url = "https://www.twse.com.tw/rwd/zh/fund/BFI82U?" + params
        result = None
        try:
            request = urllib.request.Request(url, headers={
                "User-Agent": "Mozilla/5.0",
                "Accept": "application/json",
            })
            with urllib.request.urlopen(request, timeout=8) as response:
                payload = json.loads(response.read().decode("utf-8"))
            result = _parse_twse_foreign(payload, trading_date)
        except Exception as exc:
            print(f"[WARN] TWSE 外資金額取得失敗：{exc}")
        if len(_FOREIGN_CACHE) > 30:
            _FOREIGN_CACHE.clear()
        _FOREIGN_CACHE[trading_date] = (time.monotonic(), result)
        return result


def get_market_factors(market_data):
    semiconductor, foreign, technology = unavailable_market_factors()
    try:
        sectors = get_sector_strength()
        rows = sectors.get("all_sectors") or (
            sectors.get("strong", []) + sectors.get("weak", [])
        )
        row = next((r for r in rows if r.get("name") == "半導體"), None)
        value = _number(row.get("change_percent")) if row else None
        sector_date = row.get("date") if row else None
        if value is not None and sector_date:
            status = _direction(value)
            label = {"positive": "半導體上漲", "negative": "半導體下跌",
                     "neutral": "半導體持平"}[status]
            semiconductor = _factor(
                "semiconductor", f"{label} {value:+.2f}%", status,
                "TWSE 半導體類指數當日收盤漲跌幅（非模型預測）",
                sector_date, "TWSE")
        trading_date = sectors.get("date")
        net = _foreign_net(trading_date) if trading_date else None
        if net is not None:
            status = _direction(net)
            label = {"positive": "外資買超", "negative": "外資賣超",
                     "neutral": "外資買賣平衡"}[status]
            foreign = _factor(
                "foreign", f"{label} {abs(net) / 100000000:.2f} 億", status,
                "上市市場外資及陸資（不含外資自營商）買賣差額，單位新台幣元",
                trading_date, "TWSE")
    except Exception as exc:
        print(f"[WARN] TWSE 市場標籤取得失敗：{exc}")

    by_name = {item.get("name"): item for item in market_data or []}
    us = [by_name.get(name, {}) for name in _US_NAMES]
    changes = [_number(item.get("change")) for item in us]
    dates = [item.get("date") for item in us]
    if all(v is not None for v in changes) and all(dates) and len(set(dates)) == 1:
        up = sum(n > 0 for n in changes)
        down = sum(n < 0 for n in changes)
        status = "positive" if up >= 2 else "negative" if down >= 2 else "neutral"
        label = {"positive": "美科技股偏多", "negative": "美科技股偏空",
                 "neutral": "美科技股訊號分歧或持平"}[status]
        details = "、".join(f"{name} {change:+.2f}%" for name, change in zip(_US_NAMES, changes))
        technology = _factor(
            "technology", f"{label} {up}漲/{down}跌", status,
            f"{details}；三項指標至少兩項上漲／下跌即偏多／偏空。",
            dates[0], "FinMind")

    return [semiconductor, foreign, technology]
