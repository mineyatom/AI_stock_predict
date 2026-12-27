from FinMind.data import DataLoader

from datetime import datetime, timedelta, timezone
from math import isfinite


def _market_date(value):
    try:
        return datetime.strptime(str(value)[:10], "%Y-%m-%d").date().isoformat()
    except (TypeError, ValueError):
        return None


def get_market_data():

    market_data = []

   # ==========================
    # 台股加權（FinMind）
    # ==========================
    try:

        api = DataLoader()

        start_date = (
            datetime.now(timezone(timedelta(hours=8)))
            - timedelta(days=10)
         ).strftime("%Y-%m-%d")

        twii = api.taiwan_stock_daily(
            stock_id="TAIEX",
            start_date=start_date
        )

        twii = twii.sort_values("date").dropna(subset=["close"])

        latest_close = float(
            twii.iloc[-1]["close"]
        )

        previous_close = float(
            twii.iloc[-2]["close"]
         )

        if not isfinite(latest_close) or not isfinite(previous_close) or previous_close <= 0:
            raise ValueError("收盤價無效")

        change_percent = round(
            (
                (
                    latest_close
                    - previous_close
                )
                / previous_close
            ) * 100,
            2
        )

        direction = (
            "rise"
            if change_percent >= 0
            else "fall"
        )

        market_data.append(
            {
                "name": "台股加權",
                "price": format(
                    round(
                        latest_close,
                        2
                    ),
                    ","
                ),
                "change": change_percent,
                "direction": direction,
                "date": _market_date(twii.iloc[-1]["date"]),
            }
        )

    except Exception as e:

        print(
            f"台股加權錯誤：{e}"
        )

    # ==========================
    # 美股市場（FinMind）
    # ==========================
    symbols = {
        "SOX 指數": "^SOX",
        "NVDA": "NVDA",
        "QQQ": "QQQ",
    }

    # 與台股加權共用同一個 DataLoader
    # api 已在上方建立；若台股區塊建立失敗，這裡重新建立
    try:
        api
    except NameError:
        api = DataLoader()

    us_start_date = (
        datetime.now(timezone(timedelta(hours=8)))
        - timedelta(days=10)
    ).strftime("%Y-%m-%d")

    for name, symbol in symbols.items():
        try:
            df = api.us_stock_price(
                stock_id=symbol,
                start_date=us_start_date,
            )

            if df is None or df.empty or len(df) < 2:
                print(
                    f"{symbol} FinMind 資料不足"
                )
                continue

            # FinMind USStockPrice 欄位為 Close
            date_column = next((c for c in ("date", "Date") if c in df.columns), None)
            if date_column:
                df = df.sort_values(date_column)
            df = df.dropna(subset=["Close"])
            close_data = df["Close"]

            if len(close_data) < 2:
                print(
                    f"{symbol} FinMind 收盤資料不足"
                )
                continue

            latest_close = float(
                close_data.iloc[-1]
            )

            previous_close = float(
                close_data.iloc[-2]
            )

            if not isfinite(latest_close) or not isfinite(previous_close) or previous_close <= 0:
                continue

            change_percent = round(
                (
                    (
                        latest_close
                        - previous_close
                    )
                    / previous_close
                ) * 100,
                2,
            )

            direction = (
                "rise"
                if change_percent >= 0
                else "fall"
            )

            market_data.append(
                {
                    "name": name,
                    "price": format(
                        round(
                            latest_close,
                            2,
                        ),
                        ",",
                    ),
                    "change": change_percent,
                    "direction": direction,
                    "date": _market_date(df.iloc[-1][date_column]) if date_column else None,
                }
            )

        except Exception as e:
            print(
                f"{symbol} FinMind 錯誤：{e}"
            )

    return market_data


# ============================================================
# TWSE 官方盤後類股強弱
# ============================================================

import json
import urllib.parse
import urllib.request
from pathlib import Path


SECTOR_CACHE_FILE = (
    Path(__file__).resolve().parent
    / "data"
    / "sector_strength.json"
)

# Dashboard 要呈現的 TWSE 產業類指數。
# 使用名稱比對，避免把市值型、主題型、報酬型指數混進排行榜。
TWSE_SECTOR_NAMES = {
    "水泥類指數": "水泥",
    "食品類指數": "食品",
    "塑膠類指數": "塑膠",
    "紡織纖維類指數": "紡織纖維",
    "電機機械類指數": "電機機械",
    "電器電纜類指數": "電器電纜",
    "化學生技醫療類指數": "化學生技醫療",
    "化學類指數": "化學",
    "生技醫療類指數": "生技醫療",
    "玻璃陶瓷類指數": "玻璃陶瓷",
    "造紙類指數": "造紙",
    "鋼鐵類指數": "鋼鐵",
    "橡膠類指數": "橡膠",
    "汽車類指數": "汽車",
    "電子類指數": "電子",
    "半導體類指數": "半導體",
    "電腦及週邊設備類指數": "電腦週邊",
    "光電類指數": "光電",
    "通信網路類指數": "通信網路",
    "電子零組件類指數": "電子零組件",
    "電子通路類指數": "電子通路",
    "資訊服務類指數": "資訊服務",
    "其他電子類指數": "其他電子",
    "建材營造類指數": "建材營造",
    "航運類指數": "航運",
    "觀光餐旅類指數": "觀光餐旅",
    "金融保險類指數": "金融保險",
    "貿易百貨類指數": "貿易百貨",
    "油電燃氣類指數": "油電燃氣",
    "其他類指數": "其他",
}


def _read_sector_cache():
    try:
        if not SECTOR_CACHE_FILE.exists():
            return None

        with SECTOR_CACHE_FILE.open(
            "r",
            encoding="utf-8",
        ) as file:
            data = json.load(file)

        if not isinstance(data, dict):
            return None

        return data

    except Exception as e:
        print(f"[WARN] 類股快取讀取失敗：{e}")
        return None


def _save_sector_cache(data: dict):
    try:
        SECTOR_CACHE_FILE.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        temp_file = SECTOR_CACHE_FILE.with_suffix(".tmp")

        with temp_file.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                data,
                file,
                ensure_ascii=False,
                indent=2,
            )

        temp_file.replace(SECTOR_CACHE_FILE)

    except Exception as e:
        print(f"[WARN] 類股快取寫入失敗：{e}")


def _parse_number(value):
    if value is None:
        return None

    text = str(value).strip()

    if not text or text in {"--", "---", "N/A"}:
        return None

    text = (
        text.replace(",", "")
        .replace("%", "")
        .replace("＋", "+")
        .replace("－", "-")
    )

    try:
        number = float(text)
        return number if isfinite(number) else None
    except ValueError:
        return None


def _fetch_twse_sector_data(query_date: datetime):
    """
    從 TWSE MI_INDEX 官方盤後報表取得類股指數。

    TWSE JSON 格式偶爾會調整 table 順序，因此不依賴固定索引；
    直接掃描所有 tables，找出名稱符合產業類指數的資料列。
    """

    date_text = query_date.strftime("%Y%m%d")

    params = urllib.parse.urlencode({
        "date": date_text,
        "type": "ALLBUT0999",
        "response": "json",
    })

    url = (
        "https://www.twse.com.tw/rwd/zh/"
        "afterTrading/MI_INDEX?"
        + params
    )

    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": (
                "Mozilla/5.0 "
                "(Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 "
                "Chrome/120 Safari/537.36"
            ),
            "Accept": "application/json,text/plain,*/*",
        },
    )

    with urllib.request.urlopen(
        request,
        timeout=8,
    ) as response:
        payload = json.loads(
            response.read().decode("utf-8")
        )

    if payload.get("stat") != "OK":
        return []

    rows = []

    for table in payload.get("tables", []):
        fields = table.get("fields") or []
        data_rows = table.get("data") or []

        # 尋找「指數」與「漲跌百分比」欄位。
        name_index = None
        percent_index = None

        for index, field in enumerate(fields):
            field_text = str(field)

            if (
                name_index is None
                and "指數" in field_text
                and "收盤" not in field_text
            ):
                name_index = index

            if "漲跌百分比" in field_text:
                percent_index = index

        if name_index is None or percent_index is None:
            continue

        for row in data_rows:
            if (
                len(row) <= name_index
                or len(row) <= percent_index
            ):
                continue

            raw_name = str(row[name_index]).strip()

            if raw_name not in TWSE_SECTOR_NAMES:
                continue

            change_percent = _parse_number(
                row[percent_index]
            )

            if change_percent is None:
                continue

            rows.append({
                "name": TWSE_SECTOR_NAMES[raw_name],
                "full_name": raw_name,
                "change_percent": round(
                    change_percent,
                    2,
                ),
                "date": query_date.strftime(
                    "%Y-%m-%d"
                ),
            })

    return rows


def get_sector_strength(top_n: int = 5) -> dict:
    """
    取得 TWSE 最新可用交易日的產業類股強弱。

    先嘗試今天，再往前尋找最多 10 個日曆日，
    因此週末、國定假日也能自動找到最近交易日。

    成功後寫入 data/sector_strength.json。
    若 TWSE 暫時無法連線，會退回最後一次成功快取。
    """

    today = datetime.now(timezone(timedelta(hours=8)))

    # 如果今天已經成功抓過，就直接使用快取。
    cached = _read_sector_cache()

    if (
        cached
        and cached.get("checked_on")
        == today.strftime("%Y-%m-%d")
        and cached.get("all_sectors")
        and (cached.get("date") == today.date().isoformat()
             or today.hour < 14
             or _recently_checked(cached, today))
    ):
        return _sector_response(cached, top_n)

    last_error = None

    for days_back in range(0, 11):
        query_date = today - timedelta(
            days=days_back
        )

        try:
            rows = _fetch_twse_sector_data(
                query_date
            )

            if not rows:
                continue

            strong = sorted(
                rows,
                key=lambda item: item[
                    "change_percent"
                ],
                reverse=True,
            )[:top_n]

            weak = sorted(
                rows,
                key=lambda item: item[
                    "change_percent"
                ],
            )[:top_n]

            result = {
                "date": query_date.strftime(
                    "%Y-%m-%d"
                ),
                "checked_on": today.strftime(
                    "%Y-%m-%d"
                ),
                "source": "TWSE",
                "strong": strong,
                "weak": weak,
                "available_count": len(rows),
                "all_sectors": rows,
                "checked_at": today.isoformat(),
                "cached": False,
            }

            _save_sector_cache(result)

            return _sector_response(result, top_n)

        except Exception as e:
            last_error = str(e)
            print(
                "[WARN] TWSE 類股資料 "
                f"{query_date:%Y-%m-%d} "
                f"取得失敗：{e}"
            )
            # 網路或格式出錯時不連續重試 11 次，保留原快取。
            break

    # TWSE 暫時失敗時，保留最後一次成功結果。
    if (
        cached
        and cached.get("strong")
        and cached.get("weak")
    ):
        cached["cached"] = True
        cached["warning"] = (
            "TWSE 暫時無法更新，"
            "目前顯示最後一次成功資料"
        )
        return _sector_response(cached, top_n)

    return {
        "date": None,
        "checked_on": today.strftime(
            "%Y-%m-%d"
        ),
        "source": "TWSE",
        "strong": [],
        "weak": [],
        "available_count": 0,
        "all_sectors": [],
        "cached": False,
        "error": (
            last_error
            or "目前無法取得 TWSE 類股資料"
        ),
    }


def _recently_checked(cached, now, minutes=30):
    try:
        age = now - datetime.fromisoformat(cached["checked_at"])
        return timedelta(0) <= age < timedelta(minutes=minutes)
    except (KeyError, TypeError, ValueError):
        return False


def _sector_response(data, top_n):
    result = dict(data)
    rows = result.get("all_sectors")
    if rows:
        ordered = sorted(rows, key=lambda item: item["change_percent"])
        result["strong"] = list(reversed(ordered))[:top_n]
        result["weak"] = ordered[:top_n]
    return result
