"""非商業個人 Dashboard 的財經 RSS 標題與原文連結。無 LLM 呼叫。"""

import threading
import time
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import urlsplit

TAIPEI = timezone(timedelta(hours=8))
FEEDS = (
    ("Yahoo股市 RSS", "https://tw.stock.yahoo.com/rss?category=tw-market"),
    ("中央通訊社", "https://feeds.feedburner.com/rsscna/finance"),
)
CACHE_SECONDS = 600
RETRY_SECONDS = 60
MAX_BYTES = 2 * 1024 * 1024

_lock = threading.Lock()
_cache = None
_next_fetch = 0.0
_last_failure = False


def _text(item, name):
    for child in item:
        if child.tag.rsplit("}", 1)[-1] == name:
            return "".join(child.itertext()).strip()
    return ""


def _link(item):
    for child in item:
        if child.tag.rsplit("}", 1)[-1] != "link":
            continue
        if child.get("rel", "alternate") not in ("alternate", ""):
            continue
        link = (child.get("href") or child.text or "").strip()
        try:
            parts = urlsplit(link)
            if parts.scheme in ("https", "http") and parts.hostname and not parts.username:
                return link
        except ValueError:
            continue
    return ""


def _published(raw):
    if not raw:
        return None
    try:
        value = parsedate_to_datetime(raw)
    except (ValueError, TypeError, OverflowError):
        try:
            value = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except (ValueError, TypeError, OverflowError):
            return None
    # 沒有時區就不猜測，避免顯示不正確的台灣時間。
    if value.tzinfo is None:
        return None
    return value.astimezone(TAIPEI).isoformat(timespec="seconds")


def parse_feed(body, source):
    if b"<!DOCTYPE" in body.upper() or b"<!ENTITY" in body.upper():
        raise ValueError("不接受含 DTD/ENTITY 的 RSS")
    root = ET.fromstring(body)
    items = []
    seen = set()
    for item in root.iter():
        if item.tag.rsplit("}", 1)[-1] not in ("item", "entry"):
            continue
        title = _text(item, "title")
        url = _link(item)
        if not title or not url or url in seen:
            continue
        seen.add(url)
        published = _published(
            _text(item, "pubDate") or _text(item, "published")
            or _text(item, "updated") or _text(item, "date")
        )
        items.append({
            "title": title,
            "url": url,
            "published_at": published,
            "source": source,
        })

    # 已知日期由新到舊，沒有日期的資料放在最後。
    items.sort(key=lambda item: item["published_at"] or "", reverse=True)
    return items[:10]


def _fetch_feed(url, source):
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0", "Accept": "application/rss+xml, application/xml, text/xml, */*"},
    )
    with urllib.request.urlopen(request, timeout=8) as response:
        body = response.read(MAX_BYTES + 1)
    if len(body) > MAX_BYTES:
        raise ValueError("RSS 檔案過大")
    return parse_feed(body, source)


def _response(data, cached, stale=False):
    return {**data, "cached": cached, "stale": stale}


def get_market_news():
    """優先台股動態，失敗才讀中央社產經；快取 10 分鐘，失敗不捏造新聞。"""
    global _cache, _next_fetch, _last_failure
    with _lock:
        now = time.monotonic()
        if now < _next_fetch:
            if _cache is not None:
                return _response(_cache, True, _last_failure)
            return {"items": [], "source": None, "fetched_at": None,
                    "cached": False, "stale": False, "error": "目前無法取得財經新聞，請稍後再試。"}

        for source, url in FEEDS:
            try:
                items = _fetch_feed(url, source)
                if not items:
                    raise ValueError("RSS 沒有可顯示的新聞")
                _cache = {
                    "items": items,
                    "source": source,
                    "fetched_at": datetime.now(TAIPEI).isoformat(timespec="seconds"),
                }
                _last_failure = False
                _next_fetch = time.monotonic() + CACHE_SECONDS
                return _response(_cache, False)
            except Exception as exc:
                print(f"[NEWS WARN] {source}：{exc}")

        _last_failure = True
        _next_fetch = time.monotonic() + RETRY_SECONDS
        if _cache is not None:
            return _response(_cache, True, True)
        return {"items": [], "source": None, "fetched_at": None,
                "cached": False, "stale": False, "error": "目前無法取得財經新聞，請稍後再試。"}
