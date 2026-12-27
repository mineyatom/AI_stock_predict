import json
from pathlib import Path
from threading import Lock

from market_summary_builder import build_market_summary_prompt
from ollama_analyzer import call_ollama


CACHE_FILE = Path(__file__).resolve().parent / "data" / "daily_market_summaries.json"
_CACHE_LOCK = Lock()


def _load_summary_cache() -> dict:
    if not CACHE_FILE.exists():
        return {}

    try:
        with CACHE_FILE.open("r", encoding="utf-8") as file:
            data = json.load(file)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[WARN] AI 市場摘要快取讀取失敗：{exc}")
        return {}


def _save_summary_cache(cache: dict) -> None:
    CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    temp_file = CACHE_FILE.with_suffix(".tmp")

    with temp_file.open("w", encoding="utf-8") as file:
        json.dump(cache, file, ensure_ascii=False, indent=2)

    temp_file.replace(CACHE_FILE)


def generate_market_summary(
    market_data: dict,
    prediction_summary: dict,
    prediction_date: str,
) -> str:
    """
    同一個預測日期只成功生成一次 AI 市場摘要。
    Dashboard 後續重整直接讀取 JSON，不再呼叫 LLM。
    """

    if not prediction_date:
        raise ValueError("缺少 prediction_date，取消產生 AI 市場摘要。")

    total_stocks = int(prediction_summary.get("total_stocks", 0) or 0)

    if total_stocks <= 0:
        raise ValueError(
            f"{prediction_date} 沒有預測資料，取消產生 AI 市場摘要。"
        )

    with _CACHE_LOCK:
        cache = _load_summary_cache()
        cached_item = cache.get(prediction_date)

        if isinstance(cached_item, dict):
            cached_summary = str(
                cached_item.get("market_summary", "")
            ).strip()
            if cached_summary:
                print(f"[INFO] 使用已保存 AI 市場摘要：{prediction_date}")
                return cached_summary

        elif isinstance(cached_item, str) and cached_item.strip():
            print(f"[INFO] 使用已保存 AI 市場摘要：{prediction_date}")
            return cached_item.strip()

        prompt = build_market_summary_prompt(
            market_data,
            prediction_summary,
        )

        summary = call_ollama(prompt).strip()

        if not summary:
            raise RuntimeError("AI 市場摘要回傳空內容。")

        # llm_client 發生 API 錯誤時的 fallback 不永久保存，
        # 讓下一次請求仍有機會重新嘗試。
        fallback_messages = {
            "AI模型摘要暫時無法產生。\n模型預測結果仍以機器學習模型輸出為準。",
            "AI 市場分析暫時無法產生。",
        }

        if summary in fallback_messages:
            return summary

        cache[prediction_date] = {
            "prediction_date": prediction_date,
            "market_summary": summary,
        }
        _save_summary_cache(cache)

        print(f"[INFO] AI 市場摘要已生成並保存：{prediction_date}")
        return summary
