"""JSON interface for manual predictions. No LLM calls or history writes."""
import logging
import math
import re
from datetime import datetime
from threading import Lock
from zoneinfo import ZoneInfo

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from predictor import predict_stock
from confidence_manager import get_confidence_level

router = APIRouter()
_manual_prediction_lock = Lock()
logger = logging.getLogger(__name__)


class PredictionRequest(BaseModel):
    stock_id: str


def finite_number(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def text_list(value):
    # Existing model supplies feature names; do not fabricate values or weights.
    if not isinstance(value, (list, tuple)):
        return []
    return [entry.strip() for entry in value if isinstance(entry, str) and entry.strip()]


def normalize_result(raw, stock_id):
    if not isinstance(raw, dict):
        raise ValueError("unexpected predictor result")
    direction = raw.get("direction")
    confidence = finite_number(raw.get("confidence"))
    up = finite_number(raw.get("up_probability"))
    down = finite_number(raw.get("down_probability"))
    if (
        direction not in ("上漲", "下跌")
        or any(v is None or not 0 <= v <= 100 for v in (confidence, up, down))
        or abs(up + down - 100) > 0.2
        or abs(confidence - (up if direction == "上漲" else down)) > 0.2
    ):
        raise ValueError("invalid predictor probabilities/direction")

    price_range = raw.get("price_range")
    if not isinstance(price_range, str) or not price_range.strip():
        lower = finite_number(raw.get("lower_price"))
        upper = finite_number(raw.get("upper_price"))
        price_range = f"{lower:g} ~ {upper:g}" if lower is not None and upper is not None else None

    name = raw.get("stock_name")
    data_date = raw.get("data_date") or raw.get("latest_date")
    return {
        "stock_id": stock_id,
        "stock_name": str(name) if name is not None and str(name).strip() else stock_id,
        "direction": direction,
        "confidence": confidence,
        "confidence_level": str(get_confidence_level(confidence)),
        "up_probability": up,
        "down_probability": down,
        "latest_close": finite_number(raw.get("latest_close")),
        "price_range": price_range,
        "top_features": text_list(raw.get("top_features")),
        "positive_factors": text_list(raw.get("positive_factors")),
        "negative_factors": text_list(raw.get("negative_factors")),
        "data_date": str(data_date) if data_date is not None else None,
        "generated_at": datetime.now(ZoneInfo("Asia/Taipei")).isoformat(timespec="seconds"),
    }


@router.post("/api/predict")
def manual_prediction(body: PredictionRequest):
    stock_id = body.stock_id.strip().upper()
    stock_id = re.sub(r"\.(TW|TWO)$", "", stock_id)
    if not re.fullmatch(r"[0-9]{4,6}[A-Z]{0,2}", stock_id):
        raise HTTPException(422, detail="請輸入有效的台股代號，例如 2330 或 0050。")

    if not _manual_prediction_lock.acquire(blocking=False):
        raise HTTPException(429, detail="已有手動預測正在執行，請稍後再試。")

    try:
        try:
            raw = predict_stock(stock_id)
        except Exception as exc:
            # Avoid revealing API keys, paths or provider diagnostics in the web UI.
            logger.warning("Manual prediction failed for %s: %s", stock_id, type(exc).__name__)
            raise HTTPException(502, detail="預測失敗，請確認股票代號、FinMind 資料及模型是否正常。") from exc

        try:
            return normalize_result(raw, stock_id)
        except Exception as exc:
            logger.warning("Invalid prediction result for %s: %s", stock_id, type(exc).__name__)
            raise HTTPException(502, detail="模型未回傳有效的預測結果，請檢查後端。") from exc
    finally:
        _manual_prediction_lock.release()
