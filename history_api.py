"""Read-only history list and saved-analysis detail from SQLite; no CSV."""
from datetime import date
import logging
import math
import re
from typing import Literal

from fastapi import APIRouter, HTTPException, Query

router = APIRouter()
logger = logging.getLogger(__name__)


def clean_code(value):
    return re.sub(r"\.(TW|TWO)$", "", str(value or "").strip().upper())


def text(value):
    return str(value).strip() if value is not None else ""


def number(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        n = float(value)
    except (ValueError, TypeError, OverflowError):
        return None
    return n if math.isfinite(n) else None


def parse_date(value):
    try:
        return date.fromisoformat(str(value)[:10])
    except (ValueError, TypeError):
        return None


def row_status(verdict):
    return "correct" if verdict == "正確" else "incorrect" if verdict == "錯誤" else "pending"


def normalize(row):
    day = parse_date(row.predict_date)
    confidence = number(row.confidence)
    if confidence is not None and not 0 <= confidence <= 100:
        confidence = None
    return {
        "id": int(row.id),
        "date": day.isoformat() if day else None,
        "code": clean_code(row.stock_code),
        "name": text(row.stock_name),
        "direction": text(row.prediction_text),
        "confidence": confidence,
        "up_probability": number(row.up_probability),
        "down_probability": number(row.down_probability),
        "reference_price": number(row.predict_close),
        "lower_price": number(row.lower_price),
        "upper_price": number(row.upper_price),
        "actual_close": number(row.actual_close),
        "actual_direction": text(row.actual_change),
        "verdict": text(row.is_correct),
        "status": row_status(row.is_correct),
    }


def make_history(rows, *, query="", stock="", start_date=None, end_date=None, status="all", min_confidence=None, page=1, page_size=20):
    # Metadata only; the AI text is loaded separately on demand.
    # SQLite dataset is currently small; filter/paginate on the backend.
    query = query.strip().casefold()
    exact = clean_code(stock)
    matches = []
    for raw in rows:
        row = normalize(raw)
        day = parse_date(row["date"])
        if exact and row["code"] != exact:
            continue
        if query and query not in (row["code"] + " " + text(raw.stock_code) + " " + row["name"]).casefold():
            continue
        if start_date and (day is None or day < start_date):
            continue
        if end_date and (day is None or day > end_date):
            continue
        if status != "all" and row["status"] != status:
            continue
        if min_confidence is not None and (row["confidence"] is None or row["confidence"] < min_confidence):
            continue
        matches.append(row)
    matches.sort(key=lambda r: (r["date"] or "", r["id"]), reverse=True)
    total = len(matches)
    correct = sum(r["status"] == "correct" for r in matches)
    incorrect = sum(r["status"] == "incorrect" for r in matches)
    validated = correct + incorrect
    total_pages = max(1, (total + page_size - 1) // page_size)
    current_page = min(page, total_pages)
    offset = (current_page - 1) * page_size
    return {
        "items": matches[offset:offset + page_size],
        "page": current_page,
        "page_size": page_size,
        "total_pages": total_pages,
        "total": total,
        "correct_count": correct,
        "incorrect_count": incorrect,
        "pending_count": total - validated,
        "accuracy": round(correct / validated * 100, 2) if validated else None,
    }


@router.get("/api/history")
def history_api(
    q: str = Query("", max_length=100),
    stock: str = Query("", max_length=20),
    start_date: date | None = None,
    end_date: date | None = None,
    status: Literal["all", "correct", "incorrect", "pending"] = "all",
    min_confidence: float | None = Query(None, ge=0, le=100),
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
):
    if start_date and end_date and start_date > end_date:
        raise HTTPException(422, detail="開始日期不能晚於結束日期。")
    db = None
    try:
        from database import SessionLocal
        from models import Prediction
        db = SessionLocal()
        records = db.query(
            Prediction.id, Prediction.predict_date, Prediction.stock_code, Prediction.stock_name,
            Prediction.prediction_text, Prediction.confidence, Prediction.up_probability,
            Prediction.down_probability, Prediction.predict_close, Prediction.lower_price,
            Prediction.upper_price, Prediction.actual_close, Prediction.actual_change, Prediction.is_correct,
        ).all()
        return make_history(
            records, query=q, stock=stock, start_date=start_date, end_date=end_date,
            status=status, min_confidence=min_confidence, page=page, page_size=page_size,
        )
    except Exception as exc:
        logger.warning("History query failed: %s", type(exc).__name__)
        raise HTTPException(503, detail="歷史預測資料暫時無法讀取，請檢查資料庫。") from exc
    finally:
        if db is not None:
            db.close()


@router.get("/api/history/{prediction_id}")
def history_detail(prediction_id: int):
    db = None
    try:
        from database import SessionLocal
        from models import Prediction
        db = SessionLocal()
        row = db.query(Prediction.id, Prediction.ai_summary).filter(Prediction.id == prediction_id).first()
        if row is None:
            raise HTTPException(404, detail="找不到此筆歷史預測紀錄。")
        return {"id": int(row.id), "ai_summary": text(row.ai_summary) or None}
    except HTTPException:
        raise
    except Exception as exc:
        logger.warning("History detail query failed: %s", type(exc).__name__)
        raise HTTPException(503, detail="歷史 AI 分析暫時無法讀取。") from exc
    finally:
        if db is not None:
            db.close()
