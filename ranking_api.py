"""Read-only model performance ranking from the existing prediction database."""
import logging
import math
import re
from collections import defaultdict
from datetime import date, datetime
from zoneinfo import ZoneInfo

from fastapi import APIRouter, HTTPException

router = APIRouter()
logger = logging.getLogger(__name__)
HIGH_CONFIDENCE = 70
MIN_RANK_SAMPLES = 10


def valid_date(value):
    try:
        return date.fromisoformat(str(value)[:10]).isoformat()
    except (ValueError, TypeError):
        return None


def finite_confidence(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) and 0 <= number <= 100 else None


def score(records):
    # Only rows with an explicit 正確/錯誤 verdict count.
    count = len(records)
    correct = sum(row["verdict"] == "正確" for row in records)
    return {
        "validated_count": count,
        "correct_count": correct,
        "accuracy": round(correct / count * 100, 2) if count else None,
    }


def build_ranking(rows):
    """rows: ordered records with stock_code/name, predict_date, confidence, is_correct."""
    grouped = defaultdict(list)
    skipped = 0
    for row in rows:
        code = re.sub(r"\.(TW|TWO)$", "", str(row.stock_code or "").strip().upper())
        day = valid_date(row.predict_date)
        if not code or not day:
            skipped += 1
            continue
        grouped[code].append({
            "date": day,
            "name": str(row.stock_name or "").strip(),
            "verdict": row.is_correct,
            "confidence": finite_confidence(row.confidence),
        })

    stocks = []
    all_validated = []
    all_high = []
    total = 0
    for code, records in grouped.items():
        # Stable sort retains DB id order for equal dates. Count stored records,
        # consistent with the existing history page; no silent database edits.
        records.sort(key=lambda row: row["date"])
        total += len(records)
        validated = [row for row in records if row["verdict"] in ("正確", "錯誤")]
        high = [row for row in validated if row["confidence"] is not None and row["confidence"] >= HIGH_CONFIDENCE]
        all_validated.extend(validated)
        all_high.extend(high)

        name = next((row["name"] for row in reversed(records) if row["name"]), code)
        stocks.append({
            "code": code,
            "name": name,
            "total_count": len(records),
            "pending_count": len(records) - len(validated),
            "overall": score(validated),
            "high_confidence": score(high),
            "recent": {str(n): score(validated[-n:]) for n in (10, 20, 30)},
            "latest_validated_date": validated[-1]["date"] if validated else None,
        })
    stocks.sort(key=lambda row: row["code"])
    return {
        "stocks": stocks,
        "summary": {
            "stock_count": len(stocks),
            "total_count": total,
            "pending_count": total - len(all_validated),
            "overall": score(all_validated),
            "high_confidence": score(all_high),
            "latest_validated_date": max((row["date"] for row in all_validated), default=None),
            "skipped_count": skipped,
        },
        "high_confidence_threshold": HIGH_CONFIDENCE,
        "min_rank_samples": MIN_RANK_SAMPLES,
        "generated_at": datetime.now(ZoneInfo("Asia/Taipei")).isoformat(timespec="seconds"),
    }


@router.get("/api/ranking")
def ranking_api():
    """Reuse the same DB model/session as the existing historical repository."""
    db = None
    try:
        from database import SessionLocal
        from models import Prediction

        db = SessionLocal()
        # Select only fields used in the ranking; no LLM summary or large payload.
        records = db.query(
            Prediction.stock_code,
            Prediction.stock_name,
            Prediction.predict_date,
            Prediction.confidence,
            Prediction.is_correct,
        ).order_by(Prediction.predict_date.asc(), Prediction.id.asc()).all()
        return build_ranking(records)
    except Exception as exc:
        logger.warning("Ranking query failed: %s", type(exc).__name__)
        raise HTTPException(503, detail="歷史預測資料暫時無法讀取，請檢查資料庫。") from exc
    finally:
        if db is not None:
            db.close()
