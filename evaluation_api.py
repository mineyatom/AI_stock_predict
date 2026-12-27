"""Read-only model performance diagnostics from existing SQLite prediction records."""
from collections import defaultdict
from datetime import date, datetime, timedelta
import logging
import math
from zoneinfo import ZoneInfo

from fastapi import APIRouter, HTTPException

router = APIRouter()
logger = logging.getLogger(__name__)
MIN_MONITOR_SAMPLES = 10
BINARY = ("上漲", "下跌")


def parse_date(value):
    try:
        return date.fromisoformat(str(value)[:10])
    except (ValueError, TypeError):
        return None


def confidence_number(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        v = float(value)
    except (ValueError, TypeError, OverflowError):
        return None
    return v if math.isfinite(v) and 0 <= v <= 100 else None


def percentage(num, den):
    return round(num / den * 100, 2) if den else None


def score(records):
    n = len(records)
    correct = sum(r["correct"] for r in records)
    return {"total": n, "correct": correct, "accuracy": percentage(correct, n)}


def build_evaluation(rows, now=None):
    now = now or datetime.now(ZoneInfo("Asia/Taipei"))
    today = now.date()
    total = 0
    verified = []
    for row in rows:
        total += 1
        verdict = row.is_correct
        if verdict not in ("正確", "錯誤"):
            continue
        verified.append({
            "date": parse_date(row.predict_date),
            "correct": verdict == "正確",
            "prediction": row.prediction_text,
            "actual": row.actual_change,
            "confidence": confidence_number(row.confidence),
        })

    overall = score(verified)
    # Overall accuracy keeps the existing recorded-verdict definition, including
    # flat outcomes. Binary-only metrics exclude flat/unknown directions.
    binary = [r for r in verified if r["prediction"] in BINARY and r["actual"] in BINARY]
    tp = sum(r["prediction"] == "上漲" and r["actual"] == "上漲" for r in binary)
    tn = sum(r["prediction"] == "下跌" and r["actual"] == "下跌" for r in binary)
    fp = sum(r["prediction"] == "上漲" and r["actual"] == "下跌" for r in binary)
    fn = sum(r["prediction"] == "下跌" and r["actual"] == "上漲" for r in binary)
    flat = sum(r["actual"] == "持平" for r in verified)
    inconsistent = sum((r["actual"] == r["prediction"]) != r["correct"] for r in binary)
    metrics = {
        "accuracy": overall["accuracy"],
        "binary_accuracy": percentage(tp + tn, len(binary)),
        "precision": percentage(tp, tp + fp),
        "recall": percentage(tp, tp + fn),
        "f1": percentage(2 * tp, 2 * tp + fp + fn),
        "binary_count": len(binary),
        "flat_count": flat,
        "binary_excluded_count": len(verified) - len(binary),
        "inconsistent_verdict_count": inconsistent,
        "matrix": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
    }

    bins = []
    for lo, hi in [(0, 50), (50, 60), (60, 70), (70, 80), (80, 90), (90, 100)]:
        group = [
            r for r in verified if r["confidence"] is not None
            and r["confidence"] >= lo and (r["confidence"] < hi or hi == 100 and r["confidence"] == 100)
        ]
        if lo == 0 and not group:
            continue
        bins.append({
            "label": "<50%" if lo == 0 else f"{lo}–{hi}%" if hi == 100 else f"{lo}–<{hi}%",
            "lower": lo,
            "upper": hi,
            **score(group),
            "mean_confidence": round(sum(r["confidence"] for r in group) / len(group), 2) if group else None,
        })

    dated = [r for r in verified if r["date"] is not None and r["date"] <= today]
    recent7 = score([r for r in dated if r["date"] >= today - timedelta(days=6)])
    recent30 = score([r for r in dated if r["date"] >= today - timedelta(days=29)])
    # Reuse the archived health-score formula. Do not produce a score if
    # observations are absent/too few; this is not a standardized ML metric.
    enough = recent7["total"] >= MIN_MONITOR_SAMPLES and recent30["total"] >= MIN_MONITOR_SAMPLES
    if enough:
        health = round(
            recent7["accuracy"] * .4 + recent30["accuracy"] * .3 + overall["accuracy"] * .2
            + min(overall["total"], 500) / 500 * 100 * .1, 1
        )
        health_status = "良好" if health >= 80 else "觀察" if health >= 60 else "建議檢查模型"
        health_level = "normal" if health >= 80 else "warning" if health >= 60 else "critical"
        trend = round(recent7["accuracy"] - recent30["accuracy"], 2)
        trend_status = (
            "明顯改善" if trend >= 5 else "略為改善" if trend >= 1 else
            "維持穩定" if trend > -1 else "略為下降" if trend > -5 else "明顯下降"
        )
        drift = round(recent7["accuracy"] - overall["accuracy"], 2)
        drift_level = "normal" if abs(drift) < 3 else "warning" if abs(drift) < 8 else "critical"
        drift_status = {"normal":"差距較小", "warning":"差距警示", "critical":"差距較大"}[drift_level]
    else:
        health = trend = drift = None
        health_status = trend_status = drift_status = "近期樣本不足"
        health_level = drift_level = "unknown"

    daily = defaultdict(list)
    for r in dated:
        if r["date"] >= today - timedelta(days=29):
            daily[r["date"]].append(r)
    # No fabricated zero for dates without validated data.
    series = [
        {"date": day.isoformat(), **score(group)}
        for day, group in sorted(daily.items())
    ]

    return {
        "generated_at": now.isoformat(timespec="seconds"),
        "as_of": today.isoformat(),
        "total_count": total,
        "pending_count": total - len(verified),
        "overall": overall,
        "metrics": metrics,
        "confidence_bins": bins,
        "missing_confidence_count": sum(r["confidence"] is None for r in verified),
        "invalid_or_future_date_count": len(verified) - len(dated),
        "latest_validated_date": max((r["date"] for r in dated), default=None).isoformat() if dated else None,
        "recent7": recent7,
        "recent30": recent30,
        "minimum_monitor_samples": MIN_MONITOR_SAMPLES,
        "health": {"score": health, "status": health_status, "level": health_level},
        "trend": {"difference": trend, "status": trend_status},
        "drift": {"difference": drift, "status": drift_status, "level": drift_level},
        "daily": series,
    }


@router.get("/api/evaluation")
def evaluation_api():
    db = None
    try:
        from database import SessionLocal
        from models import Prediction
        db = SessionLocal()
        rows = db.query(
            Prediction.predict_date, Prediction.prediction_text,
            Prediction.actual_change, Prediction.is_correct, Prediction.confidence,
        ).all()
        return build_evaluation(rows)
    except Exception as exc:
        logger.warning("Evaluation query failed: %s", type(exc).__name__)
        raise HTTPException(503, detail="模型評估資料暫時無法讀取，請檢查資料庫。") from exc
    finally:
        if db is not None:
            db.close()
