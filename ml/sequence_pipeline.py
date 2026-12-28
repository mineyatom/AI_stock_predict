"""Read an existing V12 audit, then make contiguous, chronological sequences."""
from dataclasses import dataclass
from pathlib import Path
import sqlite3
import numpy as np
import pandas as pd
from .model_factory import FEATURES

@dataclass
class TrialData:
    X: pd.DataFrame
    y: np.ndarray
    latest: pd.DataFrame
    seq_train: np.ndarray
    seq_latest: np.ndarray
    feature_date: pd.Timestamp
    decision_at: pd.Timestamp
    last_label_known_at: pd.Timestamp
    close: float

def read_audit(path, stock):
    with sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True) as conn:
        meta = pd.read_sql_query("SELECT * FROM metadata", conn)
        if len(meta) != 1 or meta.iloc[0].schema_version != "V12.0-audit-1" or str(meta.iloc[0].stock) != stock:
            raise ValueError("Audit schema or stock mismatch.")
        frame = pd.read_sql_query("SELECT * FROM audited_features ORDER BY date", conn)
    return frame

def prepare_trial(frame, window=30, minimum=60, end_index=None):
    if window < 2 or minimum < 60:
        raise ValueError("window >= 2 and minimum >= 60 required.")
    b = frame.reset_index(drop=True).copy()
    for col in ("date", "target_date"):
        b[col] = pd.to_datetime(b[col], errors="raise")
    for col in ("decision_at", "target_known_at"):
        b[col] = pd.to_datetime(b[col], utc=True, errors="raise")
    if (b.empty or b.date.isna().any() or b.date.duplicated().any()
            or not b.date.is_monotonic_increasing or b.decision_at.isna().any()
            or b.decision_at.duplicated().any() or not b.decision_at.is_monotonic_increasing):
        raise ValueError("Invalid audit dates.")
    valid_target = b.target_date.notna()
    if not b.loc[valid_target, "target_date"].eq(b.date.shift(-1).loc[valid_target]).all():
        raise ValueError("Target date must be the next audited market row.")
    known = b.target_known_at.notna()
    if not b.loc[known, "target_known_at"].eq(b.decision_at.shift(-1).loc[known]).all():
        raise ValueError("Target known time must equal next market row decision time.")
    for symbol in ("NVDA", "SOX", "QQQ"):
        available = pd.to_datetime(b[f"{symbol}_available_at"], utc=True, errors="raise")
        if (available.notna() & (available > b.decision_at)).any():
            raise ValueError(f"Future {symbol} input in audit.")
    ix = len(b)-1 if end_index is None else int(end_index)
    if not window-1 <= ix < len(b):
        raise ValueError("Insufficient rows for requested endpoint.")
    b = b.iloc[:ix+1].copy()
    values = b[list(FEATURES)].apply(pd.to_numeric, errors="coerce")
    arr = values.to_numpy(dtype=np.float64)
    close = pd.to_numeric(b.Close, errors="coerce").to_numpy(dtype=float)
    labels = pd.to_numeric(b.Target, errors="coerce")
    finite = np.isfinite(arr).all(axis=1) & np.isfinite(close) & (close > 0)
    finite &= pd.to_numeric(b.features_ok, errors="raise").eq(1).to_numpy()
    cutoff = b.decision_at.iloc[-1]
    # No skipping missing days: every window covers consecutive audited market rows.
    valid_windows = np.convolve(finite.astype(int), np.ones(window, dtype=int), mode="valid") == window
    if not valid_windows[-1]:
        raise ValueError("Latest sequence incomplete; no fallback to an older date.")
    label_ok = (labels.isin([0, 1]) & b.target_known_at.notna() &
                (b.target_known_at <= cutoff) & (b.date < b.date.iloc[-1]) &
                pd.to_numeric(b.label_ok, errors="raise").eq(1) &
                pd.to_numeric(b.eligible, errors="raise").eq(1)).to_numpy()
    ends = np.flatnonzero(valid_windows) + window - 1
    ends = ends[label_ok[ends]]
    y = labels.iloc[ends].to_numpy(dtype=np.int64)
    if len(ends) < minimum or len(np.unique(y)) != 2:
        raise ValueError("Insufficient valid training sequences or single-class labels.")
    seq = np.stack([arr[i-window+1:i+1] for i in ends])
    latest = arr[-window:][None, :, :]
    return TrialData(values.iloc[ends].reset_index(drop=True), y,
                     values.iloc[[-1]], seq, latest, b.date.iloc[-1], cutoff,
                     b.target_known_at.iloc[ends].max(), float(close[-1]))
