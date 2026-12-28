"""Unified ML/DL benchmark: audited data, common chronological folds, SQLite.
Run from the project root: python -m experiments.benchmark.
Does not import the legacy model_trial/benchmark scripts or modify production.
"""
import argparse
import json
import sqlite3
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, brier_score_loss, log_loss, confusion_matrix)
from ml.model_factory import FEATURES, MODEL_NAMES, predict_one
from ml.sequence_pipeline import read_audit, prepare_trial

DL_NAMES = ("lstm", "gru", "tcn")

US = {"NVDA": "NVDA", "SOX": "^SOX", "QQQ": "QQQ"}
INST = ["Foreign_Investor", "Investment_Trust", "Dealer_self", "Dealer_Hedging"]
TW = "Asia/Taipei"
NY = "America/New_York"
SCHEMA_VERSION = "V12.0-audit-1"
START = "2024-01-01"


def localized_at(dates, zone, hour):
    # 先建立本地牆鐘時間再轉 UTC，避免夏令時間轉換日的偏移。
    return (pd.to_datetime(dates).dt.normalize() + pd.Timedelta(hours=hour)).dt.tz_localize(zone).dt.tz_convert("UTC")


def dates_only(raw, name):
    if raw.empty or "date" not in raw:
        raise ValueError(f"{name} 資料為空或缺少 date")
    out = raw.copy()
    out["date"] = pd.to_datetime(out["date"], errors="raise").dt.normalize()
    if out.date.isna().any():
        raise ValueError(f"{name} 日期缺失")
    return out


def daily(raw, name):
    out = dates_only(raw, name).drop_duplicates()
    if out.date.duplicated().any():
        raise ValueError(f"{name} 有日期重複且內容不一致，停止而非任意保留")
    return out.sort_values("date").reset_index(drop=True)


def num(data):
    return pd.to_numeric(data, errors="coerce").replace([np.inf, -np.inf], np.nan)


def align_us(base, raw, name):
    # 日行情日期假設為美東交易日；16:00 NY + 2 小時發布緩衝。
    us = daily(raw, name)
    if "Close" not in us and "close" in us:
        us = us.rename(columns={"close": "Close"})
    us["Close"] = num(us["Close"]).where(lambda x: x > 0)
    us[f"{name}_Return"] = us.Close.pct_change(fill_method=None)
    us[f"{name}_source_date"] = us.date
    us[f"{name}_available_at"] = localized_at(us.date, NY, 16) + pd.Timedelta(hours=2)
    source = f"{name}_source_date"
    avail = f"{name}_available_at"
    overlap = int(base.date.isin(us.date[us[f"{name}_Return"].notna()]).sum())
    out = pd.merge_asof(base.sort_values("decision_at"),
                        us[[source, avail, f"{name}_Return"]].sort_values(avail),
                        left_on="decision_at", right_on=avail,
                        direction="backward", allow_exact_matches=True)
    # 休市時保留最近已完成的日報酬，但超過七日標示缺失。
    stale = (out.decision_at - out[avail]) > pd.Timedelta(days=7)
    out.loc[stale, f"{name}_Return"] = np.nan
    matched = out[avail].notna()
    if (out.loc[matched, avail] > out.loc[matched, "decision_at"]).any():
        raise AssertionError(f"{name} 有未到時資料")
    # 台北晚上 21:00 時，美東同名日期的完整收盤不應被使用。
    if (out.loc[matched, source] >= out.loc[matched, "date"]).any():
        raise AssertionError(f"{name} 有同日或未來美東交易日期")
    return out, {"legacy_same_date_match_count": overlap,
                 "aligned_count": int(out[f"{name}_Return"].notna().sum()),
                 "stale_count": int(stale.sum())}


def collect(stock):
    from FinMind.data import DataLoader
    api = DataLoader()
    print("[DATA] 下載個股、大盤、法人及三項美股行情（各一次）", flush=True)
    price = api.taiwan_stock_daily(stock_id=stock, start_date=START)
    market = api.taiwan_stock_daily(stock_id="TAIEX", start_date=START)
    inst = api.taiwan_stock_institutional_investors(stock_id=stock, start_date=START)
    us = {name: api.get_data(dataset="USStockPrice", data_id=symbol, start_date=START)
          for name, symbol in US.items()}
    return price, market, inst, us


def build_audited(price, market, inst, us, asof=None):
    import ta
    asof = pd.Timestamp.now(tz="UTC") if asof is None else pd.Timestamp(asof).tz_convert("UTC")
    p = daily(price, "個股").rename(columns={"open": "Open", "max": "High", "min": "Low",
                                            "close": "Close", "Trading_Volume": "Volume"})
    for key in ["Open", "High", "Low", "Close", "Volume"]:
        p[key] = num(p[key])
        p[key] = p[key].where(p[key] >= 0 if key == "Volume" else p[key] > 0)
    m = daily(market, "TAIEX")
    m["decision_at"] = localized_at(m.date, TW, 21)
    m = m[m.decision_at <= asof].copy()
    if m.empty:
        raise ValueError("沒有已到決策截點的大盤交易日期")
    p = p[localized_at(p.date, TW, 21) <= asof]
    if not p.date.isin(m.date).all():
        raise ValueError("個股存在大盤缺少的交易日，請檢查資料來源完整性")
    # 保留大盤每個交易日。個股缺行情的日期保持缺失，不跳過後當作隔日。
    m["market_close"] = num(m["close"]).where(lambda x: x > 0)
    m["Market_Return"] = m.market_close.pct_change(fill_method=None)
    m["Market_RSI"] = ta.momentum.RSIIndicator(m.market_close, 14).rsi()
    m["Market_Volatility"] = m.Market_Return.rolling(10).std()
    b = m[["date", "decision_at", "Market_Return", "Market_RSI", "Market_Volatility"]].merge(
        p[["date", "Open", "High", "Low", "Close", "Volume"]], on="date", how="left", validate="one_to_one")
    b = b.sort_values("date").reset_index(drop=True)
    b["target_date"] = b.date.shift(-1)
    b["target_known_at"] = b.decision_at.shift(-1)  # 保守假設下一交易日 21:00 已知台股收盤。
    b["Tomorrow_Close"] = b.Close.shift(-1)
    b["Target"] = np.where(b.Close.notna() & b.Tomorrow_Close.notna(),
                           (b.Tomorrow_Close > b.Close).astype(int), np.nan)
    b["Return"] = b.Close.pct_change(fill_method=None)
    for i in (1, 2, 3):
        b[f"Return_{i}"] = b.Return.shift(i)
    st = ta.momentum.StochasticOscillator(b.High, b.Low, b.Close, 14, 3)
    b["K"], b["D"] = st.stoch(), st.stoch_signal()
    b["Volume_MA5"] = b.Volume.rolling(5).mean()
    ii = dates_only(inst, "法人").drop_duplicates()
    if ii.duplicated(["date", "name"]).any():
        raise ValueError("法人資料同日同類別重複，請核對來源")
    ii["net"] = num(ii.buy) - num(ii.sell)
    pivot = ii.pivot(index="date", columns="name", values="net").reindex(columns=INST).reset_index()
    b = b.merge(pivot, on="date", how="left", validate="one_to_one")
    audit = {}
    for name in US:
        b, audit[name] = align_us(b, us[name], name)
    b[list(FEATURES)] = b[list(FEATURES)].replace([np.inf, -np.inf], np.nan)
    b["features_ok"] = b[list(FEATURES)].notna().all(axis=1) & b.Close.notna()
    b["label_ok"] = b.Target.notna() & b.target_known_at.notna() & (b.target_known_at <= asof)
    b["eligible"] = b.features_ok & b.label_ok
    audit.update({"asof": asof.isoformat(), "market_rows": len(b),
                  "missing_individual_close": int(b.Close.isna().sum()),
                  "feature_valid_rows": int(b.features_ok.sum()),
                  "label_valid_rows": int(b.label_ok.sum()),
                  "eligible_rows": int(b.eligible.sum()),
                  "missing_features": {c: int(b[c].isna().sum()) for c in FEATURES},
                  "first_eligible": str(b.loc[b.eligible, "date"].min()),
                  "last_eligible": str(b.loc[b.eligible, "date"].max())})
    return b, audit


def plan_folds(b, count, minimum, window):
    """Use the same most recent eligible dates as V12; reject incomplete folds."""
    b = b.reset_index(drop=True)
    dates = pd.to_datetime(b.date, errors="raise")
    if dates.isna().any() or dates.duplicated().any() or not dates.is_monotonic_increasing:
        raise ValueError("Invalid audit market dates.")
    eligible = pd.to_numeric(b.eligible, errors="raise").eq(1)
    ends = np.flatnonzero(eligible.to_numpy())[-count:]
    if len(ends) != count:
        raise ValueError(f"需 {count} 筆合格測試日期，僅有 {len(ends)} 筆")
    folds = []
    for ix in ends:
        data = prepare_trial(b, window=window, minimum=minimum, end_index=int(ix))
        row = b.iloc[ix]
        actual = float(row.Target)
        if actual not in (0, 1) or pd.isna(row.target_date):
            raise ValueError("Invalid test label.")
        # The held-out actual is used only for recording/evaluation, never as input.
        target_date = pd.Timestamp(row.target_date)
        target_known = pd.to_datetime(row.target_known_at, utc=True, errors="raise")
        if pd.isna(target_known) or target_known <= data.decision_at:
            raise ValueError("The test label must be unknown at its own decision.")
        folds.append((data, target_date, int(actual)))
    return folds


def run_benchmark(b, count, minimum, window, epochs, device, names):
    folds = plan_folds(b, count, minimum, window)
    rows = []
    for i, (data, target_date, actual) in enumerate(folds, 1):
        common = {
            "feature_date": str(data.feature_date.date()),
            "target_date": str(target_date.date()),
            "decision_at": data.decision_at.isoformat(),
            "last_training_target_known_at": data.last_label_known_at.isoformat(),
            "train_samples": len(data.y),
            "actual": actual,
        }
        for model in names:
            if model in DL_NAMES:
                from ml.deep_models import predict_deep
                pred = predict_deep(model, data.seq_train, data.y, data.seq_latest,
                                    epochs=epochs, device=device)
                used_device = pred["device"]
            else:
                pred = predict_one(model, data.X, data.y, data.latest)
                used_device = "cpu"
            rows.append({**common, "model": model,
                         "prediction": int(pred["direction"] == "上漲"),
                         "up_probability": pred["up_probability"]/100,
                         "elapsed_seconds": pred["elapsed_seconds"],
                         "device": used_device})
        # All baseline labels come from the same fold and no future labels.
        p = float(data.y.mean())
        for name, prediction, prob in (
            ("majority_baseline", int(p >= .5), p),
            ("always_non_up", 0, 0.0),
            ("always_up", 1, 1.0),
        ):
            rows.append({**common, "model": name, "prediction": prediction,
                         "up_probability": prob, "elapsed_seconds": 0., "device": "baseline"})
        print(f"[{i}/{len(folds)}] {common['feature_date']} | "
              f"train={len(data.y)} | models={len(names)}", flush=True)
    predictions = pd.DataFrame(rows)
    result = []
    for name, group in predictions.groupby("model", sort=False):
        y, p, prob = group.actual, group.prediction, group.up_probability
        tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
        result.append({
            "model": name, "samples": len(group), "accuracy": accuracy_score(y, p),
            "precision": precision_score(y, p, zero_division=0),
            "recall": recall_score(y, p, zero_division=0),
            "f1": f1_score(y, p, zero_division=0),
            "brier": brier_score_loss(y, prob),
            "log_loss": log_loss(y, prob, labels=[0, 1]),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
            "elapsed_seconds": group.elapsed_seconds.sum()
        })
    return predictions, pd.DataFrame(result)


def save_result(stock, b, audit, config, predictions=None, summary=None):
    directory = Path("benchmark_results")
    directory.mkdir(exist_ok=True)
    path = directory / f"benchmark_{stock}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.sqlite3"
    path.touch(exist_ok=False)
    with sqlite3.connect(path) as conn:
        pd.DataFrame([{"schema_version": SCHEMA_VERSION, "stock": stock,
                       "audit_json": json.dumps(audit, ensure_ascii=False),
                       "run_config_json": json.dumps(config, ensure_ascii=False)}]).to_sql(
                            "metadata", conn, index=False, if_exists="fail")
        b.to_sql("audited_features", conn, index=False, if_exists="fail")
        if predictions is not None:
            predictions.to_sql("predictions", conn, index=False, if_exists="fail")
            summary.to_sql("summary", conn, index=False, if_exists="fail")
    return path


def main():
    parser = argparse.ArgumentParser(description="Unified audited ML/DL Walk-Forward Benchmark")
    parser.add_argument("stock", nargs="?", default="2330")
    parser.add_argument("--from-audit", type=Path)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--test-days", type=int, default=60)
    parser.add_argument("--min-train", type=int, default=252)
    parser.add_argument("--window", type=int, default=30)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--model", choices=["all", "ml", "dl", *MODEL_NAMES, *DL_NAMES], default="all")
    args = parser.parse_args()
    stock = args.stock.split(".")[0]
    if (not stock.isalnum() or args.test_days < 1 or args.min_train < 60
            or args.window < 2 or args.epochs < 1 or (args.audit_only and args.from_audit)):
        parser.error("Invalid argument combination.")
    names = {"all": (*MODEL_NAMES, *DL_NAMES), "ml": MODEL_NAMES,
             "dl": DL_NAMES}.get(args.model, (args.model,))
    if args.from_audit:
        source = args.from_audit.resolve()
        b = read_audit(source, stock)
        with sqlite3.connect(source.as_uri()+"?mode=ro", uri=True) as conn:
            meta = pd.read_sql_query("SELECT audit_json FROM metadata", conn)
        audit = json.loads(meta.iloc[0].audit_json)
        print(f"重用稽核快照（唯讀）：{source}", flush=True)
    else:
        b, audit = build_audited(*collect(stock))
    config = {"test_days": args.test_days, "min_train": args.min_train,
              "window": args.window, "epochs": args.epochs, "requested_device": args.device,
              "models": list(names), "protocol": "expanding_common_sequence_endpoints",
              "seed": 42, "audit_only": args.audit_only,
              "source_audit": args.from_audit.name if args.from_audit else None}
    if args.audit_only:
        print("[AUDIT]", json.dumps(audit, ensure_ascii=False, indent=2))
        path = save_result(stock, b, audit, config)
        print(f"研究資料庫：{path.resolve()}")
        return
    print(f"共同訓練終點 | test_days={args.test_days} | window={args.window} | epochs={args.epochs}")
    print("ML 使用單日特徵；DL 使用連續序列；所有模型訓練標籤於當日已知。")
    print("原始機率未校準；固定研究參數，不在測試集調參。")
    predictions, summary = run_benchmark(b, args.test_days, args.min_train,
                                         args.window, args.epochs, args.device, names)
    path = save_result(stock, b, audit, config, predictions, summary)
    print("\n[SUMMARY] Accuracy / Precision / Recall / F1 越高越好；Brier / Log Loss 越低越好")
    print(summary.round(4).to_string(index=False))
    print(f"研究資料庫：{path.resolve()}")
    print("完成：新建研究 SQLite，不修改來源資料庫或正式系統。")

if __name__ == "__main__":
    main()
