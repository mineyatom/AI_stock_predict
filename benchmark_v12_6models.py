"""V12 六模型歷史研究：時間對齊稽核、Expanding Window。
沿用現行 predictor 的 17 個特徵與 model_trial_v3 的模型參數。
只寫入獨立研究 SQLite，不修改正式 predictor、prediction.db、排程及 UI。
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
from model_trial_v3 import FEATURES, MODEL_NAMES, predict_one

MODELS = MODEL_NAMES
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


def plan_folds(b, count=60, minimum=252):
    eligible = b[b.eligible].sort_values("date")
    folds = []
    for i in eligible.tail(count).index:
        test = eligible.loc[[i]]
        cutoff = test.decision_at.iloc[0]
        train = eligible[(eligible.date < test.date.iloc[0]) &
                         (eligible.target_known_at <= cutoff)]
        if len(train) < minimum or train.Target.nunique() != 2:
            raise ValueError(f"{test.date.iloc[0]} 訓練樣本不足或單一類別")
        assert (train.target_known_at <= cutoff).all()
        folds.append((train, test))
    if len(folds) != count:
        raise ValueError(f"需要 {count} 筆完整測試樣本，實際只有 {len(folds)} 筆")
    return folds


def run_benchmark(b, count, minimum):
    folds = plan_folds(b, count, minimum)
    rows = []
    for i, (train, test) in enumerate(folds, 1):
        X, y = train[list(FEATURES)], train.Target.astype(int)
        latest = test[list(FEATURES)]
        actual = int(test.Target.iloc[0])
        common = {"feature_date": str(test.date.iloc[0].date()),
                  "target_date": str(test.target_date.iloc[0].date()),
                  "decision_at": test.decision_at.iloc[0].isoformat(),
                  "last_training_target_known_at": train.target_known_at.max().isoformat(),
                  "train_samples": len(train), "actual": actual}
        for model in MODELS:
            pred = predict_one(model, X, y, latest)
            rows.append({**common, "model": model, "prediction": int(pred["direction"] == "上漲"),
                         "up_probability": pred["up_probability"] / 100,
                         "elapsed_seconds": pred["elapsed_seconds"]})
        # 只用當期訓練標籤決定多數類別與機率，不接觸測試答案。
        p = float(y.mean())
        rows.append({**common, "model": "majority_baseline", "prediction": int(p >= .5),
                     "up_probability": p, "elapsed_seconds": 0.0})
        for fixed_name, fixed_pred in (("always_non_up", 0), ("always_up", 1)):
            # 固定方向；機率也固定為 0/1，Log Loss 對錯誤極端機率的懲罰會很大。
            rows.append({**common, "model": fixed_name, "prediction": fixed_pred,
                         "up_probability": float(fixed_pred), "elapsed_seconds": 0.0})
        print(f"[{i}/{len(folds)}] {common['feature_date']} 完成六模型", flush=True)
    predictions = pd.DataFrame(rows)
    summary = []
    for name, group in predictions.groupby("model", sort=False):
        y, p, prob = group.actual, group.prediction, group.up_probability
        tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
        summary.append({"model": name, "samples": len(group),
                        "accuracy": accuracy_score(y, p), "precision": precision_score(y, p, zero_division=0),
                        "recall": recall_score(y, p, zero_division=0), "f1": f1_score(y, p, zero_division=0),
                        "brier": brier_score_loss(y, prob), "log_loss": log_loss(y, prob, labels=[0, 1]),
                        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
                        "elapsed_seconds": group.elapsed_seconds.sum()})
    return predictions, pd.DataFrame(summary)


def save_audit(stock, b, audit):
    directory = Path("benchmark_results")
    directory.mkdir(exist_ok=True)
    path = directory / f"v12_6models_{stock}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.sqlite3"
    # 專用研究資料庫：新檔，不覆寫任何現有資料庫。
    with sqlite3.connect(path) as conn:
        pd.DataFrame([{"schema_version": SCHEMA_VERSION, "stock": stock,
                       "audit_json": json.dumps(audit, ensure_ascii=False)}]).to_sql("metadata", conn, index=False)
        b.to_sql("audited_features", conn, index=False)
    return path


def read_audit(path, stock):
    path = Path(path).resolve()
    with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as conn:
        metadata = pd.read_sql_query("SELECT * FROM metadata", conn)
        if len(metadata) != 1 or metadata.iloc[0].schema_version != SCHEMA_VERSION or metadata.iloc[0].stock != stock:
            raise ValueError("研究資料庫版本／股票代號不符")
        b = pd.read_sql_query("SELECT * FROM audited_features ORDER BY date", conn)
    for name in ["date", "target_date", "decision_at", "target_known_at"]:
        b[name] = pd.to_datetime(b[name], utc=name.endswith("_at"), errors="raise")
    b["eligible"] = b.eligible.astype(bool)
    return b, json.loads(metadata.iloc[0].audit_json)


def main():
    parser = argparse.ArgumentParser(description="V12 日期對齊稽核與六模型樣本外 Benchmark")
    parser.add_argument("stock", nargs="?", default="2330")
    parser.add_argument("--test-days", type=int, default=60)
    parser.add_argument("--min-train", type=int, default=252)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--from-audit", type=Path, help="重用稽核研究資料庫，不再次下載行情")
    args = parser.parse_args()
    stock = args.stock.split(".")[0]
    if not stock.isalnum() or args.test_days < 1 or args.min_train < 60 or (args.audit_only and args.from_audit):
        parser.error("股票代號、樣本數或參數組合不合法")
    if args.from_audit:
        source = args.from_audit.resolve()
        b, audit = read_audit(source, stock)
        # 舊四模型研究檔案始終以唯讀開啟；另建六模型結果庫。
        print(f"重用已稽核快照（唯讀）：{source}", flush=True)
        path = save_audit(stock, b, audit)
    else:
        b, audit = build_audited(*collect(stock))
        path = save_audit(stock, b, audit)
    print("\n[AUDIT]", json.dumps(audit, ensure_ascii=False, indent=2), flush=True)
    print(f"研究資料庫：{path.resolve()}", flush=True)
    if args.audit_only:
        print(f'下一步：python benchmark_v12_6models.py {stock} --from-audit "{path}"', flush=True)
        return
    predictions, summary = run_benchmark(b, args.test_days, args.min_train)
    # 僅在全部測試成功後才寫入績效表。
    with sqlite3.connect(path) as conn:
        predictions.to_sql("predictions", conn, index=False, if_exists="fail")
        summary.to_sql("summary", conn, index=False, if_exists="fail")
    print("\n[SUMMARY] Accuracy、Precision、Recall、F1 為 0~1，Brier / Log Loss 越低越好")
    print(summary.round(4).to_string(index=False))
    print("完成：只儲存研究結果，不改正式資料庫。")


if __name__ == "__main__":
    main()
