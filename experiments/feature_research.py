"""特徵稽核、衍生特徵、消融及市場狀態研究。
從專案根目錄執行 python -m experiments.feature_research --db 路徑。
使用已完成的研究 SQLite；不下載資料、不寫入正式系統。
"""
import argparse
import json
import sqlite3
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, brier_score_loss, log_loss
from ml.model_factory import FEATURES, MODEL_NAMES, predict_one
from ml.sequence_pipeline import read_audit

GROUPS = {
    "price_volume": ("Volume_MA5", "Return", "Return_1", "Return_2", "Return_3", "K", "D"),
    "institutional": ("Foreign_Investor", "Investment_Trust", "Dealer_self", "Dealer_Hedging"),
    "taiwan_market": ("Market_Return", "Market_RSI", "Market_Volatility"),
    "us_market": ("NVDA_Return", "SOX_Return", "QQQ_Return"),
}
NEW_PRICE = ("price_momentum_5", "price_momentum_20", "price_volatility_20",
             "close_to_ma20", "intraday_return", "intraday_range", "relative_volume",
             "relative_return", "relative_momentum_20")
NEW_FLOW = tuple("flow_ratio_" + c for c in GROUPS["institutional"])
NEW_MARKET = ("market_momentum_5", "market_momentum_20", "market_volatility_20",
              "market_volatility_ratio")
ENRICHED = tuple(FEATURES) + NEW_PRICE + NEW_FLOW + NEW_MARKET
SETS = {"original": tuple(FEATURES)}
SETS.update({"without_" + key: tuple(c for c in FEATURES if c not in cols)
             for key, cols in GROUPS.items()})
SETS.update({"plus_price": tuple(FEATURES) + NEW_PRICE,
             "plus_flow": tuple(FEATURES) + NEW_FLOW,
             "plus_market": tuple(FEATURES) + NEW_MARKET,
             "all_enriched": ENRICHED})


def load(path):
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as con:
        meta = pd.read_sql_query("SELECT stock FROM metadata", con)
        pred = pd.read_sql_query("SELECT * FROM predictions", con)
    if len(meta) != 1 or pred.empty:
        raise ValueError("需要已完成的單一股票回測資料庫")
    stock = str(meta.stock.iloc[0])
    b = read_audit(path, stock).reset_index(drop=True)
    for col in ("date", "target_date"):
        b[col] = pd.to_datetime(b[col], errors="raise").dt.normalize()
    for col in ("decision_at", "target_known_at"):
        b[col] = pd.to_datetime(b[col], utc=True, errors="raise")
    if (b.empty or b.date.isna().any() or b.date.duplicated().any()
            or not b.date.is_monotonic_increasing or b.decision_at.isna().any()
            or b.decision_at.duplicated().any() or not b.decision_at.is_monotonic_increasing):
        raise ValueError("稽核日期異常")
    if not b.target_date.iloc[:-1].eq(b.date.shift(-1).iloc[:-1]).all():
        raise ValueError("目標日期不是下一大盤交易列")
    if not b.target_known_at.iloc[:-1].eq(b.decision_at.shift(-1).iloc[:-1]).all():
        raise ValueError("目標可知時間異常")
    if pd.notna(b.target_date.iloc[-1]) or pd.notna(b.target_known_at.iloc[-1]):
        raise ValueError("最新列應無未來標籤時間")
    for sym in ("NVDA", "SOX", "QQQ"):
        known = pd.to_datetime(b[sym + "_available_at"], utc=True, errors="raise")
        if (known.notna() & (known > b.decision_at)).any():
            raise ValueError(f"{sym} 有未到時資料")
        if (b[sym + "_Return"].notna() & known.isna()).any():
            raise ValueError(f"{sym} 報酬缺少可知時間")
    for col in ("feature_date", "target_date"):
        pred[col] = pd.to_datetime(pred[col], errors="raise").dt.normalize()
    for col in ("decision_at", "last_training_target_known_at"):
        pred[col] = pd.to_datetime(pred[col], utc=True, errors="raise")
    if (pred.duplicated(["feature_date", "model"]).any()
            or pred[["feature_date", "target_date", "decision_at", "last_training_target_known_at"]].isna().any().any()
            or (pred.last_training_target_known_at > pred.decision_at).any()
            or not pred.actual.isin([0, 1]).all()
            or not pred.prediction.isin([0, 1]).all()
            or not pred.up_probability.between(0, 1).all()):
        raise ValueError("既有回測紀錄異常")
    check = pred.merge(b[["date", "target_date", "decision_at", "target_known_at", "Target"]],
                       left_on="feature_date", right_on="date", suffixes=("", "_audit"),
                       how="left", validate="many_to_one")
    if (not check.target_date.eq(check.target_date_audit).all()
            or not check.decision_at.eq(check.decision_at_audit).all()
            or not check.actual.eq(check.Target).all()
            or not check.target_known_at.gt(check.decision_at).all()):
        raise ValueError("回測與稽核不一致")
    return stock, b, pred


def engineer(b):
    """所有新特徵只使用當日及之前的資料；不填補停牌或缺值。"""
    b = b.copy()
    for col in set(FEATURES) | {"Open", "High", "Low", "Close", "Volume"}:
        b[col] = pd.to_numeric(b[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
    close = b.Close.where(b.Close > 0)
    op = b.Open.where(b.Open > 0)
    volume = b.Volume.where(b.Volume > 0)
    # rolling 視窗必須完整；缺交易列不能直接跳過。
    for n in (5, 20):
        b[f"price_momentum_{n}"] = close / close.rolling(n + 1).apply(lambda v: v[0], raw=True) - 1
        b[f"market_momentum_{n}"] = (1 + b.Market_Return).rolling(n).apply(np.prod, raw=True) - 1
    b["price_volatility_20"] = b.Return.rolling(20).std()
    b["close_to_ma20"] = close / close.rolling(20).mean() - 1
    b["intraday_return"] = close / op - 1
    b["intraday_range"] = (b.High - b.Low).where(b.High >= b.Low) / op
    b["relative_volume"] = volume / volume.rolling(20).mean() - 1
    b["relative_return"] = b.Return - b.Market_Return
    b["relative_momentum_20"] = b.price_momentum_20 - b.market_momentum_20
    # 法人淨額與成交量須採一致單位；資料來源若以張/股混用須先核對。
    for key in GROUPS["institutional"]:
        b["flow_ratio_" + key] = b[key] / volume
    b["market_volatility_20"] = b.Market_Return.rolling(20).std()
    past = b.market_volatility_20.shift(1).rolling(60, min_periods=40)
    normal = past.median().where(lambda x: x > 0)
    b["market_volatility_ratio"] = b.market_volatility_20 / normal
    b[list(ENRICHED)] = b[list(ENRICHED)].replace([np.inf, -np.inf], np.nan)
    # 預先固定的規則，非以回測正確率挑出的門檻。
    high_cut = past.quantile(.75)
    trend = b.market_momentum_20
    valid = trend.notna() & b.market_volatility_20.notna() & high_cut.notna()
    b["regime"] = np.select(
        [valid & (b.market_volatility_20 > high_cut), valid & (trend >= .02),
         valid & (trend <= -.02), valid],
        ["high_volatility", "bull", "bear", "range"], default="unknown")
    return b


def feature_audit(stock, b, development_end):
    # 描述統計只看截至研究期末資料；不看保留期。
    g = b[b.date <= development_end]
    rows = []
    for feature in ENRICHED:
        v = g[feature].dropna()
        rows.append(dict(stock=stock, feature=feature,
                         original=int(feature in FEATURES), rows=len(g),
                         missing=int(g[feature].isna().sum()), unique=int(v.nunique()),
                         mean=v.mean(), std=v.std(), median=v.median()))
    return pd.DataFrame(rows)


def run(stock, b, pred, days, reserve, models, window):
    dates = pd.Index(pred.feature_date.unique()).sort_values()
    if len(dates) < reserve + days:
        raise ValueError("回測日期不足以同時保留研究期與隔離期")
    development = dates[:-reserve][-days:]
    cutoff = development[-1]
    # 每組特徵、每個模型完全使用相同訓練終點與日期。
    finite = np.isfinite(b[list(ENRICHED)].to_numpy(dtype=float)).all(axis=1)
    finite &= pd.to_numeric(b.features_ok).eq(1).to_numpy()
    finite &= b.Close.notna().to_numpy() & b.Close.gt(0).to_numpy()
    windows = np.convolve(finite.astype(int), np.ones(window, dtype=int), mode="valid") == window
    window_ok = np.r_[np.zeros(window - 1, dtype=bool), windows]
    labels = pd.to_numeric(b.Target, errors="coerce")
    date_index = {d: i for i, d in enumerate(b.date)}
    # 缺值排除只依據當日可知的特徵，不能根據當日答案決定是否評估。
    excluded = [d for d in development if not window_ok[date_index[d]]]
    if excluded:
        print(f"[{stock}] 共用特徵視窗缺失，所有組別共同排除 {len(excluded)} 日："
              + ", ".join(str(d.date()) for d in excluded), flush=True)
    valid_dates = development.difference(excluded).sort_values()
    if len(valid_dates) < max(1, int(np.ceil(days * .8))):
        raise ValueError(f"{stock} 有效研究日不足80%；請先查缺值")
    exclusions = pd.DataFrame([dict(stock=stock, feature_date=str(d.date()),
                                    reason="共用衍生特徵連續視窗不完整") for d in excluded],
                              columns=["stock", "feature_date", "reason"])
    rows = []
    for i, date in enumerate(valid_dates, 1):
        ix = date_index[date]
        decision = b.decision_at.iloc[ix]
        train = (window_ok & (b.date < date).to_numpy()
                 & (b.target_known_at <= decision).to_numpy()
                 & labels.isin([0, 1]).to_numpy()
                 & pd.to_numeric(b.eligible).eq(1).to_numpy()
                 & pd.to_numeric(b.label_ok).eq(1).to_numpy())
        y = labels[train].astype(int).to_numpy()
        if len(y) < 60 or len(np.unique(y)) != 2:
            raise ValueError(f"{stock} {date.date()} 訓練樣本不足")
        common = dict(stock=stock, feature_date=str(date.date()),
                      target_date=str(b.target_date.iloc[ix].date()),
                      decision_at=decision.isoformat(),
                      last_training_target_known_at=b.loc[train, "target_known_at"].max().isoformat(),
                      actual=int(labels.iloc[ix]), samples_train=len(y),
                      regime=b.regime.iloc[ix])
        for model in models:
            for name, features in SETS.items():
                cols = list(features)
                r = predict_one(model, b.loc[train, cols], y, b.iloc[[ix]][cols])
                rows.append(dict(**common, model=model, feature_set=name, n_features=len(cols),
                                 prediction=int(r["direction"] == "上漲"),
                                 up_probability=r["up_probability"] / 100,
                                 elapsed_seconds=r["elapsed_seconds"]))
        if i == 1 or i % 10 == 0 or i == len(valid_dates):
            print(f"[{stock}] 特徵消融 {i}/{len(valid_dates)}", flush=True)
    # 市場狀態分析重用十模型既有預測，僅研究期、每組樣本數明列。
    old = pred[pred.feature_date.isin(valid_dates)].copy()
    old = old.merge(b[["date", "regime"]], left_on="feature_date", right_on="date",
                    validate="many_to_one")
    old["stock"] = stock
    old["feature_date"] = old.feature_date.dt.strftime("%Y-%m-%d")
    regime_daily = b.loc[b.date.isin(valid_dates), ["date", "regime", "market_momentum_20",
                        "market_volatility_20", "market_volatility_ratio"]].copy()
    regime_daily["stock"] = stock
    regime_daily["date"] = regime_daily.date.dt.strftime("%Y-%m-%d")
    print(f"[{stock}] 開發期 {development[0].date()} 至 {cutoff.date()}；保留最後 {reserve} 日不參與本次研究")
    return pd.DataFrame(rows), old, feature_audit(stock, b, cutoff), regime_daily, exclusions


def summarize(frame, keys):
    rows = []
    for key, g in frame.groupby(keys, sort=False):
        y, label, p = g.actual, g.prediction, g.up_probability
        rows.append(dict(**dict(zip(keys, key)), samples=len(g), accuracy=accuracy_score(y, label),
                         f1=f1_score(y, label, zero_division=0), brier=brier_score_loss(y, p),
                         log_loss=log_loss(y, p, labels=[0, 1])))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description="特徵研究與市場狀態分析")
    ap.add_argument("--db", nargs="+", required=True, type=Path)
    ap.add_argument("--days", type=int, default=60)
    ap.add_argument("--reserve", type=int, default=60)
    ap.add_argument("--window", type=int, default=30)
    ap.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=["logistic_regression"])
    args = ap.parse_args()
    if min(args.days, args.reserve) < 1 or args.window < 2 or len(set(args.models)) != len(args.models):
        ap.error("days/reserve 必須為正，window 至少 2；模型不得重複")
    trials, history, audits, regimes, exclusions = [], [], [], [], []
    stocks = set()
    for path in args.db:
        stock, b, pred = load(path)
        if stock in stocks:
            raise ValueError("每支股票僅指定一份回測")
        stocks.add(stock)
        t, h, a, r, e = run(stock, engineer(b), pred, args.days, args.reserve, args.models, args.window)
        trials.append(t); history.append(h); audits.append(a); regimes.append(r); exclusions.append(e)
    trials = pd.concat(trials, ignore_index=True)
    history = pd.concat(history, ignore_index=True)
    summary = summarize(trials, ["stock", "model", "feature_set"])
    base = summary[summary.feature_set == "original"][["stock", "model", "accuracy", "brier"]]
    summary = summary.merge(base.rename(columns={"accuracy": "base_accuracy", "brier": "base_brier"}),
                            on=["stock", "model"], validate="many_to_one")
    summary["delta_accuracy_pp"] = (summary.accuracy - summary.base_accuracy) * 100
    summary["delta_brier"] = summary.brier - summary.base_brier
    regime_summary = summarize(history, ["stock", "regime", "model"])
    regime_summary["small_sample"] = (regime_summary.samples < 20).astype(int)
    regime_days = pd.concat(regimes, ignore_index=True)
    print("\n[FEATURE ABLATION] 正 delta_accuracy_pp 代表優於同組原始特徵")
    print(summary.round(4).to_string(index=False))
    print("\n[REGIME COUNTS] 每支股票研究期的市場狀態樣本數")
    print(regime_days.groupby(["stock", "regime"]).size().to_string())
    print("市場狀態各模型結果已寫入 regime_summary；少於20筆僅作描述。")
    out = Path("benchmark_results") / f"feature_research_{datetime.now():%Y%m%d_%H%M%S_%f}.sqlite3"
    out.parent.mkdir(exist_ok=True)
    out.touch(exist_ok=False)
    with sqlite3.connect(out) as con:
        for name, data in (("feature_audit", pd.concat(audits)), ("feature_predictions", trials),
                           ("feature_summary", summary), ("regime_daily", regime_days),
                           ("regime_summary", regime_summary), ("excluded_dates", pd.concat(exclusions))):
            data.to_sql(name, con, index=False, if_exists="fail")
        pd.DataFrame([{"config_json": json.dumps(vars(args), default=str, ensure_ascii=False),
                       "feature_sets_json": json.dumps(SETS, ensure_ascii=False),
                       "regime_rules": "20日大盤報酬±2%；20日波動率高於之前60日(至少40筆)的75百分位優先",
                       "scope": "開發性研究，保留期已曾被觀察，非獨立最終驗證；法人比率需核對單位"}]).to_sql("metadata", con, index=False)
    print(f"研究資料庫：{out.resolve()}")
    print("原始資料庫及正式系統未寫入。")


if __name__ == "__main__":
    main()
