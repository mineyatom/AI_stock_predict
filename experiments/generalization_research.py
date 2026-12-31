"""跨股票泛化研究：固定既有參數與策略，使用未參與本輪研究的三支股票。
在專案根目錄執行 python -m experiments.generalization_research。
只讀取資料稽核快照與既有調參結果，不呼叫 API、不修改正式系統。
歷史跨股票驗證不等於真正未來資料的前瞻測試。
"""
import argparse
import json
import sqlite3
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from ml.model_factory import FEATURES, create_model
from ml.sequence_pipeline import read_audit, prepare_trial
from experiments.hyperparameter_research import configured_model, DEFAULTS
from experiments.calibration_research import calibrate, summarize

STOCKS = ("2881", "1216", "2002")
MODELS = ("xgboost", "lightgbm", "logistic_regression")
WINDOW = 30
MIN_TRAIN = 252
WARMUP = 30
TEST_DAYS = 60
LOOKBACK = 30
PRIMARY = "tuned_xgboost_platt"


def readonly(path):
    return sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)


def load_params(path):
    with readonly(path) as conn:
        p = pd.read_sql_query("SELECT model, params_json, selection_at FROM best_parameters", conn)
    if p.model.duplicated().any() or not set(MODELS).issubset(set(p.model)):
        raise ValueError("調參資料庫缺少三組固定參數或模型重複")
    result = {}
    for name in MODELS:
        row = p[p.model == name].iloc[0]
        params = json.loads(row.params_json)
        if set(params) != set(DEFAULTS[name]):
            raise ValueError(f"{name} 參數欄位與既有研究不一致")
        cutoff = pd.to_datetime(row.selection_at, utc=True, errors="raise")
        if pd.isna(cutoff):
            raise ValueError("參數選擇時間缺失")
        result[name] = (params, cutoff)
    return result


def load_snapshot(path):
    with readonly(path) as conn:
        meta = pd.read_sql_query("SELECT stock FROM metadata", conn)
    if len(meta) != 1:
        raise ValueError("快照 metadata 無效")
    stock = str(meta.stock.iloc[0])
    if stock not in STOCKS:
        raise ValueError(f"{stock} 非本次預先指定的外部股票")
    b = read_audit(path, stock)
    for col in ("date", "target_date"):
        b[col] = pd.to_datetime(b[col], errors="raise")
    for col in ("decision_at", "target_known_at"):
        b[col] = pd.to_datetime(b[col], utc=True, errors="raise")
    if b.date.isna().any() or b.date.duplicated().any() or not b.date.is_monotonic_increasing:
        raise ValueError(f"{stock} 日期異常")
    # 選日期只根據特徵/標籤是否存在以及時間；不根據漲跌結果選日期。
    values = b[list(FEATURES)].apply(pd.to_numeric, errors="coerce")
    close = pd.to_numeric(b.Close, errors="coerce")
    good = pd.Series(np.isfinite(values.to_numpy()).all(axis=1), index=b.index)
    good &= np.isfinite(close) & close.gt(0) & b.features_ok.eq(1)
    full = good.rolling(WINDOW, min_periods=WINDOW).sum().eq(WINDOW)
    eligible = full & b.eligible.eq(1) & b.label_ok.eq(1) & b.target_known_at.notna()
    eligible &= b.target_known_at.gt(b.decision_at)
    return stock, b, pd.Index(b.loc[eligible, "date"])


def common_dates(items, cutoff, count):
    common = None
    for _, b, dates in items:
        dates = dates.intersection(pd.Index(b.loc[b.decision_at.ge(cutoff), "date"]))
        common = dates if common is None else common.intersection(dates)
    common = common.sort_values()
    if len(common) < count:
        raise ValueError(f"三股票共同有效日期僅 {len(common)} 日，需要 {count} 日")
    return common[-count:]


def predict(model, data):
    model.fit(data.X, data.y)
    classes = list(model.classes_)
    if set(classes) != {0, 1}:
        raise ValueError("模型類別異常")
    p = float(model.predict_proba(data.latest)[0, classes.index(1)])
    if not np.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("模型機率異常")
    return p


def run_stock(stock, b, dates, params, warmup=WARMUP, lookback=LOOKBACK):
    by_date = {d: i for i, d in enumerate(b.date)}
    history = []
    rows = []
    for i, date in enumerate(dates):
        ix = by_date[date]
        data = prepare_trial(b, window=WINDOW, minimum=MIN_TRAIN, end_index=ix)
        row = b.iloc[ix]
        if (data.feature_date != date or data.last_label_known_at > data.decision_at
                or row.target_known_at <= data.decision_at or row.Target not in (0, 1)):
            raise ValueError(f"{stock} {date} 時序或標籤異常")
        if any(t > data.decision_at for _, t in params.values()):
            raise ValueError("固定參數的歷史搜尋截點晚於該日決策")
        probs = {}
        for name in MODELS:
            probs[name] = predict(create_model(name), data)
            probs["tuned_" + name] = predict(configured_model(name, params[name][0]), data)
        prior = float(data.y.mean())
        probs.update(majority_baseline=prior, always_non_up=0., always_up=1.)
        # 在當日決策時已知的歷史樣本外預測，不能使用當日或尚未公布的標籤。
        past = [r for r in history if r["known"] <= data.decision_at][-lookback:]
        predictions = {name: (p, "raw", 0) for name, p in probs.items()}
        for name in ("xgboost", "tuned_xgboost"):
            p, status = calibrate("platt",
                                  np.array([r["probs"][name] for r in past]),
                                  np.array([r["actual"] for r in past], dtype=int),
                                  probs[name])
            predictions[name + "_platt"] = (p, status, len(past))
        phase = "warmup" if i < warmup else "evaluation"
        common = dict(stock=stock, feature_date=str(date.date()),
                      target_date=str(row.target_date.date()),
                      decision_at=data.decision_at.isoformat(),
                      target_known_at=row.target_known_at.isoformat(),
                      last_training_target_known_at=data.last_label_known_at.isoformat(),
                      train_samples=len(data.y), actual=int(row.Target), phase=phase)
        for strategy, (p, status, n) in predictions.items():
            rows.append(dict(**common, strategy=strategy,
                             prediction=int(p >= .5), up_probability=p,
                             calibration_status=status, calibration_samples=n,
                             threshold_status="fixed"))
        history.append(dict(known=row.target_known_at, actual=int(row.Target), probs=probs))
        if (i+1) % 10 == 0 or i == 0 or i+1 == len(dates):
            print(f"[{stock}] {i+1}/{len(dates)} | {date.date()} | {phase}", flush=True)
    return pd.DataFrame(rows)


def paired(frame):
    """共同股票日，列出相對原始 XGBoost 改善與退步的筆數。"""
    results = []
    for scope, group in [("all", frame), *list(frame.groupby("stock"))]:
        matrix = group.assign(correct=group.actual.eq(group.prediction)).pivot(
            index=["stock", "feature_date"], columns="strategy", values="correct")
        if matrix.isna().any().any():
            raise ValueError("策略間樣本沒有完全對齊")
        base = matrix["xgboost"]
        for strategy in matrix.columns:
            cur = matrix[strategy]
            improved = int((cur & ~base).sum())
            worsened = int((~cur & base).sum())
            results.append(dict(scope=scope, strategy=strategy, samples=len(base),
                                improved=improved, worsened=worsened,
                                delta_accuracy_pp=100*(improved-worsened)/len(base)))
    return pd.DataFrame(results)


def main():
    ap = argparse.ArgumentParser(description="固定策略的跨股票 Walk-Forward 泛化研究")
    ap.add_argument("--db", nargs=3, required=True, type=Path)
    ap.add_argument("--tuned-db", required=True, type=Path)
    args = ap.parse_args()
    params = load_params(args.tuned_db)
    items = [load_snapshot(p) for p in args.db]
    if {x[0] for x in items} != set(STOCKS):
        raise ValueError("需要 2881、1216、2002 各一份稽核快照")
    # 搜尋時間是舊研究歷史資料的截點，不表示當時已真實部署此策略。
    cutoff = max(t for _, t in params.values())
    dates = common_dates(items, cutoff, WARMUP+TEST_DAYS)
    print(f"共同日期：{dates[0].date()} ~ {dates[-1].date()}")
    print(f"校準暖身 {WARMUP} 日；評估 {TEST_DAYS} 日：{dates[WARMUP].date()} ~ {dates[-1].date()}")
    print(f"主要候選：{PRIMARY}；固定 0.5 分類門檻，禁止使用評估結果調參。")
    print("僅重訓三組 ML 模型的原始及既有調參版，不執行 Optuna 或 DL。", flush=True)
    rows = pd.concat([run_stock(s, b, dates, params) for s,b,_ in items], ignore_index=True)
    ev = rows[rows.phase == "evaluation"].copy()
    overall, overall_bins = summarize(ev, ["strategy"], make_bins=True)
    by_stock, bins = summarize(ev, ["stock", "strategy"], make_bins=True)
    comparison = paired(ev)
    cols = ["strategy","samples","correct","accuracy","balanced_accuracy","f1",
            "brier","log_loss","ece","predicted_up_rate","calibration_fallback_days"]
    print("\n[OVERALL] 跨股票同日樣本（非獨立樣本）")
    print(overall[cols].sort_values("accuracy", ascending=False).round(4).to_string(index=False))
    print("\n[PER STOCK]")
    print(by_stock[["stock", *cols]].round(4).to_string(index=False))
    print("\n[PAIRED] 相對原始 XGBoost")
    print(comparison[comparison.scope=="all"].round(4).to_string(index=False))
    folder = Path("benchmark_results")
    folder.mkdir(exist_ok=True)
    out = folder / f"generalization_research_{datetime.now():%Y%m%d_%H%M%S_%f}.sqlite3"
    out.touch(exist_ok=False)
    config = dict(stocks=STOCKS, primary=PRIMARY, models=MODELS, warmup=WARMUP,
                  test_days=TEST_DAYS, lookback=LOOKBACK, window=WINDOW, min_train=MIN_TRAIN,
                  threshold=.5, source_paths=[str(p.resolve()) for p in args.db],
                  tuned_path=str(args.tuned_db.resolve()),
                  params={m: {"params": p, "selection_at": t.isoformat()} for m,(p,t) in params.items()},
                  dates=[str(d.date()) for d in dates],
                  validation_type="historical_cross_stock")
    with sqlite3.connect(out) as conn:
        for tab, df in (("predictions", rows), ("overall_summary", overall),
                        ("summary", by_stock), ("paired_comparison", comparison),
                        ("reliability_bins", bins), ("overall_reliability_bins", overall_bins),
                        ("metadata", pd.DataFrame([{"config_json":json.dumps(config,ensure_ascii=False)}]))):
            df.to_sql(tab,conn,index=False,if_exists="fail")
    print(f"研究資料庫：{out.resolve()}")
    print("歷史跨股票測試；未呼叫 API、未修改來源或正式系統。")


if __name__ == "__main__":
    main()
