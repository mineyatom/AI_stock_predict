"""機率校準與門檻研究：重用已稽核的逐日模型輸出，不重訓基礎模型。
前60日暖身、中間60日研究、最後60日保留（先前曾觀察，非獨立測試）。
執行：python -m experiments.calibration_research --db 路徑
"""
import argparse
import json
import sqlite3
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score, recall_score,
                             f1_score, brier_score_loss, log_loss)

from experiments.regime_selection import load_stock, evaluate as select_models
from experiments.model_analysis import NAMES, BASELINES

METHODS = ("raw", "platt", "isotonic", "beta")
THRESHOLDS = (.4, .45, .5, .55, .6)
EPS = 1e-5


def design(p, method):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1-EPS)
    if method == "platt":
        return (np.log(p)-np.log1p(-p)).reshape(-1, 1)
    return np.column_stack([np.log(p), -np.log1p(-p)])


def calibrate(method, past_p, y, current):
    """只在過往逐日樣本外機率上擬合；失敗回傳原始機率及狀態。"""
    if method == "raw":
        return float(current), "raw"
    min_count = 8 if method == "isotonic" else 5
    minimum = 40 if method == "isotonic" else 30
    if len(y) < minimum or min(np.sum(y == 0), np.sum(y == 1)) < min_count:
        return float(current), "fallback_insufficient"
    if len(np.unique(past_p)) < 5:
        return float(current), "fallback_low_variation"
    if method == "platt":
        # 固定正則化；不在評估期調參。Platt 對原始機率 logit 擬合。
        fit = LogisticRegression(C=1.0, max_iter=1000, random_state=42)
        fit.fit(design(past_p, method), y)
        value = fit.predict_proba(design([current], method))[0, 1]
    elif method == "isotonic":
        fit = IsotonicRegression(y_min=EPS, y_max=1-EPS, out_of_bounds="clip")
        value = fit.fit(past_p, y).predict([current])[0]
    elif method == "beta":
        # Beta: sigmoid(a log(p) - b log(1-p) + c)；a,b >= 0 以保證單調。
        # 小樣本加入固定正則化，使係數靠近恆等映射 (1,1,0)。
        x = design(past_p, method)
        x = np.column_stack([x, np.ones(len(x))])
        center = np.array([1., 1., 0.])
        def objective(w):
            z = x @ w
            return np.mean(np.logaddexp(0, z)-y*z) + .01*np.sum((w-center)**2)/2
        def gradient(w):
            return x.T @ (expit(x@w)-y)/len(y) + .01*(w-center)
        fit = minimize(objective, center, jac=gradient, method="L-BFGS-B",
                       bounds=[(0., None), (0., None), (None, None)])
        if not fit.success or not np.isfinite(fit.x).all():
            return float(current), "fallback_optimizer"
        value = expit(np.r_[design([current], method)[0], 1.] @ fit.x)
    else:
        raise ValueError("未知校準方法")
    if not np.isfinite(value):
        return float(current), "fallback_invalid"
    return float(np.clip(value, EPS, 1-EPS)), "fitted"


def optimize_threshold(p, y):
    """以過去逐日樣本外機率選門檻；用平衡準確率，避免全部猜同方向。"""
    if len(y) < 20 or min(np.sum(y == 0), np.sum(y == 1)) < 5:
        return .5, "fallback_insufficient"
    scored = [(balanced_accuracy_score(y, p >= t), t) for t in THRESHOLDS]
    _, t = min(scored, key=lambda x: (-x[0], abs(x[1]-.5), x[1]))
    return float(t), "optimized"


def evaluate(stock, days, probs, preds, warmup, reserve, lookback):
    n = len(NAMES)
    y = days.actual.to_numpy(dtype=int)
    times, known = days.decision_at, days.known_at
    end = len(days)-reserve
    if end <= warmup:
        raise ValueError("研究期間不足")
    # 與第五步相同的動態選模設定：固定60日回看、30日歷史、15筆狀態、收縮20。
    # 校準回看期可獨立設定，但選模參數不因校準結果而調整。
    selections, _ = select_models(stock, days, probs, preds, warmup, reserve,
                                  60, 30, 15, 20.)
    chosen = selections[selections.strategy.isin(["dynamic_accuracy", "regime_accuracy"])]
    pick = {(a.feature_date, a.strategy): a.selected_model for a in chosen.itertuples()}
    calibrated = np.full((end, n, len(METHODS)), np.nan)
    statuses = np.full((end, n, len(METHODS)), "", dtype=object)
    rows = []
    for i in range(end):
        past = np.flatnonzero((times < times.iloc[i]) & (known <= times.iloc[i]))[-lookback:]
        for j in range(n):
            for k, method in enumerate(METHODS):
                value, status = calibrate(method, probs[past, j], y[past], probs[i, j])
                calibrated[i, j, k] = value
                statuses[i, j, k] = status
        if i < warmup:
            continue
        if len(past) < 30:
            raise ValueError(f"{stock} {days.feature_date.iloc[i]} 已知歷史不足30筆")
        date = days.feature_date.iloc[i]
        common = dict(stock=stock, feature_date=date, target_date=days.target_date.iloc[i],
                      decision_at=times.iloc[i].isoformat(), actual=int(y[i]),
                      last_calibration_label_known_at=known.iloc[past].max().isoformat(),
                      history_samples=len(past), regime=days.regime.iloc[i])
        targets = [(name, j) for j, name in enumerate(NAMES)]
        targets += [(s, NAMES.index(pick[(date, s)])) for s in ("dynamic_accuracy", "regime_accuracy")]
        # 選模後使用被選中模型自己的歷史校準與門檻，非用當日結果選校準器。
        for name, j in targets:
            def add(method, probability, pred, threshold, status, th_status, count):
                rows.append(dict(**common, strategy=name, selected_model=NAMES[j],
                                 method=method, up_probability=float(probability),
                                 prediction=int(pred), threshold=float(threshold),
                                 calibration_status=status, threshold_status=th_status,
                                 threshold_history_samples=int(count)))
            add("raw_native", probs[i, j], preds[i, j], .5, "raw", "native", 0)
            for k, method in enumerate(METHODS):
                p, status = calibrated[i, j, k], statuses[i, j, k]
                add(method, p, p >= .5, .5, status, "fixed", 0)
                # 用過往已完成的「逐日擬合結果」，而非校準器在訓練集的預測。
                # 校準方法的 fallback 日期不拿來調整該校準方法的門檻。
                hist = past[np.isfinite(calibrated[past, j, k])]
                if method != "raw":
                    hist = hist[statuses[hist, j, k] == "fitted"]
                threshold, th_status = optimize_threshold(calibrated[hist, j, k], y[hist])
                if method != "raw" and status != "fitted":
                    threshold, th_status = .5, "fallback_calibration"
                add(method+"_threshold", p, p >= threshold, threshold, status, th_status, len(hist))
        # 既有歷史多數類別基準也使用同一批日期，不做校準或門檻調整。
        j = n + BASELINES.index("majority_baseline")
        rows.append(dict(**common, strategy="majority_baseline", selected_model="majority_baseline",
                         method="raw_native", up_probability=float(probs[i, j]),
                         prediction=int(preds[i, j]), threshold=.5,
                         calibration_status="raw", threshold_status="native", threshold_history_samples=0))
        if (i-warmup+1) % 20 == 0:
            print(f"[{stock}] 校準評估 {i-warmup+1}/{end-warmup}", flush=True)
    return pd.DataFrame(rows)


def reliability(y, p, bins=10):
    """固定10個等寬上漲機率區間；ECE 為各區間誤差按樣本數加權。"""
    index = np.minimum((np.asarray(p)*bins).astype(int), bins-1)
    result = []
    for i in range(bins):
        mask = index == i
        count = int(mask.sum())
        mean_p = float(np.mean(p[mask])) if count else None
        rate = float(np.mean(y[mask])) if count else None
        result.append(dict(bin_id=i, lower=i/bins, upper=(i+1)/bins, samples=count,
                           mean_probability=mean_p, observed_up_rate=rate,
                           abs_error=abs(mean_p-rate) if count else None))
    ece = sum(r["samples"]*r["abs_error"] for r in result if r["samples"])/len(y)
    return float(ece), result


def summarize(frame, keys, make_bins=False):
    rows, bins = [], []
    for key, g in frame.groupby(keys, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        group = dict(zip(keys, key))
        y, pred, p = g.actual.to_numpy(), g.prediction.to_numpy(), g.up_probability.to_numpy()
        ece, detail = reliability(y, p)
        rows.append(dict(**group, samples=len(g), correct=int((y == pred).sum()),
                         accuracy=accuracy_score(y, pred),
                         balanced_accuracy=balanced_accuracy_score(y, pred) if len(np.unique(y)) == 2 else None,
                         precision=precision_score(y, pred, zero_division=0),
                         recall=recall_score(y, pred, zero_division=0), f1=f1_score(y, pred, zero_division=0),
                         brier=brier_score_loss(y, p), log_loss=log_loss(y, p, labels=[0,1]), ece=ece,
                         calibrated_days=int(g.calibration_status.eq("fitted").sum()),
                         calibration_fallback_days=int(g.calibration_status.str.startswith("fallback").sum()),
                         optimized_days=int(g.threshold_status.eq("optimized").sum()),
                         predicted_up_rate=float(pred.mean())))
        if make_bins:
            bins.extend([dict(**group, **r) for r in detail])
    return pd.DataFrame(rows), pd.DataFrame(bins)


def main():
    ap = argparse.ArgumentParser(description="逐日機率校準與分類門檻研究")
    ap.add_argument("--db", nargs="+", type=Path, required=True)
    ap.add_argument("--warmup", type=int, default=60)
    ap.add_argument("--reserve", type=int, default=60)
    ap.add_argument("--lookback", type=int, default=60)
    args = ap.parse_args()
    if args.warmup < 60 or args.reserve < 1 or args.lookback < 40:
        ap.error("暖身至少60日、保留至少1日、校準回看至少40日")
    rows, stocks = [], set()
    for path in args.db:
        stock, days, probs, preds = load_stock(path)
        if stock in stocks:
            raise ValueError(f"重複股票 {stock}")
        stocks.add(stock)
        r = evaluate(stock, days, probs, preds, args.warmup, args.reserve, args.lookback)
        rows.append(r)
        print(f"[{stock}] 研究期 {r.feature_date.min()} ~ {r.feature_date.max()}；最後{args.reserve}日保留")
    rows = pd.concat(rows, ignore_index=True)
    summary, bins = summarize(rows, ["stock", "strategy", "method"], make_bins=True)
    overall, overall_bins = summarize(rows, ["strategy", "method"], make_bins=True)
    # 十基礎模型合計僅描述，不把同日不同模型視為獨立統計樣本。
    method_summary, _ = summarize(rows[rows.strategy.isin(NAMES)].assign(scope="base_models"),
                                  ["scope", "method"])
    cols = ["method","samples","accuracy","balanced_accuracy","f1","brier","log_loss","ece",
            "calibration_fallback_days","optimized_days"]
    print("\n[BASE MODEL METHODS] 十模型合計（非獨立樣本）")
    print(method_summary[cols].round(4).to_string(index=False))
    print("\n[CORE STRATEGIES] XGBoost／動態準確率／市場狀態準確率／歷史多數基準")
    print(overall[overall.strategy.isin(["xgboost","dynamic_accuracy","regime_accuracy","majority_baseline"])]
          [["strategy",*cols]].round(4).to_string(index=False))
    folder = Path("benchmark_results")
    folder.mkdir(exist_ok=True)
    out = folder / f"calibration_research_{datetime.now():%Y%m%d_%H%M%S_%f}.sqlite3"
    out.touch(exist_ok=False)
    with sqlite3.connect(out) as conn:
        for name,df in (("predictions",rows),("summary",summary),("overall_summary",overall),
                        ("method_summary",method_summary),("reliability_bins",bins),
                        ("overall_reliability_bins",overall_bins)):
            df.to_sql(name,conn,index=False,if_exists="fail")
        pd.DataFrame([dict(config_json=json.dumps(vars(args),default=str,ensure_ascii=False),
                           threshold_grid_json=json.dumps(THRESHOLDS),
                           scope="探索性研究；保留期曾觀察，非獨立測試；門檻與校準固定候選",
                           rule="逐日已知標籤；校準以歷史樣本外機率擬合；門檻以歷史逐日校準輸出調整")]).to_sql("metadata",conn,index=False)
    print(f"研究資料庫：{out.resolve()}")
    print("未重訓基礎模型、未呼叫 API、未修改來源或正式系統。")


if __name__ == "__main__":
    main()
