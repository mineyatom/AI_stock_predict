"""市場狀態感知動態選模（研究用途）。
重用現有十模型逐日回測、既有市場狀態規則；不重新訓練基礎模型。
預設前60日暖身、中間60日探索、最後60日保留（曾經觀察，非獨立測試）。
從專案根目錄：python -m experiments.regime_selection --db 路徑
"""
import argparse
import json
import sqlite3
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, brier_score_loss, log_loss)

from experiments.model_analysis import load_history, NAMES, BASELINES
from experiments.feature_research import load, engineer

VALID_REGIMES = {"bull", "bear", "range", "high_volatility"}


def load_stock(path):
    """重用既有雙重稽核與同一市場狀態定義，不調整分類門檻。"""
    stock, days, probs, preds = load_history(path)
    audit_stock, audit, _ = load(path)
    if stock != audit_stock:
        raise ValueError("股票代號不一致")
    market = engineer(audit)[["date", "decision_at", "regime"]].copy()
    market["feature_date"] = market.date.dt.strftime("%Y-%m-%d")
    market = market.rename(columns={"decision_at": "regime_decision_at"})
    aligned = days.merge(market[["feature_date", "regime_decision_at", "regime"]],
                         on="feature_date", how="left", validate="one_to_one", sort=False)
    if (not aligned.feature_date.equals(days.feature_date)
            or not aligned.decision_at.eq(aligned.regime_decision_at).all()
            or not aligned.regime.isin(VALID_REGIMES | {"unknown"}).all()):
        raise ValueError("市場狀態日期或決策時間不一致")
    return stock, aligned, probs, preds


def rank_accuracy(acc, loss):
    """準確率優先；同分以 Brier、固定模型順序決勝。"""
    return min(range(len(acc)), key=lambda j: (-acc[j], loss[j], j))


def rank_brier(acc, loss):
    """機率誤差優先；同分以準確率、固定模型順序決勝。"""
    return min(range(len(acc)), key=lambda j: (loss[j], -acc[j], j))


def evaluate(stock, days, probs, preds, warmup=60, reserve=60, lookback=60,
             min_history=30, min_regime=15, shrink=20.0):
    """一個決策點只看該點以前、且實際結果已知的回測樣本。"""
    n = len(NAMES)
    if len(days) <= warmup + reserve:
        raise ValueError("資料不足，無法同時暖身、研究與保留時段")
    y = days.actual.to_numpy(dtype=int)
    times = days.decision_at
    known = days.known_at
    regime = days.regime.to_numpy()
    rows, audit_rows = [], []
    for i in range(warmup, len(days) - reserve):
        past = np.flatnonzero((times < times.iloc[i]) & (known <= times.iloc[i]))[-lookback:]
        if len(past) < min_history:
            # 共同日期不得只因某策略無法選模而排除。
            raise ValueError(f"{stock} {days.feature_date.iloc[i]} 可知歷史不足 {min_history} 筆")
        matched = past[regime[past] == regime[i]] if regime[i] in VALID_REGIMES else np.array([], dtype=int)
        global_acc = (preds[past, :n] == y[past, None]).mean(axis=0)
        global_loss = ((probs[past, :n] - y[past, None]) ** 2).mean(axis=0)
        local_acc = (preds[matched, :n] == y[matched, None]).mean(axis=0) if len(matched) else None
        local_loss = ((probs[matched, :n] - y[matched, None]) ** 2).mean(axis=0) if len(matched) else None

        # 同狀態樣本不足時使用整體歷史；足夠時用收縮估計避免小樣本極端排名。
        # 15筆、20筆先驗強度是預先設定的探索基準，不從測試結果選出。
        used_regime = len(matched) >= min_regime
        alpha = len(matched) / (len(matched) + shrink) if used_regime else 0.0
        conditional_acc = (1 - alpha) * global_acc + alpha * local_acc if used_regime else global_acc
        conditional_loss = (1 - alpha) * global_loss + alpha * local_loss if used_regime else global_loss

        common = dict(stock=stock, feature_date=days.feature_date.iloc[i],
                      target_date=days.target_date.iloc[i], decision_at=times.iloc[i].isoformat(),
                      last_strategy_label_known_at=known.iloc[past].max().isoformat(),
                      actual=int(y[i]), regime=str(regime[i]), history_samples=len(past),
                      same_regime_samples=len(matched))
        def add(strategy, j, matched_used=False, score=None):
            rows.append(dict(**common, strategy=strategy, selected_model=(NAMES + BASELINES)[j],
                             prediction=int(preds[i, j]), up_probability=float(probs[i, j]),
                             used_regime=int(matched_used),
                             regime_weight=float(alpha) if matched_used else 0.0,
                             selection_score=float(score) if score is not None else None))
        # 全部比較組共用相同評估日期與原始模型輸出。
        for name in NAMES + BASELINES:
            add(name, (NAMES + BASELINES).index(name))
        for name, acc, loss, method, uses in (
            ("dynamic_accuracy", global_acc, global_loss, rank_accuracy, False),
            ("dynamic_brier", global_acc, global_loss, rank_brier, False),
            ("regime_accuracy", conditional_acc, conditional_loss, rank_accuracy, used_regime),
            ("regime_brier", conditional_acc, conditional_loss, rank_brier, used_regime),
        ):
            j = method(acc, loss)
            add(name, j, uses, acc[j] if method is rank_accuracy else loss[j])
        # 儲存每個模型當日事前分數，便於追蹤選模原因。
        for j, model in enumerate(NAMES):
            audit_rows.append(dict(stock=stock, feature_date=common["feature_date"],
                                   decision_at=common["decision_at"], regime=common["regime"],
                                   last_strategy_label_known_at=common["last_strategy_label_known_at"],
                                   model=model, history_samples=len(past), same_regime_samples=len(matched),
                                   regime_weight=alpha, global_accuracy=float(global_acc[j]),
                                   global_brier=float(global_loss[j]),
                                   local_accuracy=float(local_acc[j]) if local_acc is not None else None,
                                   local_brier=float(local_loss[j]) if local_loss is not None else None,
                                   shrunk_accuracy=float(conditional_acc[j]), shrunk_brier=float(conditional_loss[j])))
    return pd.DataFrame(rows), pd.DataFrame(audit_rows)


def summarize(rows, keys):
    out = []
    for key, g in rows.groupby(keys, sort=False):
        actual, pred, prob = g.actual, g.prediction, g.up_probability
        n = len(g)
        out.append(dict(**dict(zip(keys, key)), samples=n,
                        correct=int((actual == pred).sum()), accuracy=accuracy_score(actual, pred),
                        precision=precision_score(actual, pred, zero_division=0),
                        recall=recall_score(actual, pred, zero_division=0),
                        f1=f1_score(actual, pred, zero_division=0),
                        brier=brier_score_loss(actual, prob), log_loss=log_loss(actual, prob, labels=[0,1]),
                        regime_days=int(g.used_regime.sum()),
                        small_sample=int(n < 20)))
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser(description="市場狀態感知的事前動態選模研究")
    ap.add_argument("--db", nargs="+", required=True, type=Path)
    ap.add_argument("--warmup", type=int, default=60)
    ap.add_argument("--reserve", type=int, default=60)
    ap.add_argument("--lookback", type=int, default=60)
    ap.add_argument("--min-history", type=int, default=30)
    ap.add_argument("--min-regime", type=int, default=15)
    ap.add_argument("--shrink", type=float, default=20.0)
    args = ap.parse_args()
    if (args.reserve < 1 or not 1 <= args.min_history <= min(args.warmup, args.lookback)
            or not 1 <= args.min_regime <= args.lookback or not np.isfinite(args.shrink) or args.shrink <= 0):
        ap.error("暖身、保留、回看與最小樣本須為有效正數，收縮強度須大於零")
    all_rows, all_audits, stocks = [], [], set()
    for path in args.db:
        stock, days, p, pred = load_stock(path)
        if stock in stocks:
            raise ValueError(f"重複股票 {stock}")
        stocks.add(stock)
        r, a = evaluate(stock, days, p, pred, args.warmup, args.reserve, args.lookback,
                        args.min_history, args.min_regime, args.shrink)
        all_rows.append(r)
        all_audits.append(a)
        print(f"[{stock}] 開發評估 {r.feature_date.min()} ~ {r.feature_date.max()}，"
              f"{r.feature_date.nunique()}日；最後{args.reserve}日不參與本次選模研究")
    rows = pd.concat(all_rows, ignore_index=True)
    scores = pd.concat(all_audits, ignore_index=True)
    summary = summarize(rows, ["stock", "strategy"])
    overall = summarize(rows.assign(scope="all_stock_days"), ["scope", "strategy"])
    by_regime = summarize(rows, ["stock", "regime", "strategy"])
    picks = (rows[rows.strategy.isin(["dynamic_accuracy", "dynamic_brier", "regime_accuracy", "regime_brier"])]
             .groupby(["stock", "strategy", "regime", "selected_model"], as_index=False)
             .size().rename(columns={"size": "days"}))
    relevant = ["xgboost", *BASELINES, "dynamic_accuracy", "dynamic_brier", "regime_accuracy", "regime_brier"]
    cols = ["stock", "strategy", "samples", "correct", "accuracy", "f1", "brier", "log_loss", "regime_days"]
    print("\n[PER STOCK] 每支股票同日期比較")
    print(summary[summary.strategy.isin(relevant)][cols].round(4).to_string(index=False))
    print("\n[OVERALL] 股票日合計（非獨立樣本）")
    print(overall[overall.strategy.isin(relevant)][[c for c in cols if c != "stock"]].round(4).to_string(index=False))
    print("\n[REGIME] 同狀態選模啟用天數")
    print(summary[summary.strategy.eq("regime_accuracy")][["stock", "samples", "regime_days"]].to_string(index=False))
    folder = Path("benchmark_results")
    folder.mkdir(exist_ok=True)
    out = folder / f"regime_selection_{datetime.now():%Y%m%d_%H%M%S_%f}.sqlite3"
    out.touch(exist_ok=False)
    with sqlite3.connect(out) as conn:
        for t, df in (("strategy_predictions", rows), ("selection_scores", scores),
                      ("summary", summary), ("overall_summary", overall),
                      ("regime_summary", by_regime), ("model_selection_counts", picks)):
            df.to_sql(t, conn, index=False, if_exists="fail")
        pd.DataFrame([{"config_json": json.dumps(vars(args), default=str, ensure_ascii=False),
                       "scope": "探索性逐日研究；保留期曾被觀察，不能視為獨立測試",
                       "rule": "狀態樣本不足回退整體；條件績效收縮至整體；同日答案不參與選模"}]
                     ).to_sql("metadata", conn, index=False)
    print(f"研究資料庫：{out.resolve()}")
    print("未重訓基礎模型、未呼叫API、未修改來源或正式系統。")


if __name__ == "__main__":
    main()
