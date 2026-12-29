"""研究用途：以既有逐日回測結果測試模型選擇、校準與集成。
不重新訓練基礎模型、不下載行情、不修改正式資料庫。
請從專案根目錄執行 python -m experiments.model_analysis --db 路徑。
"""
import argparse
import json
import sqlite3
from datetime import datetime
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, brier_score_loss, log_loss)
from ml.model_factory import ALL_MODEL_NAMES

NAMES = tuple(ALL_MODEL_NAMES)
BASELINES = ("majority_baseline", "always_non_up", "always_up")


def load_history(path):
    """唯讀載入；檢查同一決策日期的模型、標籤與可用時間。"""
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as con:
        meta = pd.read_sql_query("SELECT stock FROM metadata", con)
        raw = pd.read_sql_query("SELECT * FROM predictions", con)
        audit = pd.read_sql_query(
            'SELECT date, target_date, decision_at, target_known_at, Target FROM audited_features', con)
    if len(meta) != 1 or raw.empty:
        raise ValueError("缺少單一股票的完整回測結果")
    expected = set(NAMES + BASELINES)
    if set(raw.model) != expected:
        raise ValueError("請指定已完成全部十模型及基準的回測資料庫")
    for col in ("feature_date", "target_date"):
        raw[col] = pd.to_datetime(raw[col], errors="raise").dt.strftime("%Y-%m-%d")
    for col in ("decision_at", "last_training_target_known_at"):
        raw[col] = pd.to_datetime(raw[col], utc=True, errors="raise")
    for col in ("actual", "prediction", "up_probability"):
        raw[col] = pd.to_numeric(raw[col], errors="raise")
    if (raw[["feature_date", "target_date", "decision_at", "last_training_target_known_at"]].isna().any().any()
            or not raw.actual.isin([0, 1]).all() or not raw.prediction.isin([0, 1]).all()
            or not raw.up_probability.between(0, 1).all()
            or (raw.last_training_target_known_at > raw.decision_at).any()):
        raise ValueError("回測存在無效數值或訓練標籤時間")
    if raw.duplicated(["feature_date", "model"]).any():
        raise ValueError("回測日期與模型重複")
    by = raw.groupby("feature_date")
    if not by.size().eq(len(expected)).all():
        raise ValueError("各日模型數不完整")
    for col in ("target_date", "decision_at", "actual"):
        if not by[col].nunique().eq(1).all():
            raise ValueError(f"各模型的 {col} 不一致")
    days = by[["target_date", "decision_at", "actual"]].first().reset_index()
    audit["feature_date"] = pd.to_datetime(audit.date, errors="raise").dt.strftime("%Y-%m-%d")
    audit["audit_target_date"] = pd.to_datetime(audit.target_date, errors="raise").dt.strftime("%Y-%m-%d")
    audit["audit_decision_at"] = pd.to_datetime(audit.decision_at, utc=True, errors="raise")
    audit["known_at"] = pd.to_datetime(audit.target_known_at, utc=True, errors="raise")
    days = days.merge(audit[["feature_date", "audit_target_date", "audit_decision_at", "known_at", "Target"]],
                      on="feature_date", how="left", validate="one_to_one")
    days = days.sort_values("decision_at").reset_index(drop=True)
    if (days.known_at.isna().any() or days.decision_at.duplicated().any()
            or not days.target_date.eq(days.audit_target_date).all()
            or not days.decision_at.eq(days.audit_decision_at).all()
            or not days.actual.eq(days.Target).all()
            or not days.known_at.gt(days.decision_at).all()
            or not days.target_date.gt(days.feature_date).all()):
        raise ValueError("稽核日期、標籤或可知時間不一致")
    order = list(NAMES + BASELINES)
    def matrix(column):
        return raw.pivot(index="feature_date", columns="model", values=column).loc[days.feature_date, order].to_numpy()
    return str(meta.stock.iloc[0]), days, matrix("up_probability"), matrix("prediction").astype(int)


def logits(p):
    p = np.clip(p, 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


def fit_logistic(X, y, next_X):
    # 固定正則化參數；不足五筆任一類別時不擬合。
    if min(np.sum(y == 0), np.sum(y == 1)) < 5:
        return None
    fit = LogisticRegression(C=0.1, max_iter=1000, random_state=42)
    fit.fit(X, y)
    return float(fit.predict_proba(next_X)[0, 1])


def evaluate(stock, days, probs, preds, warmup, lookback, minimum):
    """每次只使用決策時已公開的過往驗證結果，禁止依當日答案選模。"""
    n = len(NAMES)
    y = days.actual.to_numpy(dtype=int)
    rows, pairwise, complement = [], [], []
    selected_days = []
    for i in range(warmup, len(days)):
        past = np.flatnonzero((days.decision_at < days.decision_at.iloc[i])
                              & (days.known_at <= days.decision_at.iloc[i]))[-lookback:]
        if len(past) < minimum:
            continue
        current = probs[i, :n]
        train_p, train_y = probs[past, :n], y[past]
        acc = (preds[past, :n] == train_y[:, None]).mean(axis=0)
        brier = ((train_p - train_y[:, None]) ** 2).mean(axis=0)
        # 準確率優先、Brier 次之、模型固定順序決勝。
        chosen = min(range(n), key=lambda j: (-acc[j], brier[j], j))
        weights = 1 / np.maximum(brier, 1e-6)
        weights /= weights.sum()
        cal, flags = [], []
        for j in range(n):
            p = fit_logistic(logits(train_p[:, j:j+1]), train_y,
                             logits(current[None, j:j+1]))
            cal.append(current[j] if p is None else p)
            flags.append(p is not None)
        stacked = fit_logistic(logits(train_p), train_y, logits(current[None, :]))
        selected_days.append(i)
        common = dict(stock=stock, feature_date=days.feature_date.iloc[i],
                      target_date=days.target_date.iloc[i],
                      decision_at=days.decision_at.iloc[i].isoformat(),
                      last_strategy_label_known_at=days.known_at.iloc[past].max().isoformat(),
                      actual=int(y[i]), history_samples=len(past))
        def add(name, p, prediction=None, selected_model=None, note=None):
            rows.append(dict(**common, strategy=name, up_probability=float(p),
                             prediction=int(p >= .5) if prediction is None else int(prediction),
                             selected_model=selected_model, note=note))
        for j, name in enumerate(NAMES + BASELINES):
            add(name, probs[i, j], preds[i, j])
        add("dynamic_accuracy", current[chosen], preds[i, chosen], NAMES[chosen])
        add("soft_voting", current.mean())
        add("weighted_voting", current @ weights,
            note=json.dumps(dict(zip(NAMES, weights.tolist()))))
        for j, name in enumerate(NAMES):
            add("calibrated_" + name, cal[j], note="已校準" if flags[j] else "樣本不足：原始機率")
        add("calibrated_soft_voting", np.mean(cal), note=f"已校準 {sum(flags)}/{n}")
        add("stacking", current.mean() if stacked is None else stacked,
            note="樣本不足：Soft Voting" if stacked is None else "已擬合")
    if not selected_days:
        raise ValueError("可用驗證日期不足；請完成較長回測，或調整研究暖身期")
    ok = preds[selected_days, :n] == y[selected_days, None]
    for a, b in combinations(range(n), 2):
        pairwise.append(dict(stock=stock, model_a=NAMES[a], model_b=NAMES[b],
                             disagree=float((preds[selected_days, a] != preds[selected_days, b]).mean()),
                             both_wrong=float((~ok[:, a] & ~ok[:, b]).mean()),
                             either_correct=float((ok[:, a] | ok[:, b]).mean())))
    correct = ok.sum(axis=1)
    for k in range(n+1):
        complement.append(dict(stock=stock, correct_models=k, days=int((correct == k).sum())))
    print(f"[{stock}] 評估 {len(selected_days)} 日；至少一模型正確（事後上限）：{(correct > 0).mean():.2%}")
    return pd.DataFrame(rows), pd.DataFrame(pairwise), pd.DataFrame(complement)


def summarize(rows):
    out = []
    for (stock, strategy), g in rows.groupby(["stock", "strategy"], sort=False):
        y, p, prob = g.actual, g.prediction, g.up_probability
        out.append(dict(stock=stock, strategy=strategy, samples=len(g),
                        accuracy=accuracy_score(y, p), precision=precision_score(y, p, zero_division=0),
                        recall=recall_score(y, p, zero_division=0), f1=f1_score(y, p, zero_division=0),
                        brier=brier_score_loss(y, prob), log_loss=log_loss(y, prob, labels=[0, 1])))
    return pd.DataFrame(out)


def main():
    parser = argparse.ArgumentParser(description="多模型策略研究：逐日選模、集成、機率校準")
    parser.add_argument("--db", nargs="+", required=True, type=Path)
    parser.add_argument("--warmup", type=int, default=120)
    parser.add_argument("--lookback", type=int, default=120)
    parser.add_argument("--min-history", type=int, default=30)
    args = parser.parse_args()
    if not 1 <= args.min_history <= min(args.warmup, args.lookback):
        parser.error("最少歷史筆數必須大於零且不超過暖身期及回看期")
    results, pairs, complements, stocks = [], [], [], set()
    for path in args.db:
        stock, days, p, pred = load_history(path)
        if stock in stocks:
            raise ValueError(f"重複股票 {stock}：請每支股票指定一份完整回測")
        stocks.add(stock)
        r, q, c = evaluate(stock, days, p, pred, args.warmup, args.lookback, args.min_history)
        results.append(r)
        pairs.append(q)
        complements.append(c)
    rows = pd.concat(results, ignore_index=True)
    summary = summarize(rows)
    print(summary.round(4).to_string(index=False))
    folder = Path("benchmark_results")
    folder.mkdir(exist_ok=True)
    output = folder / f"strategy_analysis_{datetime.now():%Y%m%d_%H%M%S_%f}.sqlite3"
    output.touch(exist_ok=False)
    with sqlite3.connect(output) as conn:
        pd.DataFrame([dict(config_json=json.dumps(vars(args), default=str, ensure_ascii=False),
                           rule="固定參數逐日驗證；各股票獨立；未重訓基礎模型")]).to_sql("metadata", conn, index=False)
        for name, df in (("strategy_predictions", rows), ("summary", summary),
                         ("pairwise", pd.concat(pairs)), ("complementarity", pd.concat(complements))):
            df.to_sql(name, conn, index=False, if_exists="fail")
    print(f"研究結果：{output.resolve()}")
    print("既有回測及正式資料庫未寫入；結果不是未來準確率保證。")


if __name__ == "__main__":
    main()
