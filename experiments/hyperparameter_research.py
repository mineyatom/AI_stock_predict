"""Optuna 超參數搜尋研究（不修改正式預測模型）。
各股票使用共同候選參數；沿用原始17特徵、已稽核的逐日訓練終點。
搜尋期與開發評估期分離，最後60日保留（曾觀察，非獨立驗證）。
從專案根目錄：python -m experiments.hyperparameter_research --db 路徑
"""
import argparse
import json
import sqlite3
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, brier_score_loss, log_loss

from experiments.feature_research import load
from ml.model_factory import create_model
from ml.sequence_pipeline import prepare_trial

MODELS = ("xgboost", "lightgbm", "logistic_regression")
DEFAULTS = {
    "xgboost": dict(n_estimators=150, max_depth=5, learning_rate=.05,
                    min_child_weight=1, subsample=1., colsample_bytree=1., reg_lambda=1.),
    "lightgbm": dict(n_estimators=150, max_depth=5, learning_rate=.05,
                     min_child_samples=20, colsample_bytree=1., reg_lambda=0.),
    "logistic_regression": dict(C=1.),
}


def suggest(trial, name):
    if name == "logistic_regression":
        return {"C": trial.suggest_float("C", .01, 10., log=True)}
    p = dict(n_estimators=trial.suggest_categorical("n_estimators", [80, 120, 150, 200]),
             max_depth=trial.suggest_int("max_depth", 2, 5),
             learning_rate=trial.suggest_float("learning_rate", .015, .15, log=True),
             colsample_bytree=trial.suggest_categorical("colsample_bytree", [.7, .85, 1.]))
    if name == "xgboost":
        p.update(min_child_weight=trial.suggest_int("min_child_weight", 1, 5),
                 subsample=trial.suggest_categorical("subsample", [.7, .85, 1.]),
                 reg_lambda=trial.suggest_float("reg_lambda", .1, 10., log=True))
    elif name == "lightgbm":
        p.update(min_child_samples=trial.suggest_categorical("min_child_samples", [10, 20, 30, 40]),
                 reg_lambda=trial.suggest_categorical("reg_lambda", [0., .1, 1., 5.]))
    else:
        raise ValueError("不支援的模型")
    return p


def configured_model(name, params):
    """以目前正式研究 factory 建模，僅改候選參數。"""
    model = create_model(name)
    p = dict(params)
    if name == "logistic_regression":
        p = {"logisticregression__"+k: v for k,v in p.items()}
    if name == "lightgbm":
        p["num_leaves"] = min(31, 2**p["max_depth"]-1)
    return model.set_params(**p)


def partition(path, search_block, eval_days, reserve, models):
    stock, audit, pred = load(path)
    dates = pd.Index(pred.feature_date.unique()).sort_values()
    if len(dates) < search_block + eval_days + reserve:
        raise ValueError(f"{stock} 回測樣本不足，需搜尋、評估及保留期")
    dev_end = len(dates)-reserve
    eval_dates = dates[dev_end-eval_days:dev_end]
    search_dates = dates[dev_end-eval_days-search_block:dev_end-eval_days]
    lookup = audit.set_index("date")
    # 共同評估日期且原始模型完整；不得因某個候選參數成績不好而跳過。
    subset = pred[pred.model.isin(models) & pred.feature_date.isin(search_dates.union(eval_dates))]
    if not subset.groupby("feature_date").size().reindex(search_dates.union(eval_dates)).eq(len(models)).all():
        raise ValueError(f"{stock} 回測模型或日期不完整")
    return dict(stock=stock, audit=audit, lookup=lookup, pred=pred, search_dates=search_dates,
                eval_dates=eval_dates, first_eval=lookup.loc[eval_dates[0], "decision_at"])


def make_folds(item, dates, models, window, minimum, phase):
    audit, stock = item["audit"], item["stock"]
    by_date = {d:i for i,d in enumerate(audit.date)}
    raw = item["pred"].set_index(["feature_date", "model"])
    result = []
    for date in dates:
        ix = by_date[date]
        d = prepare_trial(audit, window=window, minimum=minimum, end_index=ix)
        row = audit.iloc[ix]
        actual = int(row.Target)
        if actual not in (0,1) or row.target_known_at <= d.decision_at or d.last_label_known_at > d.decision_at:
            raise ValueError("訓練時間或標籤異常")
        if d.feature_date != date:
            raise ValueError("回測日期不一致")
        baselines = {}
        for model in models:
            r = raw.loc[(date, model)]
            if int(r.train_samples) != len(d.y) or int(r.actual) != actual:
                raise ValueError(f"{stock} {date} 訓練樣本與原始回測不一致；請核對 window/min-train")
            if pd.Timestamp(r.last_training_target_known_at) != d.last_label_known_at:
                raise ValueError("原始回測最後已知標籤時間不一致")
            baselines[model]=(int(r.prediction), float(r.up_probability))
        result.append(dict(stock=stock, phase=phase, date=date, target_date=row.target_date,
                           decision=d.decision_at, known=row.target_known_at,
                           last_known=d.last_label_known_at, X=d.X, y=d.y, latest=d.latest,
                           actual=actual, baselines=baselines))
    return result


def plan(paths, search_block, search_days, eval_days, reserve, models, window, minimum):
    items=[partition(p,search_block,eval_days,reserve,models) for p in paths]
    if len({i["stock"] for i in items}) != len(items):
        raise ValueError("每支股票只允許一份資料庫")
    # 共用參數：所有搜尋標籤都必須在最早任一股票的第一個評估決策截點前已知。
    cutoff=min(i["first_eval"] for i in items)
    search, test, period=[],[],[]
    for item in items:
        eligible=item["search_dates"]
        eligible=eligible[item["lookup"].loc[eligible,"target_known_at"].le(cutoff).to_numpy()]
        if len(eligible)<search_days:
            raise ValueError(f"{item['stock']} 已知搜尋日期不足；請降低 --search-days")
        chosen=eligible[np.linspace(0,len(eligible)-1,search_days,dtype=int)]
        s=make_folds(item,chosen,models,window,minimum,"search")
        e=make_folds(item,item["eval_dates"],models,window,minimum,"evaluation")
        search.extend(s);test.extend(e)
        period.append(dict(stock=item["stock"],search_samples=len(s),evaluation_samples=len(e),
                           search_start=str(chosen[0].date()),search_end=str(chosen[-1].date()),
                           evaluation_start=str(item["eval_dates"][0].date()),
                           evaluation_end=str(item["eval_dates"][-1].date()),
                           first_evaluation_decision=item["first_eval"].isoformat(),
                           shared_search_cutoff=cutoff.isoformat()))
        print(f"[{item['stock']}] 搜尋 {len(s)} 日、評估 {len(e)} 日、保留 {reserve} 日",flush=True)
    if any(f["known"]>cutoff for f in search):
        raise AssertionError("搜尋標籤超過共同評估截點")
    return search,test,pd.DataFrame(period)


def predict(name,params,fold):
    model=configured_model(name,params)
    model.fit(fold["X"],fold["y"])
    classes=list(model.classes_)
    if set(classes)!={0,1}:
        raise ValueError("模型未提供二元機率")
    p=float(model.predict_proba(fold["latest"])[0,classes.index(1)])
    if not np.isfinite(p) or not 0<=p<=1:
        raise ValueError("模型機率異常")
    return int(p>=.5),p


def objective(name,params,search):
    """只接受搜尋資料；固定以平均 Brier Score 作為目標。"""
    losses=[]
    for fold in search:
        _,p=predict(name,params,fold)
        losses.append((p-fold["actual"])**2)
    return float(np.mean(losses))


def tune(name,search,n_trials,seed):
    import optuna
    study=optuna.create_study(direction="minimize",sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=3))
    # 第一個 trial 固定為原始參數；不因評估結果決定是否採用。
    study.enqueue_trial(DEFAULTS[name])
    def run(trial):
        return objective(name,suggest(trial,name),search)
    t=perf_counter()
    study.optimize(run,n_trials=n_trials,n_jobs=1,show_progress_bar=False)
    rows=[dict(model=name,trial=t.number,state=t.state.name,
               brier=t.value,params_json=json.dumps(t.params,ensure_ascii=False),
               elapsed_seconds=t.duration.total_seconds() if t.duration else None)
          for t in study.trials]
    print(f"[{name}] 搜尋最佳 Brier={study.best_value:.5f}，耗時 {perf_counter()-t:.1f} 秒",flush=True)
    return study.best_params,float(study.best_value),pd.DataFrame(rows)


def compare(name,params,test,selection_at):
    rows=[]
    for fold in test:
        if selection_at>fold["decision"]:
            raise AssertionError("參數選擇時間晚於評估決策")
        native,p0=fold["baselines"][name]
        label,p1=predict(name,params,fold)
        common=dict(stock=fold["stock"],model=name,feature_date=str(fold["date"].date()),
                    target_date=str(fold["target_date"].date()),decision_at=fold["decision"].isoformat(),
                    last_training_target_known_at=fold["last_known"].isoformat(),
                    parameter_selection_at=selection_at.isoformat(),actual=fold["actual"],
                    train_samples=len(fold["y"]))
        for method,pred,p in (("original",native,p0),("tuned",label,p1)):
            rows.append(dict(**common,method=method,prediction=pred,up_probability=p))
    return pd.DataFrame(rows)


def summarize(rows,keys):
    result=[]
    for key,g in rows.groupby(keys,sort=False):
        a,p,prob=g.actual,g.prediction,g.up_probability
        result.append(dict(**dict(zip(keys,key)),samples=len(g),correct=int((a==p).sum()),
                           accuracy=accuracy_score(a,p),
                           balanced_accuracy=balanced_accuracy_score(a,p) if a.nunique()==2 else None,
                           f1=f1_score(a,p,zero_division=0),brier=brier_score_loss(a,prob),
                           log_loss=log_loss(a,prob,labels=[0,1])))
    return pd.DataFrame(result)


def main():
    ap=argparse.ArgumentParser(description="Optuna 時序超參數搜尋")
    ap.add_argument("--db",nargs="+",required=True,type=Path)
    ap.add_argument("--models",nargs="+",choices=MODELS,default=list(MODELS))
    ap.add_argument("--trials",type=int,default=8)
    ap.add_argument("--search-block",type=int,default=60)
    ap.add_argument("--search-days",type=int,default=20)
    ap.add_argument("--eval-days",type=int,default=60)
    ap.add_argument("--reserve",type=int,default=60)
    ap.add_argument("--window",type=int,default=30)
    ap.add_argument("--min-train",type=int,default=252)
    ap.add_argument("--seed",type=int,default=42)
    args=ap.parse_args()
    if (not 1<=args.search_days<=args.search_block or min(args.eval_days,args.reserve,args.trials)<1
            or args.window<2 or args.min_train<60 or len(set(args.models))!=len(args.models)):
        ap.error("搜尋、評估、保留與模型參數無效")
    try:
        import optuna
    except ImportError:
        ap.error("缺少 Optuna，請在 stock_ai 環境執行 python -m pip install optuna")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    search,test,period=plan(args.db,args.search_block,args.search_days,args.eval_days,
                            args.reserve,args.models,args.window,args.min_train)
    chosen_at=max(f["known"] for f in search)
    records,params_rows=[],[]
    # 所有模型的搜尋先全部完成，之後才計算評估期結果。
    for name in args.models:
        params,brier,trials=tune(name,search,args.trials,args.seed)
        records.append(trials)
        params_rows.append(dict(model=name,params_json=json.dumps(params,ensure_ascii=False),
                                search_brier=brier,selection_at=chosen_at.isoformat()))
    rows=pd.concat([compare(r["model"],json.loads(r["params_json"]),test,chosen_at)
                    for r in params_rows],ignore_index=True)
    summary=summarize(rows,["stock","model","method"])
    overall=summarize(rows.assign(scope="all_stock_days"),["scope","model","method"])
    print("\n[BEST PARAMETERS] 搜尋期固定結果")
    print(pd.DataFrame(params_rows).to_string(index=False))
    print("\n[OVERALL] 評估期（每模型相同股票日期；非獨立樣本）")
    print(overall.round(4).to_string(index=False))
    print("\n[PER STOCK]")
    print(summary.round(4).to_string(index=False))
    folder=Path("benchmark_results");folder.mkdir(exist_ok=True)
    out=folder/f"hyperparameter_research_{datetime.now():%Y%m%d_%H%M%S_%f}.sqlite3"
    out.touch(exist_ok=False)
    with sqlite3.connect(out) as con:
        for name,df in (("trials",pd.concat(records,ignore_index=True)),("best_parameters",pd.DataFrame(params_rows)),
                        ("predictions",rows),("summary",summary),("overall_summary",overall),("periods",period)):
            df.to_sql(name,con,index=False,if_exists="fail")
        pd.DataFrame([dict(config_json=json.dumps(vars(args),default=str,ensure_ascii=False),
                           objective="mean Brier on search folds; shared params across stocks",
                           scope="探索性研究；評估期與保留期早已部分觀察，非獨立最終測試；不調整正式模型")]).to_sql("metadata",con,index=False)
    print(f"研究資料庫：{out.resolve()}")
    print("來源回測與正式系統未修改；未呼叫 API。")


if __name__=="__main__":
    main()
