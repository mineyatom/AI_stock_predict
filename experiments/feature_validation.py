"""第四步：固定特徵候選的保留期歷史驗證。
不重新篩選特徵、不調參；沿用開發期相同訓練規則及模型工廠。
只讀既有研究 SQLite；不呼叫 API、不修改正式系統。
"""
import argparse
from contextlib import closing
from datetime import datetime
import json
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

from experiments.feature_optimization import ALL, SETS, MODELS, VERSION, engineer, load, predict_one
from experiments.model_selector import metrics

ROOT = Path("benchmark_results")
# 依 2026-12-31 開發結果固定；不可根據本次保留期結果再更換。
# 趨勢組為整體探索候選，未通過開發期全域穩定性門檻。
EXTRA = {
    ("2330", "xgboost"): "plus_volume_flow",
    ("1303", "lightgbm"): "plus_range",
}
# 鴻海 LightGBM、LR 的趨勢候選已包含於全域趨勢測試。
STOCKS = ("2330", "2317", "1303")


def read_development(path):
    with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True)) as c:
        meta = pd.read_sql_query("SELECT * FROM metadata", c)
        dev = pd.read_sql_query("SELECT * FROM feature_predictions", c)
        ex = pd.read_sql_query("SELECT * FROM exclusions", c)
    if len(meta) != 1 or meta.version.iloc[0] != VERSION:
        raise ValueError("需要本次 feature_optimization_1 開發研究資料庫")
    m = meta.iloc[0]
    cfg = json.loads(m.config_json)
    if (cfg["days"] != 60 or cfg["reserve"] != 60 or set(cfg["models"]) != set(MODELS)
            or int(m.window) != 30 or int(m.min_train) != 252
            or json.loads(m.feature_sets_json) != {k:list(v) for k,v in SETS.items()}
            or set(dev.stock.astype(str)) != set(STOCKS)):
        raise ValueError("開發期設定與固定驗證協議不同")
    dev["stock"] = dev.stock.astype(str)
    if dev.duplicated(["stock","feature_date","model","feature_set"]).any():
        raise ValueError("開發期存在重複預測")
    if (set(dev.model) != set(MODELS) or set(dev.feature_set) != set(SETS)
            or not dev.groupby(["stock","feature_date"]).size().eq(len(MODELS)*len(SETS)).all()):
        raise ValueError("開發期模型或特徵組不完整")
    return cfg, dev, ex


def folds_for_holdout(stock, b, pred, dev, ex):
    dates = pd.Index(pred.feature_date.unique()).sort_values()
    if len(dates) < 120:
        raise ValueError("研究日期不足120日")
    expected_dev = dates[-120:-60]
    held = dates[-60:]
    actual_dev = set(pd.to_datetime(dev.loc[dev.stock==stock,"feature_date"]))
    if len(ex):
        actual_dev |= set(pd.to_datetime(ex.loc[ex.stock.astype(str)==stock,"feature_date"]))
    if actual_dev != set(expected_dev):
        raise ValueError(f"{stock} 開發日期與來源快照不一致，禁止替換保留期")
    finite = np.isfinite(b[list(ALL)].to_numpy(dtype=float)).all(axis=1)
    finite &= pd.to_numeric(b.features_ok).eq(1).to_numpy() & b.Close.gt(0).to_numpy()
    window = 30
    common = np.r_[np.zeros(window-1,dtype=bool),
        np.convolve(finite.astype(int), np.ones(window,dtype=int), mode="valid")==window]
    label = pd.to_numeric(b.Target,errors="coerce")
    eligible = (label.isin([0,1]) & pd.to_numeric(b.eligible).eq(1)
                & pd.to_numeric(b.label_ok).eq(1)).to_numpy()
    idx = {d:i for i,d in enumerate(b.date)}
    folds, exclusions = [], []
    for i,date in enumerate(held):
        ix = idx[date]
        if not common[ix]:
            exclusions.append(dict(stock=stock, feature_date=str(date.date()), reason="common_feature_window_missing"))
            continue
        cutoff = b.decision_at.iloc[ix]
        train = common & eligible & (b.date<date).to_numpy() & (b.target_known_at<=cutoff).to_numpy()
        y = label[train].astype(int).to_numpy()
        if len(y)<252 or len(np.unique(y))!=2 or not eligible[ix] or not b.target_known_at.iloc[ix]>cutoff:
            raise ValueError(f"{stock} {date.date()} 訓練或驗證時間不合格")
        folds.append((ix,train,y,"first_half" if i<30 else "second_half"))
    if len(folds)<48 or any(sum(f[3]==k for f in folds)<15 for k in ("first_half","second_half")):
        raise ValueError(f"{stock} 保留期共同有效樣本不足")
    print(f"[{stock}] 保留期 {held[0].date()} ~ {held[-1].date()} | 有效 {len(folds)}/60", flush=True)
    return folds,exclusions


def run_stock(stock,b,folds):
    rows=[]
    for i,(ix,train,y,block) in enumerate(folds,1):
        common=dict(stock=stock,feature_date=str(b.date.iloc[ix].date()),
            target_date=str(b.target_date.iloc[ix].date()),decision_at=b.decision_at.iloc[ix].isoformat(),
            last_training_target_known_at=b.loc[train,"target_known_at"].max().isoformat(),
            block=block,train_samples=len(y),actual=int(b.Target.iloc[ix]))
        for model in MODELS:
            names=["original","plus_trend"]
            if (stock,model) in EXTRA:
                names.append(EXTRA[(stock,model)])
            for name in names:
                cols=list(SETS[name])
                r=predict_one(model,b.loc[train,cols],y,b.iloc[[ix]][cols])
                rows.append(dict(**common,model=model,feature_set=name,
                    prediction=int(r["direction"]=="上漲"),up_probability=r["up_probability"]/100,
                    elapsed_seconds=r["elapsed_seconds"]))
        if i==1 or i%10==0 or i==len(folds):
            print(f"[{stock}] {i}/{len(folds)}",flush=True)
    return pd.DataFrame(rows)


def matched(base, candidate):
    keys=["stock","feature_date","model"]
    a=base.set_index(keys).sort_index()
    b=candidate.set_index(keys).sort_index()
    if not a.index.equals(b.index) or not a.actual.eq(b.actual).all() or not a.train_samples.eq(b.train_samples).all():
        raise ValueError("候選與基準非同股同日同模型")
    aa=metrics(a.assign(group="baseline"),["group"]).iloc[0]
    bb=metrics(b.assign(group="candidate"),["group"]).iloc[0]
    old=a.prediction==a.actual
    new=b.prediction==b.actual
    return dict(samples=len(a),base_accuracy=aa.accuracy,accuracy=bb.accuracy,
        delta_accuracy_pp=100*(bb.accuracy-aa.accuracy),
        base_balanced_accuracy=aa.balanced_accuracy,balanced_accuracy=bb.balanced_accuracy,
        base_brier=aa.brier,brier=bb.brier,delta_brier=bb.brier-aa.brier,
        base_log_loss=aa.log_loss,log_loss=bb.log_loss,
        improved=int((new&~old).sum()),worsened=int((old&~new).sum()))


def summarize(rows):
    base=rows[rows.feature_set=="original"]
    trend=rows[rows.feature_set=="plus_trend"]
    global_rows=[dict(scope="all",feature_set="plus_trend",**matched(base,trend))]
    for block in ("first_half","second_half"):
        global_rows.append(dict(scope=block,feature_set="plus_trend",
            **matched(base[base.block==block],trend[trend.block==block])))
    cells=[]
    for (stock,model),g in rows.groupby(["stock","model"]):
        a=g[g.feature_set=="original"]
        for name in g.feature_set.unique():
            if name=="original": continue
            cells.append(dict(stock=stock,model=model,feature_set=name,**matched(a,g[g.feature_set==name])))
    return pd.DataFrame(global_rows),pd.DataFrame(cells)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--development-db",type=Path,required=True)
    ap.add_argument("--db",type=Path,nargs="+",required=True)
    args=ap.parse_args()
    cfg,dev,ex=read_development(args.development_db)
    # 使用開發研究記錄的同一來源檔；不接受事後改成別的快照。
    if sorted(str(Path(x).resolve()) for x in cfg["db"]) != sorted(str(x.resolve()) for x in args.db):
        raise ValueError("來源檔路徑必須與原開發研究一致")
    frames=[]; exclusions=[]; seen=set()
    for path in args.db:
        stock,b,pred=load(path)
        if stock in seen or stock not in STOCKS: raise ValueError("股票重複或非固定候選")
        seen.add(stock)
        b=engineer(b)
        folds,exc=folds_for_holdout(stock,b,pred,dev,ex)
        frames.append(run_stock(stock,b,folds)); exclusions.extend(exc)
    if seen!=set(STOCKS): raise ValueError("需要三支固定股票")
    rows=pd.concat(frames,ignore_index=True)
    overall,cells=summarize(rows)
    print("\n[HOLDOUT TREND]"); print(overall.round(4).to_string(index=False))
    print("\n[HOLDOUT STOCK / MODEL]"); print(cells.round(4).to_string(index=False))
    ROOT.mkdir(exist_ok=True)
    out=ROOT/f"feature_validation_{datetime.now():%Y%m%d_%H%M%S_%f}.sqlite3"
    out.touch(exist_ok=False)
    try:
        with closing(sqlite3.connect(out)) as c,c:
            for tab,f in (("predictions",rows),("summary",overall),("per_stock_model",cells),
                ("exclusions",pd.DataFrame(exclusions,columns=["stock","feature_date","reason"])),
                ("metadata",pd.DataFrame([dict(version="feature_validation_1",development_db=str(args.development_db),
                    sources_json=json.dumps([str(p.resolve()) for p in args.db]),
                    fixed_candidates_json=json.dumps({"global":"plus_trend","2330/xgboost":"plus_volume_flow","1303/lightgbm":"plus_range"}),
                    scope="held out from feature development only; previously observed historical dates")]))):
                f.to_sql(tab,c,index=False,if_exists="fail")
    except Exception:
        out.unlink(missing_ok=True); raise
    print(f"研究資料庫：{out.resolve()}")
    print("歷史保留期並非全新獨立驗證；不依此自動變更正式特徵。未呼叫 API。")


if __name__=="__main__":
    main()
