"""融資融券特徵研究：三支開發股票、三個模型、四組特徵。
沿用原始稽核及融資融券 SQLite；共同樣本逐日訓練。
最後60日保留；不呼叫 API，不修改正式系統，不調整模型參數。
"""
import argparse
from contextlib import closing
from datetime import datetime
import json
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             brier_score_loss, log_loss)

from experiments.feature_research import load
from experiments.margin_research import FEATURES as MARGIN_FEATURES, align, digest, readonly, check_version
from ml.model_factory import FEATURES, predict_one

STOCKS = ("2330", "2317", "1303")
MODELS = ("xgboost", "lightgbm", "logistic_regression")
SETS = {
    "original": tuple(FEATURES),
    "plus_margin": tuple(FEATURES) + tuple(x for x in MARGIN_FEATURES if x.startswith("margin_")),
    "plus_short": tuple(FEATURES) + tuple(x for x in MARGIN_FEATURES if x.startswith("short_")),
    "plus_margin_short": tuple(FEATURES) + tuple(MARGIN_FEATURES),
}
DAYS, RESERVE, WINDOW, MIN_TRAIN = 60, 60, 30, 252
VERSION = "margin_benchmark_1"


def closed_hash(path):
    path = Path(path).resolve()
    if not path.is_file() or any(Path(str(path)+s).exists() for s in ("-wal", "-journal")):
        raise ValueError(f"來源不存在或尚未關閉：{path}")
    return digest(path)


def load_margin(c, stock, b):
    raw = pd.read_sql_query("SELECT date,margin_balance,short_balance,raw_json FROM raw_margin WHERE stock=?",
                            c, params=(stock,))
    raw["date"] = pd.to_datetime(raw.date, errors="raise").dt.normalize()
    if raw.empty or raw.date.isna().any() or raw.date.duplicated().any():
        raise ValueError(f"{stock} 融資融券原始紀錄異常")
    for col in ("margin_balance","short_balance"):
        x = pd.to_numeric(raw[col], errors="coerce")
        raw[col] = x.where(np.isfinite(x) & x.ge(0))
    # 以原始快照重建交易日對齊，並與已保存的稽核值核對。
    a, _ = align(b, raw)
    saved = pd.read_sql_query("SELECT * FROM aligned_margin_features WHERE stock=?", c, params=(stock,))
    saved["feature_date"] = pd.to_datetime(saved.feature_date, errors="raise").dt.normalize()
    saved = saved.sort_values("feature_date").reset_index(drop=True)
    if not saved.feature_date.equals(a.feature_date.reset_index(drop=True)):
        raise ValueError(f"{stock} 交易日期不一致")
    for col in ("decision_at", "assumed_available_at"):
        if not pd.to_datetime(saved[col], utc=True, errors="raise").equals(
                pd.to_datetime(a[col], utc=True, errors="raise").reset_index(drop=True)):
            raise ValueError(f"{stock} {col} 不一致")
    for col in ("expected_source_date", "source_date"):
        if not pd.to_datetime(saved[col], errors="raise").dt.normalize().equals(
                pd.to_datetime(a[col], errors="raise").dt.normalize().reset_index(drop=True)):
            raise ValueError(f"{stock} {col} 不一致")
    for col in (*MARGIN_FEATURES, "matched", "margin_features_ok"):
        if not np.allclose(saved[col].to_numpy(dtype=float), a[col].to_numpy(dtype=float),
                           equal_nan=True, rtol=1e-10, atol=1e-12):
            raise ValueError(f"{stock} {col} 與原始資料重建值不一致")
    b = b.copy()
    for col in MARGIN_FEATURES:
        b[col] = a[col].to_numpy()
    b["margin_source_date"] = a.source_date.to_numpy()
    return b


def plan(stock, b, pred):
    dates = pd.Index(pred.feature_date.unique()).sort_values()
    if len(dates) < DAYS+RESERVE or len(b)<WINDOW:
        raise ValueError(f"{stock} 回測日期不足")
    dev = dates[-DAYS-RESERVE:-RESERVE]
    finite = np.isfinite(b[list(SETS["plus_margin_short"])].to_numpy(dtype=float)).all(axis=1)
    finite &= pd.to_numeric(b.features_ok).eq(1).to_numpy() & b.Close.gt(0).to_numpy()
    common = np.r_[np.zeros(WINDOW-1,dtype=bool),
                   np.convolve(finite.astype(int),np.ones(WINDOW,dtype=int),mode="valid")==WINDOW]
    labels = pd.to_numeric(b.Target,errors="coerce")
    eligible = (labels.isin([0,1]) & pd.to_numeric(b.eligible).eq(1)
                & pd.to_numeric(b.label_ok).eq(1)).to_numpy()
    idx = {d:i for i,d in enumerate(b.date)}
    folds,exclusions=[],[]
    for i,date in enumerate(dev):
        ix = idx[date]
        block = "first_half" if i<DAYS//2 else "second_half"
        if not common[ix]:
            exclusions.append(dict(stock=stock,feature_date=str(date.date()),block=block,
                                   reason="common_feature_window_missing"))
            continue
        cutoff=b.decision_at.iloc[ix]
        train=common & eligible & (b.date<date).to_numpy() & (b.target_known_at<=cutoff).to_numpy()
        y=labels[train].astype(int).to_numpy()
        if len(y)<MIN_TRAIN or len(np.unique(y))!=2:
            raise ValueError(f"{stock} {date.date()} 訓練樣本不足：{len(y)}")
        if not eligible[ix] or not b.target_known_at.iloc[ix]>cutoff:
            raise ValueError(f"{stock} {date.date()} 標籤可知時間異常")
        if not b.loc[train,"margin_source_date"].lt(b.loc[train,"date"]).all() or not (
                b.margin_source_date.iloc[ix]<date):
            raise ValueError("融資融券來源日未早於特徵日期")
        folds.append((ix,train,y,block))
    if len(folds)<48 or any(sum(f[3]==k for f in folds)<15 for k in ("first_half","second_half")):
        raise ValueError(f"{stock} 共同日期不足，不更換開發區間")
    print(f"[{stock}] 開發 {dev[0].date()} ~ {dev[-1].date()} | 有效 {len(folds)}/{DAYS} | 保留最後 {RESERVE} 日",flush=True)
    return folds,exclusions


def run(stock,b,folds):
    rows=[]
    for i,(ix,train,y,block) in enumerate(folds,1):
        info=dict(stock=stock,feature_date=str(b.date.iloc[ix].date()),
                  target_date=str(b.target_date.iloc[ix].date()),
                  decision_at=b.decision_at.iloc[ix].isoformat(),
                  margin_source_date=str(b.margin_source_date.iloc[ix].date()),
                  last_training_target_known_at=b.loc[train,"target_known_at"].max().isoformat(),
                  train_samples=len(y),block=block,actual=int(b.Target.iloc[ix]))
        for model in MODELS:
            for name,features in SETS.items():
                cols=list(features)
                r=predict_one(model,b.loc[train,cols],y,b.iloc[[ix]][cols])
                p=float(r["up_probability"])/100
                if not np.isfinite(p) or not 0<=p<=1 or r["direction"] not in ("上漲","非上漲"):
                    raise ValueError("模型輸出異常")
                rows.append(dict(**info,model=model,feature_set=name,n_features=len(cols),
                                 prediction=int(r["direction"]=="上漲"),up_probability=p,
                                 elapsed_seconds=float(r["elapsed_seconds"])))
        if i==1 or i%10==0 or i==len(folds):
            print(f"[{stock}] {i}/{len(folds)} | {len(MODELS)} 模型 × {len(SETS)} 特徵組",flush=True)
    return pd.DataFrame(rows)


def scores(f):
    y,p,q=f.actual,f.prediction,f.up_probability
    return dict(accuracy=accuracy_score(y,p),
                balanced_accuracy=balanced_accuracy_score(y,p) if y.nunique()==2 else np.nan,
                f1=f1_score(y,p,zero_division=0),brier=brier_score_loss(y,q),
                log_loss=log_loss(y,q,labels=[0,1]))


def compare(base,new):
    keys=["stock","feature_date","model"]
    a,b=[f.set_index(keys).sort_index() for f in (base,new)]
    if not len(a) or not a.index.equals(b.index) or not a.index.is_unique or not (
            a.actual.eq(b.actual).all() and a.train_samples.eq(b.train_samples).all()
            and a.last_training_target_known_at.eq(b.last_training_target_known_at).all()):
        raise ValueError("基準與新特徵非相同訓練與評估樣本")
    old,new_correct=a.prediction.eq(a.actual),b.prediction.eq(b.actual)
    x,z=scores(a),scores(b)
    return dict(samples=len(a),**{"base_"+k:v for k,v in x.items()},**z,
                delta_accuracy_pp=100*(z["accuracy"]-x["accuracy"]),
                delta_balanced_pp=100*(z["balanced_accuracy"]-x["balanced_accuracy"]),
                delta_brier=z["brier"]-x["brier"],
                improved=int((new_correct&~old).sum()),worsened=int((old&~new_correct).sum()))


def summaries(rows):
    if rows.duplicated(["stock","feature_date","model","feature_set"]).any() or not (
            rows.groupby(["stock","feature_date"]).size().eq(len(MODELS)*len(SETS)).all()):
        raise ValueError("共同日期預測不完整")
    def group(keys):
        out=[]
        groups=rows.groupby(keys,sort=True) if keys else [((),rows)]
        for key,g in groups:
            key=key if isinstance(key,tuple) else (key,)
            a=g[g.feature_set=="original"]
            for name in SETS:
                out.append(dict(**dict(zip(keys,key)),feature_set=name,
                                **compare(a,g[g.feature_set==name])))
        return pd.DataFrame(out)
    overall,per,models,blocks,model_blocks=[group(k) for k in
               ([],["stock","model"],["model"],["block"],["model","block"])]
    screen=[]
    # 模型級候選必須在至少 2/3 股票有改善、前後兩半均改善，且機率品質不惡化。
    for model in MODELS:
        for name in list(SETS)[1:]:
            a=models[(models.model==model)&(models.feature_set==name)].iloc[0]
            p=per[(per.model==model)&(per.feature_set==name)]
            t=model_blocks[(model_blocks.model==model)&(model_blocks.feature_set==name)]
            first=t[t.block=="first_half"].iloc[0].delta_accuracy_pp
            second=t[t.block=="second_half"].iloc[0].delta_accuracy_pp
            wins=int(p.delta_accuracy_pp.gt(1e-9).sum())
            good=(a.delta_accuracy_pp>=1-1e-9 and a.delta_brier<=1e-12 and
                  a.delta_balanced_pp>=-1e-9 and wins>=2 and first>1e-9 and second>1e-9)
            screen.append(dict(model=model,feature_set=name,samples=int(a.samples),
                               delta_accuracy_pp=a.delta_accuracy_pp,delta_brier=a.delta_brier,
                               delta_balanced_pp=a.delta_balanced_pp,positive_stocks=wins,
                               worst_stock_pp=p.delta_accuracy_pp.min(),first_half_pp=first,
                               second_half_pp=second,screening="research_candidate" if good else "not_qualified"))
    return overall,per,models,blocks,model_blocks,pd.DataFrame(screen)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--margin-db",type=Path,required=True)
    args=ap.parse_args()
    margin_path=args.margin_db.resolve()
    margin_hash=closed_hash(margin_path)
    frames,exclusions,sources=[],[],[]
    with closing(readonly(margin_path)) as c:
        check_version(c)
        saved={s:(p,h,f) for s,p,h,f in c.execute("SELECT stock,source_path,sha256,fetched_at FROM sources")}
        # 預先驗證所有開發來源；不使用其餘三支股票結果選候選。
        prepared=[]
        for stock in STOCKS:
            if stock not in saved or not saved[stock][2]:
                raise ValueError(f"{stock} 尚未完成融資融券下載")
            path,sha,_=saved[stock]
            path=Path(path).resolve()
            if closed_hash(path)!=sha:
                raise ValueError(f"{stock} 原始回測檔已變更，禁止更換快照")
            symbol,b,pred=load(path)
            if symbol!=stock or closed_hash(path)!=sha:
                raise ValueError(f"{stock} 來源快照不一致")
            b=load_margin(c,stock,b)
            folds,ex=plan(stock,b,pred)
            prepared.append((stock,b,folds))
            exclusions.extend(ex)
            sources.append(dict(stock=stock,path=str(path),sha256=sha))
    if closed_hash(margin_path)!=margin_hash:
        raise ValueError("融資融券資料庫已變更")
    for stock,b,folds in prepared:
        frames.append(run(stock,b,folds))
    if closed_hash(margin_path)!=margin_hash or any(closed_hash(x["path"])!=x["sha256"] for x in sources):
        raise ValueError("執行期間來源資料庫已變更")
    rows=pd.concat(frames,ignore_index=True)
    overall,per,models,blocks,model_blocks,screen=summaries(rows)
    cols=["feature_set","samples","base_accuracy","accuracy","delta_accuracy_pp",
          "balanced_accuracy","base_brier","brier","delta_brier","improved","worsened"]
    for name,tab in (("OVERALL",overall[cols]),("BY MODEL",models[["model",*cols]]),
                     ("PER STOCK / MODEL",per[["stock","model",*cols]]),("SCREENING",screen)):
        print(f"\n[{name}]")
        print(tab.round(4).to_string(index=False))
    root=Path("benchmark_results")
    root.mkdir(exist_ok=True)
    out=root/f"margin_benchmark_{datetime.now():%Y%m%d_%H%M%S_%f}.sqlite3"
    out.touch(exist_ok=False)
    try:
        with closing(sqlite3.connect(out)) as c:
            for name,frame in (("predictions",rows),("summary",overall),("per_stock_model",per),
                    ("per_model",models),("time_blocks",blocks),("model_time_blocks",model_blocks),
                    ("screening",screen),("exclusions",pd.DataFrame(exclusions,
                     columns=["stock","feature_date","block","reason"])),
                    ("metadata",pd.DataFrame([dict(version=VERSION,margin_db=str(margin_path),
                     margin_sha256=margin_hash,sources_json=json.dumps(sources),
                     config_json=json.dumps(dict(stocks=STOCKS,models=MODELS,sets=SETS,days=DAYS,
                         reserve=RESERVE,window=WINDOW,min_train=MIN_TRAIN)),
                     scope="開發期歷史重放；保留期與另外三股不參與篩選；非前瞻驗證")]))):
                frame.to_sql(name,c,index=False,if_exists="fail")
    except Exception:
        out.unlink(missing_ok=True)
        raise
    print(f"研究資料庫：{out.resolve()}")
    print("未呼叫 API，未修改來源與正式系統。研究樣本非獨立，未通過不代表資料沒有任何價值。")


if __name__=="__main__":
    main()
