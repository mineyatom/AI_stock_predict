"""預測標籤研究：隔日漲跌幅分布、二分類錯誤分析與固定三分類對照。
原標籤維持「上漲 / 非上漲」，三分類固定 ±0.5% 為中性區。
同股票、同日、同17特徵、同訓練樣本；不依實際漲跌幅剔除評估日。
唯讀歷史 SQLite；不呼叫 API、不改正式預測或排程。
"""
import argparse
from contextlib import closing
from datetime import datetime
import json
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss, recall_score
from threadpoolctl import threadpool_limits

from ml.model_factory import FEATURES, create_model
from experiments.feature_research import load
from experiments.model_analysis import NAMES
from experiments.model_selector import metrics
from experiments.decision_engine import digest

ROOT=Path("benchmark_results")
VERSION="target_engineering_1"
STOCKS=("2330","2317","1303","1101","2603","2882")
MODELS=("logistic_regression","lightgbm")
EDGE=.005
EPS=1e-12
DAYS=60
WINDOW=30
MIN_TRAIN=252
MIN_CLASS=10
CLASSES=("down","neutral","up")


def target_frame(b):
    """只有已知的下一交易列收盤價能形成標籤；不把隔日價格放入特徵。"""
    close=pd.to_numeric(b.Close,errors="coerce")
    tomorrow=pd.to_numeric(b.Tomorrow_Close,errors="coerce")
    target=pd.to_numeric(b.Target,errors="coerce")
    flags=pd.to_numeric(b.label_ok).eq(1) & target.isin([0,1])
    valid=flags & np.isfinite(close) & np.isfinite(tomorrow) & close.gt(0) & tomorrow.gt(0)
    if (flags & ~valid).any():
        raise ValueError("已知標籤缺少有效收盤價")
    if not np.allclose(tomorrow[valid],close.shift(-1)[valid],rtol=0,atol=1e-9):
        raise ValueError("隔日收盤與下一交易列不一致")
    if not target[valid].eq((tomorrow[valid]>close[valid]).astype(int)).all():
        raise ValueError("原二元標籤與價格方向不一致")
    ret=(tomorrow/close-1).where(valid)
    tri=pd.Series(np.nan,index=b.index)
    tri.loc[valid]=np.select([ret[valid]<-EDGE-EPS,ret[valid]>EDGE+EPS],[0,2],default=1)
    # 實際漲跌幅僅作事後診斷與建構已知訓練標籤。
    delta=ret.abs()
    bucket=pd.Series(np.select([ret.eq(0),delta.le(EDGE+EPS),delta.le(.01+EPS)],
                       ["flat","0_to_0.5pct","0.5_to_1pct"],default="over_1pct"),index=b.index).where(valid)
    return target,tri,ret,bucket,valid


def plan(stock,b,pred,days):
    binary,tri,ret,bucket,valid=target_frame(b)
    dates=pd.Index(pred.feature_date.unique()).sort_values()
    if len(dates)<days or len(b)<WINDOW:
        raise ValueError(f"{stock} 回測日期不足")
    chosen=dates[-days:]
    x=b[list(FEATURES)].apply(pd.to_numeric,errors="coerce")
    finite=np.isfinite(x.to_numpy(dtype=float)).all(axis=1)&pd.to_numeric(b.features_ok).eq(1).to_numpy()
    finite &= pd.to_numeric(b.Close,errors="coerce").gt(0).to_numpy()
    common=np.r_[np.zeros(WINDOW-1,dtype=bool),
        np.convolve(finite.astype(int),np.ones(WINDOW,dtype=int),mode="valid")==WINDOW]
    eligible=(valid & pd.to_numeric(b.eligible).eq(1)).to_numpy()
    ixmap={date:i for i,date in enumerate(b.date)}
    folds=[]
    for i,date in enumerate(chosen):
        ix=ixmap[date]
        cutoff=b.decision_at.iloc[ix]
        # 不以真實報酬大小刪除任何測試日期；資料缺漏直接停止，不換新日期。
        if not common[ix] or not eligible[ix] or not b.target_known_at.iloc[ix]>cutoff:
            raise ValueError(f"{stock} {date.date()} 日期或特徵不完整")
        train=common & eligible & (b.date<date).to_numpy() & (b.target_known_at<=cutoff).to_numpy()
        y2=binary[train].astype(int).to_numpy()
        y3=tri[train].astype(int).to_numpy()
        if (len(y2)<MIN_TRAIN or min(np.bincount(y2,minlength=2))<MIN_CLASS
            or min(np.bincount(y3,minlength=3))<MIN_CLASS):
            raise ValueError(f"{stock} {date.date()} 訓練資料或類別樣本不足")
        folds.append((ix,train,y2,y3,"first_half" if i<days//2 else "second_half"))
    print(f"[{stock}] {chosen[0].date()} ~ {chosen[-1].date()} | 共同有效 {len(folds)}/{days}",flush=True)
    return x,binary,tri,ret,bucket,folds


def fit_prob(model,x,y,latest,n):
    fit=create_model(model)
    fit.fit(x,y)
    classes=np.asarray(fit.classes_,dtype=int)
    if set(classes)!=set(range(n)):
        raise ValueError("分類器缺少指定類別")
    raw=np.asarray(fit.predict_proba(latest)[0],dtype=float)
    p=np.zeros(n)
    p[classes]=raw
    if not np.isfinite(p).all() or np.any((p<0)|(p>1)) or not np.isclose(p.sum(),1,atol=1e-6):
        raise ValueError("分類機率無效")
    return p/p.sum()


def projection(p3,y2,y3):
    """將三分類映射回原二分類。
    中性區可能包含微漲、微跌、持平；以當時訓練中微漲比例估計，禁止用測試標籤。
    """
    neutral=y3==1
    q=(int(((y2==1)&neutral).sum())+1)/(int(neutral.sum())+2)
    return float(p3[2]+q*p3[1]),float(q)


def run_stock(stock,b,pred,days):
    x,binary,tri,ret,bucket,folds=plan(stock,b,pred,days)
    row=[];diag=[];labels=[]
    for i,(ix,train,y2,y3,block) in enumerate(folds,1):
        common=dict(stock=stock,feature_date=str(b.date.iloc[ix].date()),
            target_date=str(b.target_date.iloc[ix].date()),decision_at=b.decision_at.iloc[ix].isoformat(),
            last_training_target_known_at=b.loc[train,"target_known_at"].max().isoformat(),
            block=block,train_samples=len(y2),actual=int(binary.iloc[ix]),
            actual_three=int(tri.iloc[ix]),return_pct=float(ret.iloc[ix]*100),
            magnitude=bucket.iloc[ix])
        labels.append(common)
        # 現有十模型的結果，僅事後診斷各實際報酬區間。
        existing=pred[(pred.feature_date==b.date.iloc[ix])&pred.model.isin(NAMES)]
        if len(existing)!=len(NAMES) or set(existing.model)!=set(NAMES):
            raise ValueError("既有十模型樣本不完整，無法公平診斷")
        for r in existing.itertuples():
            diag.append(dict(**common,model=r.model,prediction=int(r.prediction),up_probability=float(r.up_probability)))
        prior2=(np.bincount(y2,minlength=2)+1)/(len(y2)+2)
        prior3=(np.bincount(y3,minlength=3)+1)/(len(y3)+3)
        def add(model,method,p2,p3=None,q=None):
            three_pred=int(np.argmax(p3)) if p3 is not None else None
            row.append(dict(**common,model=model,method=method,up_probability=float(p2),
                prediction=int(p2>=.5),prediction_three=three_pred,
                prob_down=float(p3[0]) if p3 is not None else None,
                prob_neutral=float(p3[1]) if p3 is not None else None,
                prob_up=float(p3[2]) if p3 is not None else None,
                neutral_up_train=q))
        add("historical_prior","binary",prior2[1])
        pp,q=projection(prior3,y2,y3)
        add("historical_prior","three_class",pp,prior3,q)
        for model in MODELS:
            p2=fit_prob(model,x.loc[train],y2,x.iloc[[ix]],2)
            p3=fit_prob(model,x.loc[train],y3,x.iloc[[ix]],3)
            pp,q=projection(p3,y2,y3)
            add(model,"binary",p2[1])
            add(model,"three_class",pp,p3,q)
        if i==1 or i%10==0 or i==len(folds):
            print(f"[{stock}] {i}/{len(folds)} | 2 模型 × 2 標籤",flush=True)
    return pd.DataFrame(row),pd.DataFrame(diag),pd.DataFrame(labels)


def three_metrics(g):
    y=g.actual_three.to_numpy(dtype=int)
    d=g.prediction_three.to_numpy(dtype=int)
    p=g[["prob_down","prob_neutral","prob_up"]].to_numpy(dtype=float)
    support=np.bincount(y,minlength=3)
    recall=recall_score(y,d,labels=[0,1,2],average=None,zero_division=0)
    return dict(samples=len(g),correct=int((y==d).sum()),accuracy=accuracy_score(y,d),
                balanced_accuracy=float(recall.mean()) if min(support)>0 else None,
                macro_f1=f1_score(y,d,labels=[0,1,2],average="macro",zero_division=0),
                multiclass_brier=float(((p-np.eye(3)[y])**2).sum(axis=1).mean()),
                log_loss=log_loss(y,p,labels=[0,1,2]),
                actual_down=int(support[0]),actual_neutral=int(support[1]),actual_up=int(support[2]),
                pred_down=int((d==0).sum()),pred_neutral=int((d==1).sum()),pred_up=int((d==2).sum()),
                recall_down=float(recall[0]) if support[0] else None,
                recall_neutral=float(recall[1]) if support[1] else None,
                recall_up=float(recall[2]) if support[2] else None)


def summarize(rows,diag,labels):
    k=["stock","feature_date","model"]
    if rows.duplicated(k+["method"]).any() or not rows.groupby(k).method.nunique().eq(2).all():
        raise ValueError("二元及三元比較日期不一致")
    if not rows.groupby(k).actual.nunique().eq(1).all() or not rows.groupby(k).actual_three.nunique().eq(1).all():
        raise ValueError("共同驗證標籤不一致")
    if not rows.groupby(k).train_samples.nunique().eq(1).all():
        raise ValueError("共同訓練樣本不一致")
    distributions=[]
    for scope,g in [("all",labels),*list(labels.groupby("stock"))]:
        for name in range(3):
            n=int((g.actual_three==name).sum())
            distributions.append(dict(scope=scope,label=CLASSES[name],samples=n,share=n/len(g)))
    # 事後真實報酬分組；不能拿來當作發布前已知門檻。
    mag=[]
    for scope,g in [("all",diag),*list(diag.groupby("stock"))]:
        for (model,bucket),f in g.groupby(["model","magnitude"]):
            mag.append(dict(scope=scope,model=model,magnitude=bucket,samples=len(f),
                            accuracy=float((f.prediction==f.actual).mean()),
                            mean_abs_return_pct=float(f.return_pct.abs().mean())))
        for bucket,f in g.groupby("magnitude"):
            mag.append(dict(scope=scope,model="all_10_models",magnitude=bucket,samples=len(f),
                            accuracy=float((f.prediction==f.actual).mean()),
                            mean_abs_return_pct=float(f.return_pct.abs().mean())))
    binary=metrics(rows,["model","method"])
    per_binary=metrics(rows,["stock","model","method"])
    triple=[];paired=[];directional=[]
    for scope,g in [("all",rows),*list(rows.groupby("stock"))]:
        for model,f in g.groupby("model"):
            a=f[f.method=="binary"].set_index(["stock","feature_date"]).sort_index()
            b=f[f.method=="three_class"].set_index(["stock","feature_date"]).sort_index()
            if not a.index.equals(b.index): raise ValueError("配對日期不同")
            triple.append(dict(scope=scope,model=model,**three_metrics(b)))
            ca=a.prediction==a.actual; cb=b.prediction==b.actual
            adv=int((cb&~ca).sum()); loss=int((ca&~cb).sum())
            paired.append(dict(scope=scope,model=model,samples=len(a),improved=adv,worsened=loss,
                               delta_accuracy_pp=100*(adv-loss)/len(a)))
            keep=b.prediction_three!=1
            # 三分類有發布方向時，直接以 down/up 和原始二分類標籤比較；
            # 同日 binary 也列出，不把真實中性日偷偷刪除。
            actual=b.actual[keep]
            dd=b.prediction_three[keep].eq(2).astype(int)
            directional.append(dict(scope=scope,model=model,days=len(b),direction_days=int(keep.sum()),
                 coverage=float(keep.mean()),
                 three_direction_accuracy=float((dd==actual).mean()) if len(actual) else None,
                 binary_same_days_accuracy=float((a.prediction[keep]==actual).mean()) if len(actual) else None))
    return (pd.DataFrame(distributions),pd.DataFrame(mag),binary,per_binary,
            pd.DataFrame(triple),pd.DataFrame(paired),pd.DataFrame(directional))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db",nargs="+",type=Path,required=True)
    ap.add_argument("--days",type=int,default=DAYS)
    args=ap.parse_args()
    if args.days<30 or len(args.db)!=len(STOCKS):
        ap.error("請提供六支固定股票，days至少30")
    frames=[];diags=[];labels=[];seen=set();sources=[]
    for path in args.db:
        path=path.resolve()
        if Path(str(path)+"-wal").exists() or Path(str(path)+"-journal").exists():
            raise ValueError("來源資料庫尚未關閉")
        sha=digest(path)
        stock,b,pred=load(path)
        if stock not in STOCKS or stock in seen or digest(path)!=sha:
            raise ValueError("來源變動、股票重複或不屬固定研究組")
        seen.add(stock)
        r,d,l=run_stock(stock,b,pred,args.days)
        frames.append(r);diags.append(d);labels.append(l)
        sources.append(dict(stock=stock,path=str(path),sha256=sha))
    rows,diag,lab=(pd.concat(f,ignore_index=True) for f in (frames,diags,labels))
    dist,mag,binary,per,three,paired,directional=summarize(rows,diag,lab)
    for name,f in (("LABEL DISTRIBUTION",dist),
                   ("HISTORICAL ERROR BY REALIZED MAGNITUDE",mag[(mag.scope=="all")&(mag.model=="all_10_models")]),
                   ("BINARY SAME TARGET",binary),("BINARY PAIRED",paired),
                   ("THREE CLASS",three),("DIRECTION COVERAGE",directional)):
        print(f"\n[{name}]");print(f.round(4).to_string(index=False))
    ROOT.mkdir(exist_ok=True)
    out=ROOT/f"target_engineering_{datetime.now():%Y%m%d_%H%M%S_%f}.sqlite3"
    out.touch(exist_ok=False)
    try:
        with closing(sqlite3.connect(out)) as c,c:
            for table,f in (("predictions",rows),("realized_magnitude_predictions",diag),("labels",lab),
                ("label_distribution",dist),("magnitude_summary",mag),("binary_summary",binary),
                ("binary_per_stock",per),("three_summary",three),("binary_paired",paired),
                ("direction_coverage",directional),("metadata",pd.DataFrame([dict(version=VERSION,
                 config_json=json.dumps(dict(edge=EDGE,window=WINDOW,min_train=MIN_TRAIN,models=MODELS,
                   days=args.days,features=FEATURES,projection="train only neutral up fraction with Laplace smoothing")),
                 sources_json=json.dumps(sources),scope="historical research, not prospective")] ))):
                f.to_sql(table,c,index=False,if_exists="fail")
    except Exception:
        out.unlink(missing_ok=True);raise
    print(f"研究資料庫：{out.resolve()}")
    print("三分類正確率不可直接與二分類比較；實際報酬分組屬事後診斷。未呼叫 API、未修改正式系統。")


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
