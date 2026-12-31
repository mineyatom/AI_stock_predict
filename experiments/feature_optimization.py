"""特徵工程優化：固定四組新增特徵、共同日期 Walk-Forward、跨組穩定性診斷。
重用舊研究 SQLite 與 ML factory；不呼叫 API、不改正式系統。
研究日期與最後60日保留區間均屬曾觀察過的歷史，不是獨立驗證。
"""
import argparse
from contextlib import closing
from datetime import datetime
import json
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

from experiments.feature_research import load
from experiments.model_selector import metrics
from ml.model_factory import FEATURES, predict_one

MODELS=("xgboost","lightgbm","logistic_regression")
GROUPS={
    "plus_trend": ("mom_10","mom_60","close_ma10_ratio","close_ma60_ratio"),
    "plus_range": ("atr14_relative","overnight_gap","body_fraction","upper_wick_fraction","lower_wick_fraction"),
    "plus_volume_flow": ("volume_5_vs_previous20","signed_volume_balance10","foreign_sign10",
                         "trust_sign10","foreign_net_balance10","trust_net_balance10"),
    "plus_relative_market": ("relative_mom10","relative_mom60","market_beta20","market_corr20","us_breadth"),
}
NEW=tuple(x for cols in GROUPS.values() for x in cols)
ALL=tuple(FEATURES)+NEW
SETS={"original":tuple(FEATURES),**{k:tuple(FEATURES)+v for k,v in GROUPS.items()},"all_new":ALL}
ROOT=Path("benchmark_results")
VERSION="feature_optimization_1"


def ratio(a,b,zero_is_zero=False):
    r=a/b.where(b!=0)
    if zero_is_zero:
        r=r.mask(a.notna() & b.eq(0) & a.eq(0),0.)
    return r.replace([np.inf,-np.inf],np.nan)


def engineer(frame):
    """僅使用當日及以前的原始快照資料；滾動窗缺值不補，不用未來標籤。"""
    b=frame.copy()
    cols=list(dict.fromkeys([*FEATURES,"Open","High","Low","Close","Volume"]))
    for col in cols:
        b[col]=pd.to_numeric(b[col],errors="coerce").replace([np.inf,-np.inf],np.nan)
    o,h,l,c=[b[k].where(b[k]>0) for k in ("Open","High","Low","Close")]
    good_ohlc=(h>=o)&(h>=c)&(l<=o)&(l<=c)&(h>=l)
    o,h,l,c=[x.where(good_ohlc) for x in (o,h,l,c)]
    v=b.Volume.where(b.Volume>=0)
    ret=b.Return
    market=b.Market_Return
    for n in (10,60):
        b[f"mom_{n}"]=c/c.rolling(n+1).apply(lambda arr:arr[0],raw=True)-1
        b[f"close_ma{n}_ratio"]=c/c.rolling(n).mean()-1
        m=(1+market).where(market>-1).rolling(n).apply(np.prod,raw=True)-1
        b[f"relative_mom{n}"]=b[f"mom_{n}"]-m
    prev=c.shift(1)
    tr=pd.concat([h-l,(h-prev).abs(),(l-prev).abs()],axis=1).max(axis=1,skipna=False)
    b["atr14_relative"]=tr.rolling(14).mean()/c
    b["overnight_gap"]=o/prev-1
    span=h-l
    b["body_fraction"]=ratio(c-o,span,True)
    b["upper_wick_fraction"]=ratio(h-pd.concat([o,c],axis=1).max(axis=1,skipna=False),span,True)
    b["lower_wick_fraction"]=ratio(pd.concat([o,c],axis=1).min(axis=1,skipna=False)-l,span,True)
    b["volume_5_vs_previous20"]=ratio(v.rolling(5).mean(),v.shift(5).rolling(20).mean())-1
    b["signed_volume_balance10"]=ratio((np.sign(ret)*v).rolling(10).sum(),v.rolling(10).sum(),True)
    for prefix,col in (("foreign","Foreign_Investor"),("trust","Investment_Trust")):
        flow=b[col]
        b[prefix+"_sign10"]=np.sign(flow).rolling(10).mean()
        # 同一欄位的淨額與絕對淨額比值，不假設成交量與法人的張/股單位相同。
        b[prefix+"_net_balance10"]=ratio(flow.rolling(10).sum(),flow.abs().rolling(10).sum(),True)
    b["market_beta20"]=ratio(ret.rolling(20).cov(market),market.rolling(20).var())
    b["market_corr20"]=ret.rolling(20).corr(market)
    b["us_breadth"]=np.sign(b[["NVDA_Return","SOX_Return","QQQ_Return"]]).mean(axis=1,skipna=False)
    b[list(ALL)]=b[list(ALL)].replace([np.inf,-np.inf],np.nan)
    return b


def plan(stock,b,pred,days,reserve,window,minimum):
    dates=pd.Index(pred.feature_date.unique()).sort_values()
    if len(dates)<days+reserve:
        raise ValueError(f"{stock} 不足{days}日開發加{reserve}日保留期")
    dev=dates[:-reserve][-days:]
    idx={d:i for i,d in enumerate(b.date)}
    finite=np.isfinite(b[list(ALL)].to_numpy(dtype=float)).all(axis=1)
    finite &= pd.to_numeric(b.features_ok).eq(1).to_numpy()
    finite &= b.Close.gt(0).to_numpy()
    if len(b)<window:
        raise ValueError("快照短於視窗")
    common_ok=np.r_[np.zeros(window-1,dtype=bool),
                    np.convolve(finite.astype(int),np.ones(window,dtype=int),mode="valid")==window]
    labels=pd.to_numeric(b.Target,errors="coerce")
    eligible=(labels.isin([0,1]) & pd.to_numeric(b.eligible).eq(1) &
              pd.to_numeric(b.label_ok).eq(1)).to_numpy()
    folds=[]; exclusions=[]
    for i,date in enumerate(dev):
        ix=idx[date]
        if not common_ok[ix]:
            exclusions.append(dict(stock=stock,feature_date=str(date.date()),reason="common_feature_window_missing"))
            continue
        cutoff=b.decision_at.iloc[ix]
        train=common_ok & eligible & (b.date<date).to_numpy() & (b.target_known_at<=cutoff).to_numpy()
        y=labels[train].astype(int).to_numpy()
        if len(y)<minimum or len(np.unique(y))!=2:
            raise ValueError(f"{stock} {date.date()} 共同訓練樣本不足：{len(y)}")
        if not eligible[ix] or b.target_known_at.iloc[ix]<=cutoff:
            raise ValueError("研究日標籤或可知時間不符")
        block="first_half" if i<len(dev)//2 else "second_half"
        folds.append((ix,train,y,block))
    if len(folds)<max(1,int(np.ceil(days*.8))) or any(sum(f[3]==k for f in folds)<max(1,days//4)
            for k in ("first_half","second_half")):
        raise ValueError(f"{stock} 共同有效日期不足；先檢查缺值，不縮短比較期")
    audit=[]
    g=b[b.date<=dev[-1]]
    for col in ALL:
        v=g[col].dropna()
        audit.append(dict(stock=stock,feature=col,rows=len(g),missing=int(g[col].isna().sum()),
                          unique=int(v.nunique()),mean=v.mean(),std=v.std(),
                          development_end=str(dev[-1].date())))
    print(f"[{stock}] 開發 {dev[0].date()} ~ {dev[-1].date()} | 有效 {len(folds)}/{days} | 排除 {len(exclusions)} | 保留最後 {reserve} 日",flush=True)
    return folds,exclusions,audit


def run_stock(stock,b,folds,models):
    rows=[]
    for i,(ix,train,y,block) in enumerate(folds,1):
        cutoff=b.decision_at.iloc[ix]
        common=dict(stock=stock,feature_date=str(b.date.iloc[ix].date()),block=block,
                    target_date=str(b.target_date.iloc[ix].date()),decision_at=cutoff.isoformat(),
                    last_training_target_known_at=b.loc[train,"target_known_at"].max().isoformat(),
                    train_samples=len(y),actual=int(b.Target.iloc[ix]))
        # 每個模型、特徵組別都使用同一訓練終點；尺度由 factory 每輪 fit。
        for model in models:
            for name,features in SETS.items():
                cols=list(features)
                r=predict_one(model,b.loc[train,cols],y,b.iloc[[ix]][cols])
                rows.append(dict(**common,model=model,feature_set=name,n_features=len(cols),
                       prediction=int(r["direction"]=="上漲"),up_probability=r["up_probability"]/100,
                       elapsed_seconds=r["elapsed_seconds"]))
        if i==1 or i%10==0 or i==len(folds):
            print(f"[{stock}] {i}/{len(folds)} | {len(models)} 模型 × {len(SETS)} 特徵組",flush=True)
    return pd.DataFrame(rows)


def compare(rows,keys):
    # 各組比較相同的股票、日期、模型；總計為模型股票日，非獨立樣本。
    table=metrics(rows,[*keys,"feature_set"])
    base=table[table.feature_set=="original"].drop(columns="feature_set").rename(
        columns={k:"base_"+k for k in ["samples","correct","accuracy","balanced_accuracy","f1","brier","log_loss"]})
    if keys:
        out=table.merge(base,on=keys,validate="many_to_one")
    else:
        out=table.merge(base,how="cross",validate="many_to_one")
    if not out.samples.eq(out.base_samples).all():
        raise ValueError("特徵組樣本數不一致")
    out["delta_accuracy_pp"]=100*(out.accuracy-out.base_accuracy)
    out["delta_brier"]=out.brier-out.base_brier
    out["delta_balanced_pp"]=100*(out.balanced_accuracy-out.base_balanced_accuracy)
    return out


def summarize(rows):
    key=["stock","feature_date","model"]
    if rows.duplicated(key+["feature_set"]).any() or not rows.groupby(key).feature_set.nunique().eq(len(SETS)).all():
        raise ValueError("各組特徵的共同日期不完整")
    if not rows.groupby(key).actual.nunique().eq(1).all() or not rows.groupby(key).train_samples.nunique().eq(1).all():
        raise ValueError("共同標籤或訓練終點數不一致")
    overall=compare(rows,[])
    cell=compare(rows,["stock","model"])
    by_stock=compare(rows,["stock"])
    by_model=compare(rows,["model"])
    blocks=compare(rows,["block"])
    stable=[]
    for name in SETS:
        if name=="original": continue
        a=overall[overall.feature_set==name].iloc[0]
        g=cell[cell.feature_set==name]
        b=blocks[blocks.feature_set==name]
        wins=int((g.delta_accuracy_pp>1e-9).sum())
        # 事先固定、描述性篩選，僅作下一階段候選，不自動導入。
        good=(a.delta_accuracy_pp>=1-1e-9 and a.delta_brier<=1e-12 and
              wins>=int(np.ceil(len(g)*2/3)) and len(b)==2 and
              (b.delta_accuracy_pp>1e-9).all() and a.delta_balanced_pp>=-1e-9)
        stable.append(dict(feature_set=name,n_features=len(SETS[name]),samples=int(a.samples),
                           accuracy_pct=a.accuracy*100,delta_accuracy_pp=a.delta_accuracy_pp,
                           delta_balanced_pp=a.delta_balanced_pp,delta_brier=a.delta_brier,
                           positive_cells=wins,cells=len(g),worst_cell_pp=g.delta_accuracy_pp.min(),
                           first_half_pp=b.loc[b.block=="first_half","delta_accuracy_pp"].iloc[0],
                           second_half_pp=b.loc[b.block=="second_half","delta_accuracy_pp"].iloc[0],
                           screening="shortlist" if good else "not_qualified"))
    return overall,cell,by_stock,by_model,blocks,pd.DataFrame(stable)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db",nargs="+",type=Path,required=True)
    ap.add_argument("--days",type=int,default=60)
    ap.add_argument("--reserve",type=int,default=60)
    ap.add_argument("--models",choices=MODELS,nargs="+",default=list(MODELS))
    args=ap.parse_args()
    if args.days<20 or args.reserve<60 or len(set(args.models))!=len(args.models):
        ap.error("days至少20，reserve至少60，模型不得重複")
    window,minimum=30,252
    frames=[]; audits=[]; exclusions=[]; seen=set()
    for path in args.db:
        stock,b,pred=load(path)
        if stock in seen: raise ValueError("同一股票不得重複")
        seen.add(stock)
        b=engineer(b)
        folds,ex,au=plan(stock,b,pred,args.days,args.reserve,window,minimum)
        frames.append(run_stock(stock,b,folds,args.models))
        audits.extend(au); exclusions.extend(ex)
    rows=pd.concat(frames,ignore_index=True)
    overall,cell,by_stock,by_model,blocks,stable=summarize(rows)
    for name,table in (("OVERALL",overall),("PER STOCK / MODEL",cell),("FEATURE STABILITY",stable)):
        print(f"\n[{name}]")
        if name=="PER STOCK / MODEL":
            table=table[["stock","model","feature_set","samples","accuracy","brier","delta_accuracy_pp","delta_brier"]]
        elif name=="OVERALL":
            table=table[["feature_set","samples","accuracy","balanced_accuracy","f1","brier","log_loss","delta_accuracy_pp","delta_brier"]]
        print(table.round(4).to_string(index=False))
    ROOT.mkdir(exist_ok=True)
    out=ROOT/f"feature_optimization_{datetime.now():%Y%m%d_%H%M%S_%f}.sqlite3"
    out.touch(exist_ok=False)
    try:
        with closing(sqlite3.connect(out)) as c,c:
            for table,f in (("feature_predictions",rows),("summary",overall),("per_stock_model",cell),
                            ("per_stock",by_stock),("per_model",by_model),("time_blocks",blocks),
                            ("feature_stability",stable),("feature_audit",pd.DataFrame(audits)),
                            ("exclusions",pd.DataFrame(exclusions,columns=["stock","feature_date","reason"])),
                            ("metadata",pd.DataFrame([dict(version=VERSION,config_json=json.dumps(vars(args),default=str),
                              feature_sets_json=json.dumps(SETS),window=window,min_train=minimum,
                              scope="development; last reserve days excluded; previously observed stock dates")]))):
                f.to_sql(table,c,index=False,if_exists="fail")
    except Exception:
        out.unlink(missing_ok=True)
        raise
    print(f"研究資料庫：{out.resolve()}")
    print("保留期不參與本次研究；已曾觀察過的歷史，非獨立驗證。")
    print("未呼叫 API，未修改來源、正式預測核心或排程。")


if __name__=="__main__":
    main()
