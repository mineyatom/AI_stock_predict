"""集成學習研究：十個原始模型 + 三個 Optuna 調校模型。
重用研究 SQLite 逐日輸出，先暖身30日再評估30日，不重訓模型。
從專案根目錄：python -m experiments.ensemble_research --db ... --tuned-db 路徑
"""
import argparse
import json
import sqlite3
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd

from experiments.regime_selection import load_stock, VALID_REGIMES
from experiments.model_analysis import NAMES, BASELINES
from experiments.calibration_research import calibrate, summarize

TUNED = ("xgboost", "lightgbm", "logistic_regression")
CANDIDATES = tuple(NAMES) + tuple("tuned_" + m for m in TUNED)
REFERENCE = ("majority_baseline", "always_non_up", "always_up")
STRATEGIES = ("base_soft", "base_weighted", "family_soft", "family_weighted",
              "topk_weighted", "topk_calibrated", "regime_topk_weighted", "regime_topk_calibrated",
              "dynamic_accuracy_base", "dynamic_brier_family")


def read_tuned(path):
    """唯讀取得搜尋結果；驗證原始/調校對照、共享參數與搜尋時間。"""
    with sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True) as c:
        r=pd.read_sql_query("SELECT * FROM predictions",c)
        best=pd.read_sql_query("SELECT * FROM best_parameters",c)
        periods=pd.read_sql_query("SELECT * FROM periods",c)
    r["stock"]=r.stock.astype(str)
    periods["stock"]=periods.stock.astype(str)
    if (set(r.model)!=set(TUNED) or set(best.model)!=set(TUNED) or best.model.duplicated().any()
            or set(r.method)!={"original","tuned"} or r.duplicated(["stock","feature_date","model","method"]).any()
            or periods.stock.duplicated().any() or set(periods.stock)!=set(r.stock)):
        raise ValueError("請指定三模型 Optuna 完整研究結果")
    for col in ("feature_date","target_date"):
        r[col]=pd.to_datetime(r[col],errors="raise").dt.strftime("%Y-%m-%d")
    for col in ("decision_at","last_training_target_known_at","parameter_selection_at"):
        r[col]=pd.to_datetime(r[col],utc=True,errors="raise")
    if (r[["decision_at","last_training_target_known_at","parameter_selection_at","feature_date","target_date"]].isna().any().any()
            or (r.last_training_target_known_at>r.decision_at).any()
            or (r.parameter_selection_at>r.decision_at).any()
            or not r.actual.isin([0,1]).all() or not r.prediction.isin([0,1]).all()
            or not r.up_probability.between(0,1).all()):
        raise ValueError("調校資料的時間或數值異常")
    dates=pd.to_datetime(best.set_index("model").selection_at,utc=True,errors="raise")
    if dates.isna().any() or dates.max()>r.decision_at.min() or not r.parameter_selection_at.eq(r.model.map(dates)).all():
        raise ValueError("參數選擇日期不一致")
    if not r.groupby(["stock","feature_date"]).size().eq(2*len(TUNED)).all():
        raise ValueError("調校模型日期不完整")
    return r,periods


def align(path,tuned,periods):
    stock,days,p,pred=load_stock(path)
    group=tuned[tuned.stock.eq(stock)].copy()
    period=periods[periods.stock.eq(stock)]
    if group.empty or len(period)!=1:
        raise ValueError(f"{stock} 缺少調校結果")
    dates=sorted(group.feature_date.unique())
    ix=np.flatnonzero(days.feature_date.isin(dates))
    if days.feature_date.iloc[ix].tolist()!=dates or np.any(np.diff(ix)!=1):
        raise ValueError(f"{stock} 調校與原始回測日期不一致或不連續")
    record=period.iloc[0]
    if (len(dates)!=int(record.evaluation_samples)
            or dates[0]!=str(record.evaluation_start) or dates[-1]!=str(record.evaluation_end)):
        raise ValueError("調校期間與記錄不一致")
    if ix[-1]>=len(days)-1:
        raise ValueError("來源資料沒有保留期")
    # 只用調校研究覆蓋期間；來源後段保留期完全不參與本次。
    d=days.iloc[ix].reset_index(drop=True)
    g=group.merge(d[["feature_date","target_date","decision_at","actual"]],
                  on="feature_date",suffixes=("","_base"),validate="many_to_one")
    if (not g.target_date.eq(g.target_date_base).all() or not g.decision_at.eq(g.decision_at_base).all()
            or not g.actual.eq(g.actual_base).all()):
        raise ValueError("調校與原始資料的標籤/決策時間不一致")
    base=g[g.method.eq("original")]
    def matrix(g,col):
        return g.pivot(index="feature_date",columns="model",values=col).loc[dates,list(TUNED)].to_numpy()
    j=[NAMES.index(m) for m in TUNED]
    if not np.allclose(matrix(base,"up_probability"),p[ix][:,j],atol=1e-10,rtol=0):
        raise ValueError("調校資料庫的原始機率與來源不一致")
    if not np.array_equal(matrix(base,"prediction"),pred[ix][:,j]):
        raise ValueError("調校資料庫的原始預測與來源不一致")
    newer=g[g.method.eq("tuned")]
    n=len(NAMES)
    return (stock,d,np.column_stack([p[ix,:n],matrix(newer,"up_probability")]),
            np.column_stack([pred[ix,:n],matrix(newer,"prediction")]).astype(int),
            p[ix,n:],pred[ix,n:].astype(int))


def family_pool(loss):
    """每個模型家族只保留一個候選，避免原始、調校版重複計票。"""
    n=len(NAMES)
    chosen=list(range(n))
    for k,name in enumerate(TUNED):
        j=NAMES.index(name);alt=n+k
        if loss[alt]<loss[j]:
            chosen[j]=alt
    return sorted(chosen)


def topk(pool,loss,k):
    return sorted(pool,key=lambda j:(loss[j],j))[:k]


def weights(loss,indices):
    w=1/np.maximum(loss[indices],1e-6)
    return w/w.sum()


def evaluate(stock,d,probs,preds,ref_p,ref_pred,warmup=30,lookback=30,
             k=3,min_regime=10,shrink=20.):
    """所有策略同一批日期；以當時已知的歷史原始機率排名。"""
    if len(d)<=warmup:
        raise ValueError("調校預測不足暖身＋評估")
    y=d.actual.to_numpy(dtype=int)
    times=d.decision_at;known=d.known_at;regime=d.regime.to_numpy()
    n=len(NAMES);rows=[]
    for i in range(warmup,len(d)):
        past=np.flatnonzero((times<times.iloc[i])&(known<=times.iloc[i]))[-lookback:]
        if len(past)<30:
            raise ValueError(f"{stock} {d.feature_date.iloc[i]} 可用調校後歷史不足30日")
        loss=((probs[past]-y[past,None])**2).mean(axis=0)
        acc=(preds[past]==y[past,None]).mean(axis=0)
        match=past[regime[past]==regime[i]] if regime[i] in VALID_REGIMES else np.array([],dtype=int)
        alpha=len(match)/(len(match)+shrink) if len(match)>=min_regime else 0.
        cond=(1-alpha)*loss+alpha*((probs[match]-y[match,None])**2).mean(axis=0) if alpha>0 else loss
        current=probs[i]
        # 每個候選以調校參數鎖定後的逐日輸出校準，不用搜尋期標籤重建舊預測。
        calibrated=[calibrate("platt",probs[past,j],y[past],current[j]) for j in range(len(CANDIDATES))]
        cal=np.array([v[0] for v in calibrated])
        fitted=np.array([v[1]=="fitted" for v in calibrated])
        common=dict(stock=stock,feature_date=d.feature_date.iloc[i],target_date=d.target_date.iloc[i],
                    decision_at=times.iloc[i].isoformat(),actual=int(y[i]),regime=str(regime[i]),
                    last_strategy_label_known_at=known.iloc[past].max().isoformat(),
                    history_samples=len(past),same_regime_samples=len(match))
        def add(name,p,chosen=(),w=None,pred=None,uses_cal=False,uses_regime=False):
            selected=list(chosen)
            rows.append(dict(**common,strategy=name,method="raw_native",
                             prediction=int(p>=.5) if pred is None else int(pred),
                             up_probability=float(p),
                             selected_models_json=json.dumps([CANDIDATES[j] for j in selected]),
                             weights_json=json.dumps([float(v) for v in w]) if w is not None else None,
                             calibrated_count=int(fitted[selected].sum()) if uses_cal else 0,
                             calibration_status=("fitted" if fitted[selected].all() else "fallback_partial") if uses_cal else "raw",
                             threshold_status="fixed",used_regime=int(uses_regime and alpha>0),
                             regime_weight=float(alpha) if uses_regime else 0.))
        for j,name in enumerate(CANDIDATES):
            add(name,current[j],[j],[1.],preds[i,j])
            add(name+"_platt",cal[j],[j],[1.],uses_cal=True)
        for name in REFERENCE:
            j=BASELINES.index(name)
            add(name,ref_p[i,j],pred=ref_pred[i,j])
        base=list(range(n))
        fam=family_pool(loss)
        group=topk(fam,loss,k)
        rgroup=topk(family_pool(cond),cond,k)
        add("base_soft",current[base].mean(),base,np.ones(len(base))/len(base))
        add("family_soft",current[fam].mean(),fam,np.ones(len(fam))/len(fam))
        for name,ids,score,reg in (("base_weighted",base,loss,False),("family_weighted",fam,loss,False),
                                   ("topk_weighted",group,loss,False),("regime_topk_weighted",rgroup,cond,True)):
            w=weights(score,ids)
            add(name,current[ids]@w,ids,w,uses_regime=reg)
        for name,ids,score,reg in (("topk_calibrated",group,loss,False),("regime_topk_calibrated",rgroup,cond,True)):
            w=weights(score,ids)
            add(name,cal[ids]@w,ids,w,uses_cal=True,uses_regime=reg)
        j=min(base,key=lambda j:(-acc[j],loss[j],j))
        add("dynamic_accuracy_base",current[j],[j],[1.],preds[i,j])
        j=min(fam,key=lambda j:(loss[j],-acc[j],j))
        add("dynamic_brier_family",current[j],[j],[1.],preds[i,j])
    return pd.DataFrame(rows)


def main():
    ap=argparse.ArgumentParser(description="原始＋調校模型集成研究")
    ap.add_argument("--db",nargs="+",required=True,type=Path)
    ap.add_argument("--tuned-db",required=True,type=Path)
    ap.add_argument("--warmup",type=int,default=30)
    ap.add_argument("--lookback",type=int,default=30)
    ap.add_argument("--top-k",type=int,default=3)
    ap.add_argument("--min-regime",type=int,default=10)
    ap.add_argument("--shrink",type=float,default=20.)
    a=ap.parse_args()
    if (min(a.warmup,a.lookback)<30 or not 1<=a.top_k<=len(NAMES)
            or not 1<=a.min_regime<=a.lookback or not np.isfinite(a.shrink) or a.shrink<=0):
        ap.error("暖身/回看至少30日；候選數、狀態門檻、收縮參數須有效")
    tuned,periods=read_tuned(a.tuned_db)
    rows=[];stocks=set()
    for path in a.db:
        stock,d,p,v,rp,rv=align(path,tuned,periods)
        if stock in stocks: raise ValueError(f"重複股票 {stock}")
        stocks.add(stock)
        r=evaluate(stock,d,p,v,rp,rv,a.warmup,a.lookback,a.top_k,a.min_regime,a.shrink)
        rows.append(r)
        print(f"[{stock}] 調校後歷史暖身 {a.warmup} 日，評估 {r.feature_date.nunique()} 日：{r.feature_date.min()} ~ {r.feature_date.max()}")
    rows=pd.concat(rows,ignore_index=True)
    summary,bins=summarize(rows,["stock","strategy"],make_bins=True)
    overall,overall_bins=summarize(rows.assign(scope="all_stock_days"),["scope","strategy"],make_bins=True)
    overview=overall[overall.strategy.isin(["xgboost","xgboost_platt","tuned_xgboost","tuned_xgboost_platt",
                                           *REFERENCE,*STRATEGIES])]
    cols=["strategy","samples","correct","accuracy","balanced_accuracy","f1","brier","log_loss","ece"]
    print("\n[OVERALL] 同日期、所有股票日合計（非獨立樣本）")
    print(overview[cols].sort_values(["accuracy","brier"],ascending=[False,True]).round(4).to_string(index=False))
    print("\n[PER STOCK] 主要策略")
    print(summary[summary.strategy.isin(overview.strategy)][["stock",*cols]].round(4).to_string(index=False))
    print("\n[REGIME] 同狀態權重啟用天數")
    print(rows[rows.strategy.eq("regime_topk_calibrated")].groupby("stock")
          .agg(samples=("strategy","size"),regime_days=("used_regime","sum")).to_string())
    out=Path("benchmark_results")/f"ensemble_research_{datetime.now():%Y%m%d_%H%M%S_%f}.sqlite3"
    out.parent.mkdir(exist_ok=True);out.touch(exist_ok=False)
    with sqlite3.connect(out) as c:
        for name,df in (("predictions",rows),("summary",summary),("overall_summary",overall),
                       ("reliability_bins",bins),("overall_reliability_bins",overall_bins)):
            df.to_sql(name,c,index=False,if_exists="fail")
        pd.DataFrame([dict(config_json=json.dumps(vars(a),default=str,ensure_ascii=False),
                           scope="探索性；僅Optuna既有評估期之後半；先前已觀察，非獨立驗證",
                           weights_rule="依事前原始Brier排名及反比權重；每個家族最多一個候選；Platt不重新排名")]).to_sql("metadata",c,index=False)
    print(f"研究資料庫：{out.resolve()}")
    print("未重訓模型、未呼叫API、未修改來源與正式系統。")


if __name__=="__main__":
    main()
