"""第二版決策引擎：逐日機率校準、同股績效比較、確認式策略切換。
沿用既有十模型與四種衍生策略的已存在回測預測；不重訓基礎模型。
只使用當時已知的標籤，保留完整預測供同日比較；品質門檻僅研究標記。
不新增特徵、不使用 API、不修改正式資料庫、原 V1 或排程。
"""
import argparse
from contextlib import closing
from datetime import datetime
import json
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from experiments.decision_engine import (
    BASE, CANDIDATES, VERSION as V1, WARMUP, candidate_outputs, digest, replay,
)
from experiments.model_analysis import load_history, NAMES, BASELINES
from experiments.model_selector import checked, metrics

VERSION = "decision_engine_2"
ROOT = Path("benchmark_results")
# 固定規則：不以本次六股歷史結果反覆搜尋參數。
LOOKBACK = 60
RECENT = 20
CAL_MIN = 30
MIN_CLASS = 10
MIN_CALIBRATED_HISTORY = 30
MIN_GAIN = 3
MIN_BA_GAIN = .02
CONFIRM = 2
COOLDOWN = 10
GATE_MIN = 20
GATE_Z = 1.96
# 原始 XGBoost 永遠保留為安全退回候選。
# 只比較各既有策略的校準版，避免加倍搜尋全部原始及校準變體。
STRATEGIES = (BASE,) + tuple("platt_" + s for s in CANDIDATES)
CONFIG = dict(version=VERSION, candidates=STRATEGIES, warmup=WARMUP,
              lookback=LOOKBACK, recent=RECENT, calibration="Platt logistic on clipped logits",
              calibration_c=.1, calibration_min=CAL_MIN, min_class=MIN_CLASS,
              min_calibrated_history=MIN_CALIBRATED_HISTORY, min_gain=MIN_GAIN,
              min_ba_gain=MIN_BA_GAIN, confirm=CONFIRM, cooldown=COOLDOWN,
              gate_min=GATE_MIN, gate_z=GATE_Z, gate="direction-specific historical reliability; diagnostic only")


def logits(p):
    p = np.clip(p, 1e-5, 1-1e-5)
    return np.log(p/(1-p))


def calibrate(hp, y, cp, cd):
    """以當時已知的過往原始機率與標籤校準；訓練資料不得包含本日結果。"""
    hp = np.asarray(hp,dtype=float)
    y = np.asarray(y)
    cp,cd = checked(cp,cd)
    if (hp.shape != (len(y),len(CANDIDATES)) or cp.shape != (len(CANDIDATES),)
            or y.ndim != 1 or not np.isin(y,[0,1]).all()
            or not np.isfinite(hp).all() or np.any((hp<0)|(hp>1))):
        raise ValueError("校準輸入無效")
    hp,y = hp[-LOOKBACK:],y[-LOOKBACK:]
    result=cp.copy()
    direction=cd.copy()
    fitted=np.zeros(len(cp),dtype=bool)
    if len(y)<CAL_MIN or min((y==0).sum(),(y==1).sum())<MIN_CLASS:
        return result,direction,fitted
    # 每個策略獨立校準；固定 C 與二元門檻，不搜尋當期最佳值。
    for j in range(len(cp)):
        if np.ptp(hp[:,j])<1e-10:
            continue
        fit=LogisticRegression(C=.1,solver="lbfgs",max_iter=1000,random_state=42)
        fit.fit(logits(hp[:,j]).reshape(-1,1),y)
        q=float(fit.predict_proba(logits(cp[j:j+1]).reshape(-1,1))[0,1])
        if not np.isfinite(q) or not 0<=q<=1:
            raise ValueError("校準機率無效")
        result[j]=q
        direction[j]=int(q>=.5)
        fitted[j]=True
    return result,direction,fitted


def assess(hp,hd,y,hfit,current_fit,champion):
    """用過去實際在各日產生的校準預測評分，不用今天的校準器回算歷史。"""
    hp,hd=checked(hp,hd)
    y=np.asarray(y)
    hfit=np.asarray(hfit,dtype=bool)
    current_fit=np.asarray(current_fit,dtype=bool)
    n=len(STRATEGIES)
    if (hp.shape!=(len(y),n) or hfit.shape!=hp.shape or current_fit.shape!=(n,)
            or champion not in STRATEGIES or not np.isin(y,[0,1]).all()):
        raise ValueError("策略歷史無效")
    hp,hd,y,hfit=hp[-LOOKBACK:],hd[-LOOKBACK:],y[-LOOKBACK:],hfit[-LOOKBACK:]
    old=STRATEGIES.index(champion)
    count=np.zeros(n,dtype=int); ba=np.full(n,np.nan); br=np.full(n,np.nan)
    recent=np.full(n,np.nan); eligible=np.zeros(n,dtype=bool)
    fitted_count=hfit.sum(axis=0)
    ok=len(y)>=LOOKBACK and min((y==0).sum(),(y==1).sum())>=MIN_CLASS
    reasons=[]
    if ok:
        correct=hd==y[:,None]
        count=correct.sum(axis=0)
        ba=(correct[y==1].mean(axis=0)+correct[y==0].mean(axis=0))/2
        br=((hp-y[:,None])**2).mean(axis=0)
        recent=correct[-RECENT:].mean(axis=0)
        for j in range(n):
            fail=[]
            if j==old:
                fail.append("incumbent")
            else:
                # 校準候選須在同一段完整60日歷史中展現穩定改善。
                if j and (not current_fit[j] or fitted_count[j]<MIN_CALIBRATED_HISTORY):
                    fail.append("calibration_history")
                if count[j]-count[old]<MIN_GAIN:
                    fail.append("accuracy_margin")
                if ba[j]<ba[old]+MIN_BA_GAIN-1e-12:
                    fail.append("balanced_gain")
                if br[j]>br[old]+1e-12:
                    fail.append("brier_worse")
                if recent[j]<recent[old]-1e-12:
                    fail.append("recent_worse")
                if j and (count[j]<count[0]+MIN_GAIN or ba[j]<max(.5,ba[0]+MIN_BA_GAIN)-1e-12
                          or br[j]>br[0]+1e-12 or recent[j]<recent[0]-1e-12):
                    fail.append("baseline_guard")
            eligible[j]=not fail
            reasons.append(",".join(fail) if fail else "qualified")
    else:
        reasons=["insufficient_history_or_class_balance"]*n
    candidates=np.flatnonzero(eligible)
    proposed=STRATEGIES[min(candidates,key=lambda j:(-count[j],-ba[j],br[j],j))] if len(candidates) else None
    details=[]
    for j,s in enumerate(STRATEGIES):
        details.append(dict(strategy=s,qualified=int(eligible[j]),gate_reason=reasons[j],
                            history_samples=len(y),calibrated_history=int(fitted_count[j]),
                            correct=int(count[j]) if ok else None,
                            balanced_accuracy=float(ba[j]) if ok else None,
                            brier=float(br[j]) if ok else None,
                            recent_accuracy=float(recent[j]) if ok else None))
    return proposed,ok,details


def choose(champion, proposed, pending, streak, days_since_switch, ok, current_fit):
    """狀態機：兩次連續合格提名、10日冷卻；必要時直接退回基準。"""
    old=champion
    if not ok or (old!=BASE and not current_fit[STRATEGIES.index(old)]):
        return BASE,None,0,"fallback_history_or_calibration"
    if proposed is None:
        return old,None,0,"no_qualified_challenger"
    if days_since_switch<COOLDOWN:
        return old,None,0,"cooldown_hold"
    streak=streak+1 if proposed==pending else 1
    if streak<CONFIRM:
        return old,proposed,streak,"await_confirmation"
    return proposed,None,0,"confirmed_rollback" if proposed==BASE else "confirmed_promotion"


def quality_gate(past_actual,past_direction,past_baseline,current_direction):
    """方向別歷史可靠性診斷；不以當日高機率或十模型共識直接放行。
    Wilson 下界只是描述性篩選，股票日有時序相關，非正式信賴區間證明。
    """
    y=np.asarray(past_actual); d=np.asarray(past_direction); base=np.asarray(past_baseline)
    if not (y.shape==d.shape==base.shape) or y.ndim!=1 or current_direction not in (0,1):
        raise ValueError("品質診斷輸入無效")
    y,d,base=y[-LOOKBACK:],d[-LOOKBACK:],base[-LOOKBACK:]
    use=d==current_direction
    n=int(use.sum())
    if not n:
        return dict(gate_pass=0,gate_reason="insufficient_direction_history",gate_samples=0,
                    gate_accuracy=None,gate_wilson_lower=None,gate_baseline_accuracy=None)
    acc=float((d[use]==y[use]).mean())
    base_acc=float((base[use]==y[use]).mean())
    z2=GATE_Z**2
    lower=(acc+z2/(2*n)-GATE_Z*np.sqrt(acc*(1-acc)/n+z2/(4*n*n)))/(1+z2/n)
    reason=("insufficient_direction_history" if n<GATE_MIN else
            "historical_skill_unconfirmed" if lower<=.5 or acc<=base_acc else "historical_skill_pass")
    return dict(gate_pass=int(reason=="historical_skill_pass"),gate_reason=reason,
                gate_samples=n,gate_accuracy=acc,gate_wilson_lower=float(lower),gate_baseline_accuracy=base_acc)


def run_stock(stock,days,prob,pred):
    # V1 完整原樣重放，供公平比較；不使用 V1 的未來輸出挑選 V2。
    _,_,v1rows=replay(stock,days,prob,pred)
    v1=pd.DataFrame(v1rows)
    v1=v1[v1.strategy.isin([V1,BASE,*BASELINES])].copy()
    n=len(days); m=len(NAMES)
    y=days.actual.to_numpy(dtype=int)
    raw=np.full((n,len(CANDIDATES)),np.nan)
    outp=np.full((n,len(STRATEGIES)),np.nan)
    outd=np.full((n,len(STRATEGIES)),-1,dtype=int)
    fitlog=np.zeros((n,len(STRATEGIES)),dtype=bool)
    issued=np.full(n,-1,dtype=int)
    champion=BASE; pending=None; streak=0; last_switch=-COOLDOWN
    decisions=[]; scores=[]; rows=[]
    for i in range(n):
        cutoff=days.decision_at.iloc[i]
        past=np.flatnonzero((days.decision_at<cutoff)&(days.known_at<=cutoff))
        if np.any(past>=i):
            raise ValueError("決策時間非遞增")
        prev=past[-120:]
        cp,cd,origins=candidate_outputs(prob[prev,:m],pred[prev,:m],y[prev],prob[i,:m],pred[i,:m])
        raw[i]=cp
        calp,cald,fitted=calibrate(raw[past[-LOOKBACK:]],y[past[-LOOKBACK:]],cp,cd)
        outp[i]=np.r_[cp[CANDIDATES.index(BASE)],calp]
        outd[i]=np.r_[cd[CANDIDATES.index(BASE)],cald]
        fitlog[i]=np.r_[True,fitted]
        if i<WARMUP:
            continue
        past=past[-LOOKBACK:]
        proposed,ok,detail=assess(outp[past],outd[past],y[past],fitlog[past],fitlog[i],champion)
        old=champion
        champion,pending,streak,reason=choose(champion,proposed,pending,streak,i-last_switch,ok,fitlog[i])
        switched=int(champion!=old)
        if switched:
            last_switch=i
        j=STRATEGIES.index(champion)
        direction=int(outd[i,j])
        p=float(outp[i,j])
        prior=past[issued[past]>=0]
        gate=quality_gate(y[prior],issued[prior],pred[prior,NAMES.index(BASE)],direction)
        issued[i]=direction
        common=dict(stock=stock,feature_date=days.feature_date.iloc[i],
                    target_date=days.target_date.iloc[i],decision_at=cutoff.isoformat(),
                    latest_history_known_at=days.known_at.iloc[past].max().isoformat() if len(past) else None)
        origin=BASE if j==0 else origins[CANDIDATES[j-1]]
        decisions.append(dict(**common,previous_champion=old,selected_strategy=champion,
                         selected_origin=origin,proposed_strategy=proposed,pending_strategy=pending,
                         confirmation_streak=streak,switched=switched,reason=reason,
                         history_samples=len(past),calibrated=int(j>0 and fitlog[i,j]),
                         up_probability=p,prediction=direction,agree_count=int((pred[i,:m]==direction).sum()),**gate))
        scores.extend(dict(**common,**r) for r in detail)
        # 僅評估使用當日標籤；每一天都保留強制分類結果與品質診斷。
        rows.append(dict(**common,strategy=VERSION,actual=int(y[i]),prediction=direction,up_probability=p))
    ds=pd.DataFrame(decisions)
    result=pd.concat([v1,pd.DataFrame(rows)],ignore_index=True)
    if len(ds)!=n-WARMUP or result.duplicated(["stock","feature_date","strategy"]).any():
        raise ValueError("同日評估樣本異常")
    if not result.groupby(["stock","feature_date"]).strategy.nunique().eq(2+1+len(BASELINES)).all():
        raise ValueError("比較策略不完整")
    if not result.groupby(["stock","feature_date"]).actual.nunique().eq(1).all():
        raise ValueError("比較標籤不一致")
    return ds,pd.DataFrame(scores),result


def evaluate(rows,ds):
    overall=metrics(rows,["strategy"])
    per=metrics(rows,["stock","strategy"])
    pivot=rows.assign(correct=rows.prediction==rows.actual).pivot(index=["stock","feature_date"],columns="strategy",values="correct")
    paired=[]
    for scope,g in [("all",pivot),*[(s,pivot.xs(s,level="stock")) for s in pivot.index.get_level_values("stock").unique()]]:
        for baseline in (V1,BASE,*BASELINES):
            a=g[VERSION]; b=g[baseline]
            gain=int((a&~b).sum()); loss=int((~a&b).sum())
            paired.append(dict(scope=scope,baseline=baseline,samples=len(g),improved=gain,worsened=loss,
                               delta_accuracy_pp=100*(gain-loss)/len(g)))
    # 診斷門檻只在相同通過日期比較，拒絕日不從全樣本主評估刪除。
    keys=["stock","feature_date"]
    merged=rows.merge(ds[keys+["gate_pass"]],on=keys,validate="many_to_one")
    gates=[]
    for scope,g in [("all",merged),*list(merged.groupby("stock"))]:
        for strategy,f in g.groupby("strategy"):
            a=f[f.gate_pass==1]; b=f[f.gate_pass==0]
            gates.append(dict(scope=scope,strategy=strategy,days=len(f),accepted=len(a),
                              coverage=len(a)/len(f),accepted_accuracy=float((a.prediction==a.actual).mean()) if len(a) else None,
                              rejected_accuracy=float((b.prediction==b.actual).mean()) if len(b) else None))
    return overall,per,pd.DataFrame(paired),pd.DataFrame(gates)


def benchmark(args):
    seen=set(); decisions=[]; details=[]; predictions=[]; sources=[]
    for path in args.db:
        path=path.resolve()
        if Path(str(path)+"-wal").exists() or Path(str(path)+"-journal").exists():
            raise ValueError("來源研究資料庫尚未關閉")
        before=digest(path)
        stock,days,p,d=load_history(path)
        if digest(path)!=before or stock in seen or len(days)<=WARMUP:
            raise ValueError("來源變更、股票重複或樣本不足")
        seen.add(stock)
        ds,sc,rs=run_stock(stock,days,p,d)
        decisions.append(ds);details.append(sc);predictions.append(rs)
        sources.append(dict(stock=stock,path=str(path),sha256=before))
        print(f"[{stock}] 評估 {len(ds)} 日 | 切換 {ds.switched.sum()} 次 | 校準選用 {ds.calibrated.sum()} 日 | 品質通過 {ds.gate_pass.sum()} 日",flush=True)
    ds,sc,rows=(pd.concat(x,ignore_index=True) for x in (decisions,details,predictions))
    overall,per,pair,gates=evaluate(rows,ds)
    counts=ds.groupby(["stock","selected_strategy","reason"]).size().rename("days").reset_index()
    switch=ds[ds.switched==1].copy()
    for name,frame in (("OVERALL",overall),("PER STOCK",per),("PAIRED",pair),
                       ("SELECTION",counts),("SWITCHES",switch[["stock","feature_date","previous_champion","selected_strategy","reason"]]),
                       ("QUALITY GATE",gates[gates.strategy.isin([BASE,V1,VERSION])])):
        print(f"\n[{name}]")
        print(frame.round(4).to_string(index=False) if len(frame) else "無資料")
    ROOT.mkdir(exist_ok=True)
    out=ROOT/f"decision_engine_v2_benchmark_{datetime.now():%Y%m%d_%H%M%S_%f}.sqlite3"
    out.touch(exist_ok=False)
    try:
        with closing(sqlite3.connect(out)) as c,c:
            for table,f in (("decisions",ds),("candidate_scores",sc),("predictions",rows),
                            ("summary",overall),("per_stock",per),("paired",pair),("gate_summary",gates),
                            ("selection_counts",counts),("switches",switch),
                            ("metadata",pd.DataFrame([dict(config_json=json.dumps(CONFIG),sources_json=json.dumps(sources),
                             scope="previously observed historical replay; not prospective evaluation")]))):
                f.to_sql(table,c,index=False,if_exists="fail")
    except Exception:
        out.unlink(missing_ok=True);raise
    print(f"研究資料庫：{out.resolve()}")
    print("校準仍可能失準；樣本非獨立。未重訓基礎模型、未呼叫 API、未修改來源及正式系統。")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db",nargs="+",type=Path,required=True)
    args=ap.parse_args()
    # 小型校準迴圈使用單執行緒，避免 BLAS 多執行緒開銷。
    with threadpool_limits(limits=1):
        benchmark(args)


if __name__=="__main__":
    main()
