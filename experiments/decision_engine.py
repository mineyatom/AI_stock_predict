"""決策引擎初版：現役策略與挑戰者的逐日歷史重放。

沿用既有十模型、動態選模及三種集成策略；不重新訓練、不呼叫 API。
僅使用決策時已知的同股共同歷史，保留初始 XGBoost、切換門檻與冷卻期。
這是研究版本，不接正式預測、資料庫或排程；原始機率未校準。
"""
import argparse
from contextlib import closing
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

from experiments.model_analysis import load_history, NAMES, BASELINES
from experiments.model_selector import checked, select, metrics, VERSION as SELECTOR
from experiments.ensemble_engine import combine, METHODS, VERSION as ENSEMBLE

ROOT = Path("benchmark_results")
VERSION = "decision_engine_1"
BASE = "xgboost"
CANDIDATES = tuple(NAMES) + (SELECTOR,) + tuple(METHODS)
WARMUP = 60
LOOKBACK = 60
RECENT = 20
MIN_CLASS = 10
MIN_EXTRA_CORRECT = 3
MIN_BALANCED_GAIN = .02
BRIER_TOLERANCE = .01
COOLDOWN = 10
CONFIG = json.dumps(dict(version=VERSION, base=BASE, candidates=CANDIDATES,
    warmup=WARMUP, lookback=LOOKBACK, recent=RECENT, min_class=MIN_CLASS,
    min_extra_correct=MIN_EXTRA_CORRECT, min_balanced_gain=MIN_BALANCED_GAIN,
    brier_tolerance=BRIER_TOLERANCE, cooldown=COOLDOWN, selector=SELECTOR,
    ensemble=ENSEMBLE, probability_calibration="none"), sort_keys=True)


def candidate_outputs(history_p, history_pred, history_y, current_p, current_pred):
    """用當時可見的原始模型歷史重新產生全部候選策略，包含暖身時的退回結果。"""
    p, d = checked(current_p, current_pred)
    choice, _ = select(history_p, history_pred, history_y, p, d)
    merged, _ = combine(history_p, history_y, p, d)
    by = {r["strategy"]: r for r in merged}
    if set(by) != set(METHODS):
        raise ValueError("集成策略不完整")
    all_p = np.r_[p, choice["up_probability"], [by[m]["up_probability"] for m in METHODS]]
    all_d = np.r_[d, choice["prediction"], [by[m]["prediction"] for m in METHODS]]
    origins = dict(zip(NAMES, NAMES))
    origins[SELECTOR] = choice["selected_model"]
    origins.update({m:m for m in METHODS})
    return (*checked(all_p, all_d), origins)


def decide(history_p, history_pred, history_y, current_p, current_pred,
           champion=BASE, days_since_switch=COOLDOWN):
    """純決策：歷史為已知、日期排序的14策略矩陣；不接收當日結果。
    呼叫端持有上次現役策略及切換後經過的決策日數。
    """
    hp, hd = checked(history_p, history_pred)
    cp, cd = checked(current_p, current_pred)
    y = np.asarray(history_y)
    n = len(CANDIDATES)
    if (y.ndim != 1 or hp.shape != (len(y),n) or cp.shape != (n,)
            or not np.isin(y,[0,1]).all() or champion not in CANDIDATES
            or not isinstance(days_since_switch, (int,np.integer)) or days_since_switch < 0):
        raise ValueError("歷史矩陣、標籤或現役狀態不正確")
    hp,hd,y = hp[-LOOKBACK:],hd[-LOOKBACK:],y[-LOOKBACK:]
    old = CANDIDATES.index(champion)
    base = CANDIDATES.index(BASE)
    chosen = old
    eligible = np.zeros(n,dtype=bool)
    count = np.zeros(n,dtype=int)
    acc = np.full(n,np.nan)
    ba = np.full(n,np.nan)
    brier = np.full(n,np.nan)
    recent = np.full(n,np.nan)
    improved = np.zeros(n,dtype=int)
    worsened = np.zeros(n,dtype=int)
    reasons = ["insufficient_history"]*n
    ok = len(y) >= LOOKBACK and min((y==0).sum(),(y==1).sum()) >= MIN_CLASS
    if not ok:
        chosen = base
        reason = "fallback_insufficient_history" if len(y)<LOOKBACK else "fallback_class_balance"
        reasons = [reason]*n
    else:
        correct = hd == y[:,None]
        pos = y==1
        count = correct.sum(axis=0)
        acc = correct.mean(axis=0)
        ba = (correct[pos].mean(axis=0) + correct[~pos].mean(axis=0))/2
        brier = ((hp-y[:,None])**2).mean(axis=0)
        recent = correct[-RECENT:].mean(axis=0)
        improved = (correct & ~correct[:,[old]]).sum(axis=0)
        worsened = (~correct & correct[:,[old]]).sum(axis=0)
        for j in range(n):
            if j==old:
                reasons[j]="incumbent"
                continue
            gate = []
            if count[j]-count[old] < MIN_EXTRA_CORRECT:
                gate.append("accuracy_margin")
            if ba[j] < ba[old]+MIN_BALANCED_GAIN-1e-12 or ba[j]<=.5:
                gate.append("balanced_accuracy")
            if brier[j] > brier[old]+BRIER_TOLERANCE+1e-12:
                gate.append("brier")
            if recent[j] < recent[old]-1e-12:
                gate.append("recent_accuracy")
            # 非 XGBoost 挑戰者不能落後原始基準的方向準確率及平衡準確率。
            if j!=base and (count[j]<count[base] or ba[j]<ba[base]-1e-12):
                gate.append("xgboost_guard")
            eligible[j] = not gate
            reasons[j] = ",".join(gate) if gate else "qualified"
        candidates = np.flatnonzero(eligible)
        if len(candidates) and days_since_switch>=COOLDOWN:
            chosen = min(candidates, key=lambda j:(-count[j],-ba[j],brier[j],j))
            reason = "qualified_rollback" if chosen==base else "qualified_promotion"
        elif len(candidates):
            reason = "cooldown_hold"
        else:
            reason = "no_qualified_challenger"
    def val(x):
        return float(x) if np.isfinite(x) else None
    info = dict(previous_champion=champion, selected_strategy=CANDIDATES[chosen],
                switched=int(chosen!=old), reason=reason, history_samples=len(y),
                days_since_switch=int(days_since_switch), qualified_count=int(eligible.sum()),
                up_probability=float(cp[chosen]), prediction=int(cd[chosen]),
                historical_accuracy=val(acc[chosen]), historical_balanced_accuracy=val(ba[chosen]),
                historical_brier=val(brier[chosen]))
    details = [dict(strategy=name, selected=int(j==chosen), qualified=int(eligible[j]),
                    gate_reason=reasons[j], accuracy=val(acc[j]), balanced_accuracy=val(ba[j]),
                    brier=val(brier[j]), recent_accuracy=val(recent[j]),
                    correct=int(count[j]) if ok else None,
                    improved_vs_champion=int(improved[j]) if ok else None,
                    worsened_vs_champion=int(worsened[j]) if ok else None)
               for j,name in enumerate(CANDIDATES)]
    return info,details


def replay(stock, days, prob, pred):
    """按日產生當候選預測；候選的歷史概率不可用今日權重回算。
    先60日只產生候選，評估期間才讓決策引擎切換。
    """
    n=len(NAMES)
    y=days.actual.to_numpy(dtype=int)
    hist_p=np.empty((len(days),len(CANDIDATES)))
    hist_d=np.empty_like(hist_p,dtype=int)
    decisions=[]; details=[]; rows=[]
    champion=BASE
    last_switch=-COOLDOWN
    for i in range(len(days)):
        cutoff=days.decision_at.iloc[i]
        past=np.flatnonzero((days.decision_at<cutoff)&(days.known_at<=cutoff))
        prev=past[-120:]
        cp,cd,origins=candidate_outputs(prob[prev,:n],pred[prev,:n],y[prev],prob[i,:n],pred[i,:n])
        hist_p[i]=cp
        hist_d[i]=cd
        if i<WARMUP:
            continue
        past=past[-LOOKBACK:]
        info, score=decide(hist_p[past],hist_d[past],y[past],cp,cd,
                           champion=champion,days_since_switch=i-last_switch)
        champion=info["selected_strategy"]
        if info["switched"]:
            last_switch=i
        common=dict(stock=stock,feature_date=days.feature_date.iloc[i],
                    target_date=days.target_date.iloc[i],decision_at=cutoff.isoformat(),
                    latest_history_known_at=days.known_at.iloc[past].max().isoformat() if len(past) else None)
        decisions.append(dict(**common,**info,selected_origin=origins[champion]))
        details.extend(dict(**common,**r) for r in score)
        # 真實標籤只在決策完成後加入評估資料。
        actual=int(y[i])
        for j,name in enumerate(CANDIDATES):
            rows.append(dict(**common,strategy=name,actual=actual,prediction=int(cd[j]),up_probability=float(cp[j])))
        for j,name in enumerate(BASELINES,n):
            rows.append(dict(**common,strategy=name,actual=actual,prediction=int(pred[i,j]),up_probability=float(prob[i,j])))
        rows.append(dict(**common,strategy=VERSION,actual=actual,prediction=info["prediction"],
                         up_probability=info["up_probability"]))
    return decisions,details,rows


def paired(rows):
    """同股票、同日的正誤差異，僅描述歷史，不假設獨立樣本。"""
    frame=rows.assign(correct=rows.prediction==rows.actual)
    piv=frame.pivot(index=["stock","feature_date"],columns="strategy",values="correct")
    out=[]
    for scope,g in [("all",piv),*[(s,piv.xs(s,level="stock")) for s in piv.index.get_level_values("stock").unique()]]:
        for baseline in (BASE,SELECTOR,*METHODS,*BASELINES):
            a=g[VERSION].astype(bool)
            b=g[baseline].astype(bool)
            adv=int((a&~b).sum())
            loss=int((~a&b).sum())
            out.append(dict(scope=scope,baseline=baseline,samples=len(g),improved=adv,worsened=loss,
                            delta_accuracy_pp=100*(adv-loss)/len(g)))
    return pd.DataFrame(out)


def digest(path):
    with path.open("rb") as f:
        h=hashlib.sha256()
        for block in iter(lambda:f.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def benchmark(args):
    seen=set(); all_d=[]; all_s=[]; all_r=[]; sources=[]
    for path in args.db:
        path=path.resolve()
        # 研究快照應為已關閉的單檔 SQLite，不讀正在變更的 WAL。
        if Path(str(path)+"-wal").exists() or Path(str(path)+"-journal").exists():
            raise ValueError(f"來源仍有 WAL/Journal，請先完成並關閉研究資料庫：{path}")
        before=digest(path)
        stock,days,p,pred=load_history(path)
        if digest(path)!=before:
            raise ValueError("來源在讀取期間被修改")
        if stock in seen or len(days)<=WARMUP:
            raise ValueError("股票重複或評估資料不足")
        seen.add(stock)
        d,s,r=replay(stock,days,p,pred)
        all_d.extend(d);all_s.extend(s);all_r.extend(r)
        sources.append(dict(stock=stock,path=str(path),sha256=before))
        print(f"[{stock}] 暖身{WARMUP}日，評估 {len(d)} 日；切換 {sum(x['switched'] for x in d)} 次")
    ds, scores, rows=map(pd.DataFrame,(all_d,all_s,all_r))
    overall=metrics(rows,["strategy"])
    per=metrics(rows,["stock","strategy"])
    selection=ds.groupby(["stock","selected_strategy","reason"]).size().rename("days").reset_index()
    switches=ds[ds.switched==1].copy()
    compare=paired(rows)
    print("\n[OVERALL] 同股票日期（非獨立樣本）")
    print(overall.sort_values("accuracy",ascending=False).round(4).to_string(index=False))
    print("\n[PER STOCK] 決策、動態選模、集成與基準")
    print(per[per.strategy.isin([VERSION,BASE,SELECTOR,*METHODS,*BASELINES])].round(4).to_string(index=False))
    print("\n[SELECTION] 選擇策略與原因")
    print(selection.to_string(index=False))
    print("\n[SWITCHES] 現役策略切換")
    cols=["stock","feature_date","previous_champion","selected_strategy","reason","history_samples"]
    print(switches[cols].to_string(index=False) if len(switches) else "未觸發切換")
    print("\n[PAIRED] 相對策略的同日正誤變化")
    print(compare.round(4).to_string(index=False))
    ROOT.mkdir(exist_ok=True)
    out=ROOT/f"decision_engine_benchmark_{datetime.now():%Y%m%d_%H%M%S_%f}.sqlite3"
    out.touch(exist_ok=False)
    try:
        with closing(sqlite3.connect(out)) as c,c:
            for table,f in (("decisions",ds),("candidate_scores",scores),("predictions",rows),
                            ("summary",overall),("per_stock",per),("selection_counts",selection),
                            ("switches",switches),("paired",compare),
                            ("metadata",pd.DataFrame([dict(config_json=CONFIG,sources_json=json.dumps(sources),
                                                          mode="historical_replay")]))):
                f.to_sql(table,c,index=False,if_exists="fail")
    except Exception:
        out.unlink(missing_ok=True)
        raise
    print(f"研究資料庫：{out.resolve()}")
    print("既有歷史重放，非獨立或前瞻驗證；不改來源及正式系統。")


def main():
    ap=argparse.ArgumentParser(description="固定規則決策引擎／手動歷史研究")
    sub=ap.add_subparsers(dest="command",required=True)
    b=sub.add_parser("benchmark")
    b.add_argument("--db",nargs="+",type=Path,required=True)
    args=ap.parse_args()
    benchmark(args)


if __name__=="__main__":
    main()
