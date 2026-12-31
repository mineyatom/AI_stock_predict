"""第五步：預測品質門檻（允許不發布方向），沿用固定決策引擎。
唯讀歷史重放，不重訓、不呼叫 API、不接正式排程。
原始機率非校準後正確率；共識不代表必然正確。
"""
import argparse
from contextlib import closing
from datetime import datetime
import json
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd
from experiments.decision_engine import replay, VERSION as DECISION, WARMUP
from experiments.model_analysis import load_history, NAMES
from experiments.model_selector import checked, metrics

ROOT=Path("benchmark_results")
VERSION="prediction_gate_1"
# 固定工程假設，不對本次歷史結果搜尋最佳門檻。
MIN_RAW=.60
MIN_AGREE=7
MIN_HISTORY=60


def gate(up_probability, prediction, model_predictions, history_samples, decision_reason):
    """只接收決策當時已有的資訊；不接收當日標籤。"""
    p,d=checked(np.asarray(up_probability),np.asarray(prediction))
    raw=np.asarray(model_predictions)
    if raw.shape!=(len(NAMES),) or len(NAMES)!=10 or not np.isin(raw,[0,1]).all():
        raise ValueError("需要完整十模型二元方向")
    direction=int(d)
    confidence=float(p if direction==1 else 1-p)
    votes=int((raw==direction).sum())
    reasons=[]
    if history_samples<MIN_HISTORY or str(decision_reason).startswith("fallback_"):
        reasons.append("insufficient_history")
    if confidence<MIN_RAW-1e-12:
        reasons.append("low_raw_probability")
    if votes<MIN_AGREE:
        reasons.append("low_consensus")
    accepted=not reasons
    return dict(accepted=int(accepted),gate_reason="accepted" if accepted else ",".join(reasons),
        output_direction=("上漲" if direction==1 else "非上漲") if accepted else "暫不發布方向",
        raw_direction_probability=confidence,agree_count=votes,model_count=len(raw))


def run_stock(stock,days,prob,pred):
    decisions,_,records=replay(stock,days,prob,pred)
    out=[]
    lookup={str(d):i for i,d in enumerate(days.feature_date)}
    for r in decisions:
        i=lookup[r["feature_date"]]
        g=gate(r["up_probability"],r["prediction"],pred[i,:len(NAMES)],r["history_samples"],r["reason"])
        # 完成門檻判斷之後才加上真實值及基準供評估。
        out.append(dict(**r,**g,actual=int(days.actual.iloc[i]),
                        baseline_prediction=int(pred[i,NAMES.index("xgboost")]),
                        baseline_probability=float(prob[i,NAMES.index("xgboost")])))
    if len(out)!=len(days)-WARMUP: raise ValueError("決策重放資料不完整")
    return pd.DataFrame(out)


def stat(g):
    accepted=g[g.accepted==1]
    rejected=g[g.accepted==0]
    def accuracy(f,col):
        return float((f[col]==f.actual).mean()) if len(f) else None
    def quality(f):
        if not len(f): return dict(balanced_accuracy=None,brier=None,log_loss=None,f1=None)
        m=metrics(f.assign(scope="accepted"),["scope"]).iloc[0]
        return dict(balanced_accuracy=m.balanced_accuracy,brier=m.brier,log_loss=m.log_loss,f1=m.f1)
    return dict(days=len(g),accepted=len(accepted),rejected=len(rejected),coverage=len(accepted)/len(g),
        engine_accuracy=accuracy(g,"prediction"),xgboost_accuracy=accuracy(g,"baseline_prediction"),
        accepted_accuracy=accuracy(accepted,"prediction"),xgboost_on_accepted=accuracy(accepted,"baseline_prediction"),
        rejected_engine_accuracy=accuracy(rejected,"prediction"),
        accepted_correct=int((accepted.prediction==accepted.actual).sum()),
        accepted_actual_up=int((accepted.actual==1).sum()),
        accepted_predicted_up=int((accepted.prediction==1).sum()),
        accepted_predicted_non_up=int((accepted.prediction==0).sum()),**quality(accepted))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db",type=Path,nargs="+",required=True)
    args=ap.parse_args()
    frames=[]; seen=set()
    for path in args.db:
        stock,days,p,d=load_history(path)
        if stock in seen or len(days)<=WARMUP: raise ValueError("重複股票或樣本不足")
        seen.add(stock)
        f=run_stock(stock,days,p,d)
        frames.append(f)
        print(f"[{stock}] {len(f)} 日，門檻通過 {f.accepted.sum()} 日",flush=True)
    rows=pd.concat(frames,ignore_index=True)
    summary=pd.DataFrame([dict(scope="all",**stat(rows)),*
        [dict(scope=s,**stat(g)) for s,g in rows.groupby("stock")]])
    reasons=rows.groupby(["stock","gate_reason"]).size().rename("days").reset_index()
    print("\n[GATE PERFORMANCE] coverage 為發布比例；accuracy 只計相應樣本")
    print(summary.round(4).to_string(index=False))
    print("\n[GATE REASONS]"); print(reasons.to_string(index=False))
    ROOT.mkdir(exist_ok=True)
    out=ROOT/f"prediction_gate_{datetime.now():%Y%m%d_%H%M%S_%f}.sqlite3"
    out.touch(exist_ok=False)
    try:
        with closing(sqlite3.connect(out)) as c,c:
            for tab,f in (("gate_predictions",rows),("summary",summary),("reasons",reasons),
                ("metadata",pd.DataFrame([dict(version=VERSION,decision_version=DECISION,
                    sources_json=json.dumps([str(p.resolve()) for p in args.db]),
                    min_raw_probability=MIN_RAW,min_agree=MIN_AGREE,min_history=MIN_HISTORY,
                    scope="historical replay; fixed exploratory policy; no calibration")]))):
                f.to_sql(tab,c,index=False,if_exists="fail")
    except Exception:
        out.unlink(missing_ok=True); raise
    print(f"研究資料庫：{out.resolve()}")
    print("未發布日仍保留研究預測供比較；不計為正確或刪除歷史。非前瞻績效，未修改正式系統。")


if __name__=="__main__":
    main()
