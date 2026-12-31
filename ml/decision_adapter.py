"""決策引擎第二版的 SQLite 歷史整合入口（手動測試、未發布）。
沿用 experiments 的既有規則，逐日儲存候選機率、選擇及理由。
不重訓、不呼叫 API、不讀寫 prediction.db、不啟動排程。
"""
import argparse
import json
from contextlib import closing

import numpy as np
import pandas as pd

from . import prediction_store as store
from experiments.decision_engine import BASE, CANDIDATES, candidate_outputs
from experiments.model_analysis import NAMES
from experiments import decision_engine_v2 as v2

VERSION = "decision_engine_2_sqlite_1"


def dump(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def utc(value):
    t = pd.Timestamp(value)
    if pd.isna(t) or t.tzinfo is None:
        raise ValueError("決策時間缺少有效時區")
    return t.tz_convert("UTC")


def signature(row):
    return dump([row["engine_version"], row["pipeline_version"], json.loads(row["config_json"])])


def model_arrays(c, run):
    rows = c.execute("SELECT model,status,prediction,up_probability FROM multimodel_predictions WHERE run_id=?",
                     (run["run_id"],)).fetchall()
    by = {r["model"]: r for r in rows}
    if len(rows) != len(NAMES) or set(by) != set(NAMES):
        raise ValueError("模型名稱或紀錄數不相容")
    if run["status"] != "complete" or any(r["status"] != "ok" for r in rows):
        return None
    p = np.asarray([by[n]["up_probability"] for n in NAMES], dtype=float)
    d = np.asarray([by[n]["prediction"] for n in NAMES], dtype=int)
    if not np.isfinite(p).all() or not np.all((p>=0)&(p<=1)) or not np.isin(d,[0,1]).all():
        raise ValueError("模型資料異常")
    return p,d


def matrix(history,key,width,dtype=float):
    return np.asarray([h[key] for h in history],dtype=dtype).reshape(-1,width)


def calculate(c, run, prior):
    cutoff = utc(run["decision_at"])
    sig = signature(run)
    current = model_arrays(c,run)
    # 模型不完整時保留批次，停止決策；不得用零機率代替失敗模型。
    if current is None:
        return dict(action="abstain", selected_strategy=None, reason="incomplete_models",
                    history_samples=0, published=False, signature=sig)
    # 設定不同的歷史不可混用；切換設定後重新暖身。
    same = []
    for h in reversed(prior):
        if h["signature"] != sig:
            break
        same.append(h)
    same.reverse()
    eligible = [h for h in same if h["action"]=="select" and h["actual"] is not None
                and h["cutoff"]<cutoff and h["known"]<=cutoff]
    hist = eligible[-120:]
    yy = np.asarray([h["actual"] for h in hist],dtype=int)
    p,d = current
    cp,cd,origins = candidate_outputs(matrix(hist,"base_p",len(NAMES)),
                                      matrix(hist,"base_d",len(NAMES),int), yy,p,d)
    calhist = hist[-v2.LOOKBACK:]
    y = yy[-v2.LOOKBACK:]
    calp,cald,fitted = v2.calibrate(matrix(calhist,"raw_p",len(CANDIDATES)),y,cp,cd)
    outp = np.r_[cp[CANDIDATES.index(BASE)],calp]
    outd = np.r_[cd[CANDIDATES.index(BASE)],cald]
    fit = np.r_[True,fitted]
    last = same[-1] if same else None
    # 不完整批次或設定變更使狀態重置，避免延續未知的確認次數。
    champion = last["selected_strategy"] if last and last["action"]=="select" else BASE
    pending = last.get("pending_strategy") if last and last["action"]=="select" else None
    streak = int(last.get("confirmation_streak",0)) if pending else 0
    since = int(last.get("days_since_switch",v2.COOLDOWN))+1 if last and last["action"]=="select" else v2.COOLDOWN
    proposed,ok,scores = v2.assess(matrix(calhist,"out_p",len(v2.STRATEGIES)),
                                    matrix(calhist,"out_d",len(v2.STRATEGIES),int), y,
                                    matrix(calhist,"fit",len(v2.STRATEGIES),bool),fit,champion)
    chosen,pending,streak,reason = v2.choose(champion,proposed,pending,streak,since,ok,fit)
    if chosen != champion:
        since = 0
    j = v2.STRATEGIES.index(chosen)
    gate = v2.quality_gate(y, np.asarray([h["prediction"] for h in calhist],dtype=int),
                           np.asarray([h["base_d"][NAMES.index(BASE)] for h in calhist],dtype=int),
                           int(outd[j]))
    return dict(action="select", selected_strategy=chosen, previous_champion=champion,
                selected_origin=BASE if j==0 else origins[CANDIDATES[j-1]],
                proposed_strategy=proposed,pending_strategy=pending,
                confirmation_streak=int(streak),days_since_switch=since,
                reason=reason,history_samples=len(calhist),calibrated=bool(j and fit[j]),
                up_probability=float(outp[j]),prediction=int(outd[j]),
                raw_confidence=float(outp[j] if outd[j] else 1-outp[j]),
                published=False,signature=sig,base_p=p.tolist(),base_d=d.tolist(),
                raw_p=cp.tolist(),out_p=outp.tolist(),out_d=outd.tolist(),fit=fit.tolist(),
                scores=scores, history_run_ids=[h["run_id"] for h in hist],
                latest_history_known_at=max((h["known"].isoformat() for h in hist),default=None),
                gate=gate)


def decide(path,stock):
    stock=store._stock(stock)
    with closing(store._open(path)) as c,c:
        c.execute("BEGIN IMMEDIATE")
        runs=c.execute("""SELECT r.*,o.actual,o.target_known_at AS known_at,
            d.policy_version,d.decision_json FROM multimodel_runs r
            LEFT JOIN multimodel_outcomes o USING(run_id)
            LEFT JOIN multimodel_decisions d USING(run_id)
            WHERE r.source=? AND r.stock=? ORDER BY r.feature_date""",
                       (store.SOURCE,stock)).fetchall()
        if not runs:
            raise ValueError("尚無該股票的歷史重放預測")
        prior=[]; new=0
        latest_existing=max((r["feature_date"] for r in runs if r["decision_json"] is not None),default="")
        for r in runs:
            cutoff=utc(r["decision_at"])
            if prior and cutoff<=prior[-1]["cutoff"]:
                raise ValueError("決策時間非遞增")
            if r["decision_json"] is not None:
                if r["policy_version"]!=VERSION:
                    raise ValueError("不相容的既有政策版本，禁止覆寫")
                result=json.loads(r["decision_json"])
                if result["signature"]!=signature(r):
                    raise ValueError("既有決策設定不一致")
                print(f"[SKIP] {stock} {r['feature_date']} 已有決策")
            else:
                if r["feature_date"]<latest_existing:
                    raise ValueError("不可回填早於既有決策的日期；請使用新的測試資料庫")
                result=calculate(c,r,prior)
                c.execute("INSERT INTO multimodel_decisions VALUES(?,?,?,?,?,?,?)",
                          (r["run_id"],VERSION,result["action"],result["selected_strategy"],
                           dump({"reason":result["reason"],"history_samples":result["history_samples"]}),
                           dump(result),store.now()))
                new+=1
                print(f"[DECISION] {stock} {r['feature_date']} | {result['selected_strategy']} | "
                      f"{result['reason']} | 已知歷史 {result['history_samples']} 筆 | 未發布")
                if result["action"]=="select":
                    print(f"[OUTPUT] {'上漲' if result['prediction'] else '非上漲'} | "
                          f"上漲 {result['up_probability']:.2%} | 校準={result['calibrated']} | "
                          f"品質診斷={result['gate']['gate_reason']}")
            # 本日實際結果僅在本日決策完成後附入，且後續仍需依可知時間過濾。
            known=utc(r["known_at"]) if r["known_at"] is not None else None
            if known is not None and known<=cutoff:
                raise ValueError("實際標籤可知時間必須晚於該日決策")
            if (known is None)!=(r["actual"] is None):
                raise ValueError("驗證時間與標籤不一致")
            prior.append(dict(result,actual=r["actual"],known=known,cutoff=cutoff,run_id=r["run_id"]))
    print(f"[SAVED] 新增 {new} 筆歷史決策；未覆寫、未發布、未修改正式系統")


def status(path):
    with closing(store._open(path,True)) as c:
        rows=c.execute("""SELECT r.stock,r.feature_date,r.published,o.actual,
                           d.policy_version,d.decision_json
                           FROM multimodel_decisions d JOIN multimodel_runs r USING(run_id)
                           LEFT JOIN multimodel_outcomes o USING(run_id)
                           ORDER BY r.stock,r.feature_date""").fetchall()
    out=[]
    for r in rows:
        a=json.loads(r["decision_json"])
        pred=a.get("prediction")
        out.append(dict(stock=r["stock"],feature_date=r["feature_date"],strategy=a["selected_strategy"],
                        reason=a["reason"],history=a["history_samples"],prediction=pred,
                        up_probability=a.get("up_probability"),
                        actual=r["actual"],correct=None if pred is None or r["actual"] is None else int(pred==r["actual"]),
                        published=r["published"]))
    print("[DECISIONS] 歷史重放，非前瞻績效")
    print(pd.DataFrame(out).to_string(index=False) if out else "沒有決策紀錄")
    print("[END] 未啟用正式發布或排程")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    sub=ap.add_subparsers(dest="command",required=True)
    p=sub.add_parser("decide")
    p.add_argument("--stock",required=True)
    sub.add_parser("status")
    args=ap.parse_args()
    if args.command=="decide":
        decide(store._path(),args.stock)
    else:
        status(store._path())


if __name__=="__main__":
    main()
