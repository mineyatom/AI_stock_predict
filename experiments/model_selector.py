"""動態選模引擎：使用決策當時已驗證的同股、同日、十模型績效。
只讀取既有研究或 Shadow SQLite，不重訓、不下載、不改正式系統。
第一版固定規則；集成、調參版候選及市場狀態權重後續獨立驗證。
"""
import argparse
from contextlib import closing
from datetime import datetime
import json
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, brier_score_loss, log_loss

from experiments.model_analysis import load_history, NAMES, BASELINES

BASE = "xgboost"
WINDOWS = {30: .5, 60: .3, 120: .2}
MIN_CLASS = 5
MARGIN = .02
BRIER_TOLERANCE = .02
VERSION = "balanced_selector_1"
ROOT = Path("benchmark_results")
CONFIG = json.dumps(dict(version=VERSION, models=list(NAMES), baseline=BASE,
                         windows=WINDOWS, min_class=MIN_CLASS,
                         accuracy_weight=.7, brier_weight=.3,
                         margin=MARGIN, brier_tolerance=BRIER_TOLERANCE),sort_keys=True)


def ro(path):
    return sqlite3.connect(Path(path).resolve().as_uri()+"?mode=ro",uri=True)


def checked(p, pred):
    p, pred = np.asarray(p,dtype=float), np.asarray(pred)
    if p.shape!=pred.shape or not np.isfinite(p).all() or np.any((p<0)|(p>1)) or not np.isin(pred,[0,1]).all():
        raise ValueError("模型結果含無效機率或分類")
    return p,pred.astype(int)


def select(history_p, history_pred, history_y, current_p, current_pred):
    """純選模函數：不接受當日答案。歷史必須是已按時序截斷、共同日期的資料。"""
    hp, hd = checked(history_p,history_pred)
    cp, cd = checked(current_p,current_pred)
    y = np.asarray(history_y)
    n = len(NAMES)
    if hp.ndim!=2 or hp.shape!=(len(y),n) or y.ndim!=1 or cp.shape!=(n,) or not np.isin(y,[0,1]).all():
        raise ValueError("選模歷史樣本或模型順序不符")
    hp,hd,y=hp[-120:],hd[-120:],y[-120:]
    base = NAMES.index(BASE)
    active = [w for w in WINDOWS if len(y)>=w and min((y[-w:]==0).sum(),(y[-w:]==1).sum())>=MIN_CLASS]
    a,b,score = np.full(n,np.nan),np.full(n,np.nan),np.full(n,np.nan)
    chosen,best = base,base
    reason="insufficient_history" if len(y)<30 else "insufficient_class_balance"
    if active:
        total=sum(WINDOWS[w] for w in active)
        a,b=np.zeros(n),np.zeros(n)
        for w in active:
            yy=y[-w:]
            pp,dd=hp[-w:],hd[-w:]
            pos=yy==1
            ba=((dd[pos]==1).mean(axis=0)+(dd[~pos]==0).mean(axis=0))/2
            loss=((pp-yy[:,None])**2).mean(axis=0)
            weight=WINDOWS[w]/total
            a+=weight*ba
            b+=weight*loss
        # 評分是工程選模分數，不是預測準確率或信心機率。
        score=.7*a+.3*(1-b)
        best=min(range(n),key=lambda j:(-score[j],b[j],j))
        qualified=[j for j in range(n) if j!=base and a[j]>.5 and a[j]>a[base]
                   and b[j]<=b[base]+BRIER_TOLERANCE and score[j]>=score[base]+MARGIN]
        if qualified:
            chosen=min(qualified,key=lambda j:(-score[j],b[j],j))
            reason="qualified_switch"
        else:
            reason="baseline_best" if best==base else "no_qualified_challenger"
    def val(x):
        return float(x) if np.isfinite(x) else None
    info=dict(selected_model=NAMES[chosen],best_scoring_model=NAMES[best] if active else None,
              prediction=int(cd[chosen]),up_probability=float(cp[chosen]),
              reason=reason,history_samples=len(y),windows_used=",".join(map(str,active)),
              selection_score=val(score[chosen]),baseline_score=val(score[base]))
    details=[dict(model=name,balanced_accuracy=val(a[j]),brier=val(b[j]),
                  score=val(score[j]),selected=int(j==chosen),
                  history_samples=len(y),windows_used=info["windows_used"])
             for j,name in enumerate(NAMES)]
    return info,details


def metrics(f,keys):
    rows=[]
    for key,g in f.groupby(keys,sort=False):
        key=key if isinstance(key,tuple) else (key,)
        y,p,q=g.actual,g.prediction,g.up_probability
        rows.append(dict(**dict(zip(keys,key)),samples=len(g),correct=int((p==y).sum()),
                         accuracy=accuracy_score(y,p),
                         balanced_accuracy=balanced_accuracy_score(y,p) if y.nunique()==2 else None,
                         f1=f1_score(y,p,zero_division=0),brier=brier_score_loss(y,q),
                         log_loss=log_loss(y,q,labels=[0,1])))
    return pd.DataFrame(rows)


def benchmark(args):
    """僅重放既有歷史預測；不是新的獨立驗證，也不重訓模型。"""
    choices,details,comparisons=[],[],[]
    seen=set()
    for path in args.db:
        stock,d,p,q=load_history(path)
        if stock in seen:
            raise ValueError("同股票不得提供兩份回測")
        seen.add(stock)
        if len(d)<=60:
            raise ValueError("至少需要60日暖身及其後評估日期")
        y=d.actual.to_numpy(dtype=int)
        n=len(NAMES)
        for i in range(60,len(d)):
            cutoff=d.decision_at.iloc[i]
            past=np.flatnonzero((d.decision_at<cutoff)&(d.known_at<=cutoff))[-120:]
            info,score=select(p[past,:n],q[past,:n],y[past],p[i,:n],q[i,:n])
            common=dict(stock=stock,feature_date=d.feature_date.iloc[i],
                        target_date=d.target_date.iloc[i],decision_at=cutoff.isoformat(),
                        latest_history_known_at=d.known_at.iloc[past].max().isoformat() if len(past) else None)
            choices.append(dict(**common,**info))
            details.extend(dict(**common,**r) for r in score)
            # 先完成決策，再讀取當日標籤供評估。
            actual=int(y[i])
            comparisons.append(dict(**common,strategy=VERSION,actual=actual,
                                    prediction=info["prediction"],up_probability=info["up_probability"]))
            for j,name in enumerate(NAMES+BASELINES):
                comparisons.append(dict(**common,strategy=name,actual=actual,
                                        prediction=int(q[i,j]),up_probability=float(p[i,j])))
        print(f"[{stock}] 暖身60日，歷史重放 {len(d)-60} 日")
    choice=pd.DataFrame(choices)
    rows=pd.DataFrame(comparisons)
    overall=metrics(rows,["strategy"])
    per=metrics(rows,["stock","strategy"])
    print("\n[OVERALL] 同日期、同股票日；非獨立樣本")
    print(overall.sort_values("accuracy",ascending=False).round(4).to_string(index=False))
    print("\n[PER STOCK] 動態選模、XGBoost 與基準")
    print(per[per.strategy.isin([VERSION,BASE,*BASELINES])].round(4).to_string(index=False))
    print("\n[SELECTION] 選擇次數")
    count=choice.groupby(["stock","selected_model","reason"]).size().rename("days").reset_index()
    print(count.to_string(index=False))
    ROOT.mkdir(exist_ok=True)
    out=ROOT/f"model_selector_benchmark_{datetime.now():%Y%m%d_%H%M%S_%f}.sqlite3"
    out.touch(exist_ok=False)
    with closing(sqlite3.connect(out)) as c, c:
        for tab,frame in (("decisions",choice),("candidate_scores",pd.DataFrame(details)),
            ("predictions",rows),("summary",overall),("per_stock",per),("selection_counts",count),
            ("metadata",pd.DataFrame([dict(config_json=CONFIG,
              sources_json=json.dumps([str(x.resolve()) for x in args.db]))]))):
            frame.to_sql(tab,c,index=False,if_exists="fail")
    print(f"研究資料庫：{out.resolve()}；使用已曾觀察的歷史結果，非前瞻驗證。")


def get_shadow(conn,stock,date,mode,issued):
    row=conn.execute("""SELECT id,feature_date,decision_at,issued_at,audit_sha256
        FROM runs WHERE stock=? AND (? IS NULL OR feature_date=?)
        ORDER BY feature_date DESC LIMIT 1""",(stock,date,date)).fetchone()
    if row is None:
        raise ValueError(f"{stock} 無指定 Shadow 預測")
    rid,day,decision_at,run_issued,digest=row
    cutoff=pd.Timestamp(decision_at)
    if cutoff.tzinfo is None or pd.isna(cutoff):
        raise ValueError("決策時間無效")
    if mode=="live":
        local=issued.tz_convert("Asia/Taipei")
        if day!=str(local.date()) or local.hour<21 or not cutoff<=pd.Timestamp(run_issued)<=issued:
            raise ValueError("live 僅允許當日21:00後尚未知道結果的預測")
        if conn.execute("SELECT 1 FROM outcomes WHERE run_id=?",(rid,)).fetchone():
            raise ValueError("當日結果已驗證，禁止事後選模")
    curr=pd.read_sql_query("SELECT strategy,prediction,up_probability FROM predictions WHERE run_id=?",conn,params=(rid,))
    curr=curr[curr.strategy.isin(NAMES)].set_index("strategy")
    if len(curr)!=len(NAMES) or curr.index.duplicated().any() or set(curr.index)!=set(NAMES):
        raise ValueError("本日十模型不完整")
    curr=curr.loc[list(NAMES)]
    h=pd.read_sql_query("""SELECT r.id, r.feature_date,r.decision_at,r.issued_at,
         o.actual,o.target_known_at,o.verified_at,p.strategy,p.up_probability,p.prediction
         FROM runs r JOIN outcomes o ON r.id=o.run_id JOIN predictions p ON r.id=p.run_id
         WHERE r.stock=? AND r.feature_date<?""",conn,params=(stock,day))
    h=h[h.strategy.isin(NAMES)].copy()
    for key in ["decision_at","issued_at","target_known_at","verified_at"]:
        h[key]=pd.to_datetime(h[key],utc=True,errors="raise")
    h=h[(h.decision_at<cutoff)&(h.target_known_at<=cutoff)&(h.target_known_at>h.decision_at)]
    if mode=="live":
        h=h[(h.verified_at<=issued)&(h.issued_at<h.target_known_at)&(h.issued_at>=h.decision_at)]
    hp,hd,yy,know=[],[],[],[]
    for _,g in h.sort_values("feature_date").groupby("feature_date",sort=False):
        if g.strategy.duplicated().any() or set(g.strategy)!=set(NAMES) or g.actual.nunique()!=1 or g.id.nunique()!=1:
            raise ValueError("歷史共同日期十模型或標籤不一致")
        g=g.set_index("strategy").loc[list(NAMES)]
        hp.append(g.up_probability.to_numpy());hd.append(g.prediction.to_numpy())
        yy.append(g.actual.iloc[0]);know.append(g.target_known_at.iloc[0])
    n=len(NAMES)
    info,scores=select(np.array(hp).reshape(-1,n),np.array(hd).reshape(-1,n),np.array(yy),
                       curr.up_probability.to_numpy(),curr.prediction.to_numpy())
    common=dict(stock=stock,feature_date=day,decision_at=cutoff.isoformat(),
                source_run_id=rid,source_audit_sha256=digest,selected_at=issued.isoformat(),
                latest_history_known_at=max(know[-120:]).isoformat() if know else None)
    return dict(**common,**info),[dict(**common,**x) for x in scores]


def shadow(args):
    source=ROOT/f"shadow_{args.mode}.sqlite3"
    out=ROOT/f"shadow_selection_{args.mode}.sqlite3"
    if not source.is_file():
        raise ValueError(f"來源資料庫不存在：{source}")
    if out.is_symlink() or (out.exists() and out.stat().st_nlink!=1):
        raise ValueError("選模資料庫不得為符號或硬連結")
    issued=pd.Timestamp.now(tz="UTC")
    with closing(ro(source)) as c:
        c.execute("BEGIN") # 固定同一個讀取快照
        cfg=c.execute("SELECT config_json FROM protocol WHERE id=1").fetchone()
        if cfg is None or json.loads(cfg[0]).get("mode")!=args.mode:
            raise ValueError("Shadow 模式或規格不符")
        todo=[get_shadow(c,s,args.feature_date,args.mode,issued) for s in args.stocks]
    if args.mode=="live" and pd.Timestamp.now(tz="Asia/Taipei").date()!=issued.tz_convert("Asia/Taipei").date():
        raise ValueError("選模已逾午夜，停止寫入")
    with closing(sqlite3.connect(out)) as c, c:
        tables={x[0] for x in c.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if tables and tables!={"metadata","decisions","candidate_scores"}:
            raise ValueError("選模資料庫結構不符")
        c.execute("BEGIN IMMEDIATE")
        if not tables:
            c.execute("CREATE TABLE metadata(config_json TEXT NOT NULL, source_protocol TEXT NOT NULL)")
            c.execute("INSERT INTO metadata VALUES(?,?)",(CONFIG,cfg[0]))
            c.execute("""CREATE TABLE decisions(stock TEXT, feature_date TEXT, decision_at TEXT,
                source_run_id INTEGER, source_audit_sha256 TEXT, selected_at TEXT, latest_history_known_at TEXT,
                selected_model TEXT, best_scoring_model TEXT, prediction INTEGER, up_probability REAL,
                reason TEXT, history_samples INTEGER, windows_used TEXT, selection_score REAL, baseline_score REAL,
                PRIMARY KEY(stock,feature_date))""")
            c.execute("""CREATE TABLE candidate_scores(stock TEXT,feature_date TEXT,decision_at TEXT,
               source_run_id INTEGER,source_audit_sha256 TEXT,selected_at TEXT,latest_history_known_at TEXT,
               model TEXT,balanced_accuracy REAL,brier REAL,score REAL,selected INTEGER,history_samples INTEGER,
               windows_used TEXT,PRIMARY KEY(stock,feature_date,model))""")
        elif c.execute("SELECT config_json,source_protocol FROM metadata").fetchall()!=[(CONFIG,cfg[0])]:
            raise ValueError("既有選模規格或來源 Shadow 版本不符")
        def insert(table,record):
            keys=list(record)
            c.execute(f"INSERT INTO {table} ({','.join(keys)}) VALUES ({','.join('?' for _ in keys)})",list(record.values()))
        for info,scores in todo:
            existing=c.execute("SELECT source_run_id,source_audit_sha256 FROM decisions WHERE stock=? AND feature_date=?",
                               (info["stock"],info["feature_date"])).fetchone()
            if existing:
                if existing!=(info["source_run_id"],info["source_audit_sha256"]):
                    raise ValueError("原始 Shadow 任務身份已改變，停止")
                print(f"[SKIP] {info['stock']} {info['feature_date']} 已有選模紀錄，不覆寫")
                continue
            insert("decisions",info)
            for row in scores:
                insert("candidate_scores",row)
            print(f"[SELECT] {info['stock']} {info['feature_date']} | {info['selected_model']} | "
                  f"history={info['history_samples']} | reason={info['reason']} | p={info['up_probability']:.2%}")
    print(f"選模資料庫：{out.resolve()}；不改 Shadow 來源及正式系統。")


def main():
    ap=argparse.ArgumentParser(description="固定規則動態選模引擎")
    sub=ap.add_subparsers(dest="command",required=True)
    p=sub.add_parser("benchmark")
    p.add_argument("--db",nargs="+",type=Path,required=True)
    p.set_defaults(fn=benchmark)
    p=sub.add_parser("shadow")
    p.add_argument("--mode",choices=["replay","live"],required=True)
    p.add_argument("--stocks",nargs="+",required=True)
    p.add_argument("--feature-date")
    p.set_defaults(fn=shadow)
    args=ap.parse_args()
    if args.command=="shadow" and (len(set(args.stocks))!=len(args.stocks) or
            any(not s.isascii() or not s.isalnum() for s in args.stocks)):
        ap.error("股票代號重複或格式錯誤")
    args.fn(args)


if __name__=="__main__":
    main()
