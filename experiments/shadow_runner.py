"""獨立影子預測（第一階段）：從既有稽核快照取得特徵、預測、驗證與統計。
在專案根目錄執行 python -m experiments.shadow_runner --help。
replay 為歷史演練，live 為當日實際發出的預測，兩者資料庫完全分離。
不呼叫 FinMind、不修改正式預測資料庫、排程或前端。
"""
import argparse
import hashlib
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             brier_score_loss, log_loss)

from ml.model_factory import ALL_MODEL_NAMES, DL_NAMES, predict_one
from ml.sequence_pipeline import read_audit, prepare_trial
from experiments.hyperparameter_research import configured_model, DEFAULTS
from experiments.calibration_research import calibrate

WINDOW, EPOCHS, MINIMUM = 30, 15, 252
LOOKBACK = 30
TZ = "Asia/Taipei"
BASELINES = ("majority_baseline", "always_non_up", "always_up")
STRATEGIES = (*ALL_MODEL_NAMES, "tuned_xgboost", "tuned_xgboost_platt", *BASELINES)
PROTOCOL = "shadow-1"
SCHEMA = """
CREATE TABLE IF NOT EXISTS protocol (
    id INTEGER PRIMARY KEY CHECK(id=1), config_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY,
    stock TEXT NOT NULL, feature_date TEXT NOT NULL,
    decision_at TEXT NOT NULL, issued_at TEXT NOT NULL,
    audit_asof TEXT NOT NULL, audit_sha256 TEXT NOT NULL,
    reference_close REAL NOT NULL CHECK(reference_close>0),
    last_training_target_known_at TEXT NOT NULL, train_samples INTEGER NOT NULL,
    UNIQUE(stock, feature_date)
);
CREATE TABLE IF NOT EXISTS predictions (
    run_id INTEGER NOT NULL REFERENCES runs(id),
    strategy TEXT NOT NULL, up_probability REAL NOT NULL CHECK(up_probability BETWEEN 0 AND 1),
    prediction INTEGER NOT NULL CHECK(prediction IN (0,1)),
    calibration_status TEXT NOT NULL, calibration_samples INTEGER NOT NULL,
    device TEXT NOT NULL, elapsed_seconds REAL NOT NULL,
    PRIMARY KEY(run_id, strategy)
);
CREATE TABLE IF NOT EXISTS outcomes (
    run_id INTEGER PRIMARY KEY REFERENCES runs(id),
    target_date TEXT NOT NULL, target_known_at TEXT NOT NULL,
    actual_close REAL NOT NULL CHECK(actual_close>0),
    actual INTEGER NOT NULL CHECK(actual IN (0,1)),
    verified_at TEXT NOT NULL, audit_sha256 TEXT NOT NULL
);
"""


def now():
    return pd.Timestamp.now(tz="UTC")


def stamp(t):
    return pd.Timestamp(t).tz_convert("UTC").isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def readonly(path):
    return sqlite3.connect(Path(path).resolve().as_uri()+"?mode=ro", uri=True)


def database(mode):
    root = Path("benchmark_results")
    root.mkdir(exist_ok=True)
    p = root/f"shadow_{mode}.sqlite3"
    # 不允許透過連結將研究資料庫指向正式資料庫。
    if p.is_symlink() or (p.exists() and p.stat().st_nlink != 1):
        raise ValueError("影子資料庫不得為符號或硬連結")
    conn = sqlite3.connect(p, timeout=30)
    conn.execute("PRAGMA foreign_keys=ON")
    # 防止同名既有資料庫被誤當作影子資料庫。
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if tables and tables != {"protocol", "runs", "predictions", "outcomes"}:
        conn.close()
        raise ValueError("既有同名資料庫結構不符，停止")
    conn.executescript(SCHEMA)
    return conn


def load_parameters(path):
    with readonly(path) as c:
        rows = c.execute("SELECT params_json, selection_at FROM best_parameters WHERE model='xgboost'").fetchall()
    if len(rows) != 1:
        raise ValueError("需要唯一一組既有 XGBoost 調參結果")
    p, at = rows[0]
    params = json.loads(p)
    if set(params) != set(DEFAULTS["xgboost"]):
        raise ValueError("XGBoost 固定參數格式不符")
    cutoff = pd.to_datetime(at, utc=True, errors="raise")
    if pd.isna(cutoff):
        raise ValueError("調參時間缺失")
    return params, cutoff


def load_snapshot(path, stock):
    path = Path(path)
    before = sha(path)
    b = read_audit(path, stock)
    with readonly(path) as c:
        meta = c.execute("SELECT audit_json FROM metadata").fetchall()
    if len(meta) != 1:
        raise ValueError("快照 metadata 無效")
    asof = pd.to_datetime(json.loads(meta[0][0])["asof"], utc=True, errors="raise")
    if pd.isna(asof) or asof > now():
        raise ValueError("稽核時間不合法或在未來")
    if before != sha(path):
        raise ValueError("快照讀取期間變動，停止")
    for col in ("date", "target_date"):
        b[col] = pd.to_datetime(b[col], errors="raise")
    for col in ("decision_at", "target_known_at"):
        b[col] = pd.to_datetime(b[col], utc=True, errors="raise")
    if (b.empty or b.date.isna().any() or b.date.duplicated().any()
            or not b.date.is_monotonic_increasing or b.decision_at.isna().any()
            or not b.decision_at.is_monotonic_increasing or (b.decision_at>asof).any()):
        raise ValueError("快照日期或決策截點異常")
    return b, asof, before


def config(mode, params, cutoff):
    return json.dumps(dict(protocol=PROTOCOL, mode=mode, window=WINDOW,
                           epochs=EPOCHS, minimum=MINIMUM, lookback=LOOKBACK,
                           strategies=list(STRATEGIES), params=params,
                           parameter_selection_at=stamp(cutoff)), sort_keys=True)


def check_protocol(conn, cfg):
    row = conn.execute("SELECT config_json FROM protocol WHERE id=1").fetchone()
    if row is not None and row[0] != cfg:
        raise ValueError("現有影子資料庫的模型或固定參數不同，不混合不同規格")


def require_live(data, asof, issued):
    local = issued.tz_convert(TZ)
    if (local.date() != data.feature_date.date()
            or issued < asof or asof < data.decision_at
            or local.hour < 21):
        raise ValueError("live 僅接受當日台北時間 21:00 後、當日快照、午夜前完成；不要補寫歷史為即時預測")


def history(conn, stock, date, decision, mode):
    # 僅採用該股較早已結算的影子預測；live 也必須已實際寫入驗證結果。
    rows = conn.execute("""
        SELECT p.up_probability, o.actual, o.target_known_at, o.verified_at
        FROM runs r JOIN predictions p ON p.run_id=r.id
        JOIN outcomes o ON o.run_id=r.id
        WHERE r.stock=? AND r.feature_date<? AND p.strategy='tuned_xgboost'
        ORDER BY r.feature_date DESC
    """,(stock,date)).fetchall()
    past = [r for r in rows if pd.Timestamp(r[2])<=decision and
            (mode=="replay" or pd.Timestamp(r[3])<=now())][:LOOKBACK]
    return np.array([r[0] for r in past]), np.array([r[1] for r in past],dtype=int)


def record(name, p, direction, status="raw", n=0, device="cpu", elapsed=0.):
    if not np.isfinite(p) or not 0<=p<=1 or direction not in (0,1):
        raise ValueError(f"{name} 機率或方向異常")
    return (name, float(p), int(direction), status, n, str(device), float(elapsed))


def run_predictions(data, params, past, device):
    from time import perf_counter
    rows = []
    for name in ALL_MODEL_NAMES:
        if name in DL_NAMES:
            from ml.deep_models import predict_deep
            r = predict_deep(name,data.seq_train,data.y,data.seq_latest,epochs=EPOCHS,device=device)
        else:
            r = predict_one(name,data.X,data.y,data.latest)
        if r["direction"] not in ("上漲","非上漲"):
            raise ValueError(f"{name} 方向異常")
        rows.append(record(name,r["up_probability"]/100,int(r["direction"]=="上漲"),
                           device=r.get("device","cpu"),elapsed=r["elapsed_seconds"]))
        print(f"[MODEL] {name:<22} {r['up_probability']:6.2f}% | {r['elapsed_seconds']:.2f}s",flush=True)
    start = perf_counter()
    model = configured_model("xgboost",params)
    model.fit(data.X,data.y)
    p = float(model.predict_proba(data.latest)[0,list(model.classes_).index(1)])
    rows.append(record("tuned_xgboost",p,int(p>=.5),elapsed=perf_counter()-start))
    pp, status = calibrate("platt",past[0],past[1],p)
    rows.append(record("tuned_xgboost_platt",pp,int(pp>=.5),status,len(past[1])))
    prior = float(data.y.mean())
    for name, prob in zip(BASELINES,(prior,0.,1.)):
        rows.append(record(name,prob,int(prob>=.5),device="baseline"))
    return rows


def predict(args):
    b, asof, digest = load_snapshot(args.from_audit,args.stock)
    params, cutoff = load_parameters(args.tuned_db)
    if args.mode=="live" and args.feature_date:
        raise ValueError("live 禁止指定歷史特徵日期")
    date = pd.Timestamp(args.feature_date) if args.feature_date else b.date.iloc[-1]
    matches = np.flatnonzero(b.date.eq(date).to_numpy())
    if len(matches)!=1:
        raise ValueError("指定特徵日不存在於快照")
    ix = int(matches[0])
    data = prepare_trial(b,window=WINDOW,minimum=MINIMUM,end_index=ix)
    if cutoff>data.decision_at or data.last_label_known_at>data.decision_at:
        raise ValueError("參數或訓練標籤晚於決策")
    if args.mode=="live":
        require_live(data,asof,now())
        if ix!=len(b)-1 or pd.notna(b.iloc[ix].Target):
            raise ValueError("live 只能預測快照末端且結果尚未知的交易日")
    cfg = config(args.mode,params,cutoff)
    day = str(data.feature_date.date())
    with database(args.mode) as conn:
        check_protocol(conn,cfg)
        if conn.execute("SELECT id FROM runs WHERE stock=? AND feature_date=?",(args.stock,day)).fetchone():
            print(f"[SKIP] {args.stock} {day} 已記錄，不重新預測或覆寫")
            return
        past = history(conn,args.stock,day,data.decision_at,args.mode)
        print(f"[RUN] {args.mode} | {args.stock} | 特徵日 {day} | 訓練 {len(data.y)} 筆",flush=True)
        rows = run_predictions(data,params,past,args.device)
        if len(rows)!=len(STRATEGIES) or {r[0] for r in rows}!=set(STRATEGIES):
            raise ValueError("預測策略未完整，不寫入任何預測")
        issued = now()
        if args.mode=="live":
            require_live(data,asof,issued)
        # 整批寫入：任一模型失敗不會留下部分結果。
        conn.execute("BEGIN IMMEDIATE")
        check_protocol(conn,cfg)
        conn.execute("INSERT OR IGNORE INTO protocol VALUES(1,?)",(cfg,))
        run = conn.execute("""INSERT INTO runs(stock,feature_date,decision_at,issued_at,audit_asof,
            audit_sha256,reference_close,last_training_target_known_at,train_samples)
            VALUES (?,?,?,?,?,?,?,?,?)""",(args.stock,day,stamp(data.decision_at),stamp(issued),
            stamp(asof),digest,float(data.close),stamp(data.last_label_known_at),len(data.y))).lastrowid
        conn.executemany("INSERT INTO predictions VALUES(?,?,?,?,?,?,?,?)",[(run,*r) for r in rows])
    print(f"[SAVED] {len(rows)} 策略 | run_id={run} | {args.stock} {day}")
    print(f"[CALIBRATION] {next(r[3] for r in rows if r[0]=='tuned_xgboost_platt')} | 已知歷史 {len(past[1])} 筆")
    print(f"資料庫：benchmark_results/shadow_{args.mode}.sqlite3")


def validate(args):
    b, asof, digest = load_snapshot(args.from_audit,args.stock)
    by_date = {str(d.date()):i for i,d in enumerate(b.date)}
    with database(args.mode) as conn:
        conn.execute("BEGIN IMMEDIATE")
        pending = conn.execute("""SELECT r.id,r.feature_date,r.reference_close,r.issued_at,r.decision_at
            FROM runs r LEFT JOIN outcomes o ON o.run_id=r.id
            WHERE o.run_id IS NULL AND r.stock=? ORDER BY r.feature_date""",(args.stock,)).fetchall()
        n=0
        for run,day,close,issued,decision in pending:
            ix = by_date.get(day)
            if ix is None or ix+1>=len(b):
                print(f"[WAIT] {day} 無下一個大盤交易日")
                continue
            base, nxt = b.iloc[ix],b.iloc[ix+1]
            known = base.target_known_at
            if (pd.isna(known) or known>asof or known>now() or known<=pd.Timestamp(decision)
                    or base.target_date!=nxt.date or known!=nxt.decision_at):
                print(f"[WAIT] {day} 下一交易日時間或標籤尚未確認")
                continue
            if args.mode=="live" and known<=pd.Timestamp(issued):
                raise ValueError("實際發出時間晚於結果已知時間")
            if not np.isfinite(base.Close) or not np.isclose(float(base.Close),close,rtol=0,atol=1e-6):
                print(f"[WARN] {day} 參考收盤已變動，保留待人工查核")
                continue
            actual_close = float(nxt.Close)
            if not np.isfinite(actual_close) or actual_close<=0 or base.label_ok!=1 or base.Target not in (0,1):
                print(f"[WAIT] {day} 下一交易日個股行情不完整")
                continue
            actual = int(actual_close>close)
            if actual!=int(base.Target):
                raise ValueError("實際價格與快照標籤不一致")
            conn.execute("INSERT INTO outcomes VALUES(?,?,?,?,?,?,?)",
                         (run,str(nxt.date.date()),stamp(known),actual_close,actual,stamp(now()),digest))
            n+=1
            print(f"[VERIFIED] {args.stock} {day} -> {nxt.date.date()} | {'上漲' if actual else '非上漲'}")
    print(f"[VALIDATE] 新驗證 {n} 筆股票日；原始預測不變")


def status(args):
    with database(args.mode) as conn:
        counts=pd.read_sql_query("""SELECT r.stock, COUNT(*) AS runs,
           COUNT(o.run_id) AS verified,COUNT(*)-COUNT(o.run_id) AS pending
           FROM runs r LEFT JOIN outcomes o ON o.run_id=r.id GROUP BY r.stock""",conn)
        f=pd.read_sql_query("""SELECT r.stock,r.feature_date,p.strategy,p.prediction,p.up_probability,
           p.calibration_status,o.actual FROM runs r JOIN predictions p ON p.run_id=r.id
           JOIN outcomes o ON o.run_id=r.id""",conn)
    print(f"[STATUS] {args.mode}")
    print(counts.to_string(index=False) if len(counts) else "尚未建立預測")
    results=[]
    for name,g in f.groupby("strategy"):
        y=g.actual
        results.append(dict(strategy=name,samples=len(g),accuracy=accuracy_score(y,g.prediction),
            balanced_accuracy=balanced_accuracy_score(y,g.prediction) if y.nunique()==2 else None,
            f1=f1_score(y,g.prediction,zero_division=0),brier=brier_score_loss(y,g.up_probability),
            log_loss=log_loss(y,g.up_probability,labels=[0,1]),
            calibration_fallback=int(g.calibration_status.str.startswith("fallback").sum())))
    if results:
        print("[PERFORMANCE] 僅已驗證股票日，少量樣本不能據此選模")
        print(pd.DataFrame(results).round(4).to_string(index=False))
    if args.mode=="replay":
        print("歷史演練資料，禁止當作真正前瞻績效。")


def main():
    ap=argparse.ArgumentParser(description="獨立影子預測、驗證與統計")
    sub=ap.add_subparsers(dest="command",required=True)
    for cmd,fn in (("predict",predict),("validate",validate),("status",status)):
        p=sub.add_parser(cmd)
        p.add_argument("--mode",choices=["live","replay"],required=True)
        if cmd!="status":
            p.add_argument("--stock",required=True)
            p.add_argument("--from-audit",type=Path,required=True)
        if cmd=="predict":
            p.add_argument("--tuned-db",type=Path,required=True)
            p.add_argument("--feature-date")
            p.add_argument("--device",choices=["auto","cpu","cuda"],default="auto")
        p.set_defaults(fn=fn)
    args=ap.parse_args()
    if hasattr(args,"stock") and (not args.stock.isascii() or not args.stock.isalnum()):
        ap.error("股票代號格式異常")
    args.fn(args)


if __name__=="__main__":
    main()
