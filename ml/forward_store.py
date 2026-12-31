"""前瞻測試資料庫：手動收集、十模型推論、保存與隔日驗證。
獨立於正式 prediction.db 及歷史重放；不發布、不註冊排程。
目前決策保留新對齊 XGBoost；尚未接入前瞻歷史動態策略。
"""
import argparse
import hashlib
import json
import math
import os
import sqlite3
import zlib
from contextlib import closing
from datetime import timedelta
from pathlib import Path

import pandas as pd

from . import prediction_engine as engine
from . import production_preview as preview
from .feature_pipeline import FeatureBatch, daily, expected_date, TW
from .prediction_store import _stock

APP_ID=0x4D4D4631
VERSION=1
DB_NAME="multimodel_forward.sqlite3"
SCHEMA="""
CREATE TABLE forward_runs(
 run_id TEXT PRIMARY KEY, stock TEXT NOT NULL, feature_date TEXT NOT NULL,
 target_date TEXT NOT NULL, scheduled_cutoff TEXT NOT NULL, target_open TEXT NOT NULL,
 collected_at TEXT NOT NULL, started_at TEXT NOT NULL, completed_at TEXT NOT NULL,
 recorded_at TEXT NOT NULL, reference_close REAL NOT NULL CHECK(reference_close>0),
 engine_version TEXT NOT NULL, pipeline_version TEXT NOT NULL, input_sha256 TEXT NOT NULL,
 snapshot_sha256 TEXT NOT NULL, snapshot_zlib BLOB NOT NULL, audit_json TEXT NOT NULL,
 engine_json TEXT NOT NULL, preview_json TEXT NOT NULL,
 source TEXT NOT NULL CHECK(source='prospective_manual_unpublished'),
 published INTEGER NOT NULL DEFAULT 0 CHECK(published=0),
 UNIQUE(stock,target_date), UNIQUE(stock,feature_date)
);
CREATE TABLE forward_predictions(
 run_id TEXT NOT NULL REFERENCES forward_runs(run_id), model TEXT NOT NULL,
 prediction INTEGER NOT NULL CHECK(prediction IN (0,1)),
 up_probability REAL NOT NULL CHECK(up_probability BETWEEN 0 AND 1),
 raw_confidence REAL NOT NULL CHECK(raw_confidence BETWEEN 0 AND 1),
 device TEXT NOT NULL, elapsed_seconds REAL NOT NULL CHECK(elapsed_seconds>=0),
 PRIMARY KEY(run_id,model)
);
CREATE TABLE forward_decisions(
 run_id TEXT PRIMARY KEY REFERENCES forward_runs(run_id),
 strategy TEXT NOT NULL CHECK(strategy='xgboost'),
 prediction INTEGER NOT NULL CHECK(prediction IN (0,1)),
 up_probability REAL NOT NULL CHECK(up_probability BETWEEN 0 AND 1),
 reason TEXT NOT NULL
);
CREATE TABLE forward_outcomes(
 run_id TEXT PRIMARY KEY REFERENCES forward_runs(run_id),
 actual_close REAL NOT NULL CHECK(actual_close>0),
 actual INTEGER NOT NULL CHECK(actual IN (0,1)),
 actual_direction TEXT NOT NULL CHECK(actual_direction IN ('上漲','下跌','持平')),
 validated_at TEXT NOT NULL, source TEXT NOT NULL CHECK(source='FinMind')
);
"""


def dump(x):
    return json.dumps(x,ensure_ascii=False,sort_keys=True,allow_nan=False)


def now():
    return pd.Timestamp.now(tz="UTC")


def utc(x):
    t=pd.Timestamp(x)
    if pd.isna(t) or t.tzinfo is None:
        raise ValueError("時間缺少有效時區")
    return t.tz_convert("UTC")


def at(day,hour):
    return (expected_date(day)+pd.Timedelta(hours=hour)).tz_localize(TW).tz_convert("UTC")


def path():
    root=Path.cwd().resolve()
    parent=root/"data"
    p=parent/DB_NAME
    if parent.is_symlink() or p.is_symlink() or p.resolve().parent!=parent or (p.exists() and not p.is_file()):
        raise ValueError("拒絕非預定資料庫路徑")
    return p


def op(p,ro=False):
    c=sqlite3.connect(p.resolve().as_uri()+("?mode=ro" if ro else "?mode=rw"),uri=True,timeout=15)
    c.row_factory=sqlite3.Row
    try:
        c.execute("PRAGMA foreign_keys=ON")
        if c.execute("PRAGMA application_id").fetchone()[0]!=APP_ID or c.execute("PRAGMA user_version").fetchone()[0]!=VERSION:
            raise ValueError("非前瞻測試資料庫或版本不符")
        return c
    except Exception:
        c.close()
        raise


def init(p):
    if p.exists():
        with closing(op(p,True)): pass
    else:
        p.parent.mkdir(parents=True,exist_ok=True)
        with p.open("xb"): pass
        with closing(sqlite3.connect(p)) as c:
            c.executescript(f"BEGIN IMMEDIATE;{SCHEMA}PRAGMA application_id={APP_ID};PRAGMA user_version={VERSION};COMMIT;")
    print(f"[INIT] {p} | schema={VERSION}")


def calendar_target(day):
    # 沿用正式 scheduler 的交易日曆，但不 import scheduler 或 start_scheduler。
    from market_calendar import get_next_trade_day
    d=expected_date(day)
    same=pd.Timestamp(get_next_trade_day(d.to_pydatetime())).normalize()
    nxt=pd.Timestamp(get_next_trade_day((d+timedelta(days=1)).to_pydatetime())).normalize()
    if same!=d or nxt<=d or (nxt-d).days>14:
        raise ValueError("交易日曆無法確認特徵日及下一交易日")
    return str(nxt.date())


def window(day,target,clock):
    cutoff=at(day,21)
    opening=at(target,9)
    if not cutoff<=utc(clock)<opening:
        raise ValueError("非有效前瞻時窗：須在特徵日21:00後、目標交易日09:00前")
    return cutoff,opening


def client():
    from FinMind.data import DataLoader
    from dotenv import load_dotenv
    load_dotenv(override=False)
    api=DataLoader()
    token=os.getenv("FINMIND_TOKEN") or os.getenv("FINMIND_API_TOKEN")
    if token: api.login_by_token(api_token=token)
    return api


def capture(p,stock,day,device):
    stock=_stock(stock)
    day=str(expected_date(day).date())
    with closing(op(p,True)) as c:
        old=c.execute("SELECT run_id,target_date FROM forward_runs WHERE stock=? AND feature_date=?",(stock,day)).fetchone()
        if old:
            if old["target_date"]!=calendar_target(day):
                raise ValueError("既存目標交易日不符；請先使用 repair-calendar 核對修正")
            print(f"[SKIP] {stock} {day} 已保存 {old['run_id']}；不重訓、不呼叫 API")
            return
    target=calendar_target(day)
    cutoff,opening=window(day,target,now())
    print(f"[CAPTURE] {stock} {day} -> {target} | 目標開盤前手動測試",flush=True)
    batch=FeatureBatch(client(),day)
    frame,audit=batch.collect(stock)
    result=engine.run_models(stock,frame,day,device=device,source="prospective_manual_unpublished",
                             emit=engine.print_model)
    if (result["source"]!="prospective_manual_unpublished" or result["published"] is not False or
            result["status"]!="complete" or result["successful_models"]!=10 or
            tuple(m["model"] for m in result["models"])!=engine.MODELS or
            any(m["status"]!="ok" for m in result["models"]) or
            result["stock"]!=stock or result["feature_date"]!=day or utc(result["decision_at"])!=cutoff):
        raise ValueError("批次不完整或身分／截點異常，拒絕寫入")
    collected=utc(audit["collected_at"])
    started=utc(result["started_at"])
    completed=utc(result["completed_at"])
    if not cutoff<=collected<=started<=completed<opening:
        raise ValueError("實際收集或推論時間不符前瞻條件")
    base=next(m for m in result["models"] if m["model"]=="xgboost")
    chosen=dict(action="select",published=False,selected_strategy="xgboost",
                reason="forward_decision_not_integrated",history_samples=0,calibrated=False,
                prediction=base["prediction"],up_probability=base["up_probability"])
    payload=preview.preview_payload(stock,day,frame[["date","Close"]],chosen,
                                    source="prospective_manual_unpublished",run_id=result["run_id"])
    if not math.isclose(payload["reference_close"],result["reference_close"],rel_tol=0,abs_tol=1e-8):
        raise ValueError("參考收盤價不同")
    # 保存實際收集的特徵快照及完整原始模型結果，而非僅保存四捨五入的 UI 值。
    snapshot=frame.to_json(orient="table",date_format="iso",date_unit="ns",double_precision=15).encode("utf-8")
    snapshot_hash=hashlib.sha256(snapshot).hexdigest()
    blob=zlib.compress(snapshot)
    with closing(op(p)) as c,c:
        c.execute("BEGIN IMMEDIATE")
        recorded=now()
        if not completed<=recorded<opening:
            raise ValueError("已到目標開盤，拒絕補登前瞻預測")
        if c.execute("SELECT 1 FROM forward_runs WHERE stock=? AND (feature_date=? OR target_date=?)",
                     (stock,day,target)).fetchone():
            print("[SKIP] 同股票目標已存在，禁止覆寫")
            return
        r=result
        c.execute("""INSERT INTO forward_runs VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                  (r["run_id"],stock,day,target,cutoff.isoformat(),opening.isoformat(),
                   collected.isoformat(),started.isoformat(),completed.isoformat(),recorded.isoformat(),
                   r["reference_close"],r["engine_version"],r["pipeline_version"],r["input_sha256"],snapshot_hash,
                   blob,dump(audit),dump(result),dump(payload),"prospective_manual_unpublished",0))
        c.executemany("INSERT INTO forward_predictions VALUES(?,?,?,?,?,?,?)",
            [(r["run_id"],m["model"],m["prediction"],m["up_probability"],
              m["raw_confidence"],m["device"],m["elapsed_seconds"]) for m in r["models"]])
        c.execute("INSERT INTO forward_decisions VALUES(?,?,?,?,?)",
                  (r["run_id"],"xgboost",base["prediction"],base["up_probability"],chosen["reason"]))
        # 寫入前再次檢查；若已到開盤立即回滾。
        if now()>=opening:
            raise ValueError("寫入時已到目標開盤，回滾")
    print(f"[SAVED] {stock} {day} -> {target} | 10/10 | XGBoost | 未發布")
    print(f"[TIME] collected={collected.isoformat()} | recorded={recorded.isoformat()} | target_open={opening.isoformat()}")
    print(f"[DECISION] {payload['direction_label']} | 上漲 {payload['up_probability_pct']:.2f}% | 非上漲 {payload['non_up_probability_pct']:.2f}% | 未校準")
    print(f"[DB] {p}")


# 延伸 schema=1：僅新增獨立修正稽核表，不重建原始資料表。
CALENDAR_CORRECTIONS_SQL = """CREATE TABLE IF NOT EXISTS forward_calendar_corrections(
 run_id TEXT PRIMARY KEY REFERENCES forward_runs(run_id),
 previous_target_date TEXT NOT NULL, previous_target_open TEXT NOT NULL,
 corrected_target_date TEXT NOT NULL, corrected_target_open TEXT NOT NULL,
 corrected_at TEXT NOT NULL, reason TEXT NOT NULL, calendar_source TEXT NOT NULL
)"""


def repair_calendar(p,stock,day):
    """只允許修正尚未開盤、未發布且未驗證的錯誤預定休市日期。"""
    from market_calendar import is_scheduled_trade_day, TWSE_CALENDAR_SOURCE
    stock=_stock(stock)
    day=str(expected_date(day).date())
    target=calendar_target(day)
    with closing(op(p)) as c,c:
        c.execute("BEGIN IMMEDIATE")
        r=c.execute("SELECT * FROM forward_runs WHERE stock=? AND feature_date=?",
                    (stock,day)).fetchone()
        if r is None:
            raise ValueError("找不到指定前瞻批次")
        old=r["target_date"]
        if old==target:
            if utc(r["target_open"])!=at(target,9):
                raise ValueError("既存目標開盤時間不一致，需人工核對")
            print(f"[SKIP] {stock} {day} -> {target} 已正確；未寫入")
            return
        # 不將已交易的日期事後替換，也不允許修正到較早日期。
        if old<=day or target<=old or is_scheduled_trade_day(old):
            raise ValueError("原日期非可確認的預定休市日，拒絕修正")
        if r["published"]!=0 or r["source"]!="prospective_manual_unpublished":
            raise ValueError("已發布或來源不符，拒絕修正")
        if c.execute("SELECT 1 FROM forward_outcomes WHERE run_id=?",(r["run_id"],)).fetchone():
            raise ValueError("已驗證批次不可修正目標")
        if c.execute("SELECT COUNT(*) FROM forward_predictions WHERE run_id=?",(r["run_id"],)).fetchone()[0]!=10 or not c.execute(
            "SELECT 1 FROM forward_decisions WHERE run_id=?",(r["run_id"],)).fetchone():
            raise ValueError("批次不完整，拒絕修正")
        opening=at(target,9)
        cutoff=at(day,21)
        if utc(r["scheduled_cutoff"])!=cutoff or utc(r["target_open"])!=at(old,9):
            raise ValueError("既存截點或開盤時間異常")
        if not cutoff<=utc(r["collected_at"])<=utc(r["started_at"])<=utc(r["completed_at"])<=utc(r["recorded_at"])<utc(r["target_open"]):
            raise ValueError("既存前瞻收集時間異常")
        corrected=now()
        if not utc(r["recorded_at"])<=corrected<opening:
            raise ValueError("不在原始記錄後、正確開盤前的修正時窗")
        c.execute(CALENDAR_CORRECTIONS_SQL)
        c.execute("INSERT INTO forward_calendar_corrections VALUES(?,?,?,?,?,?,?,?)",
                  (r["run_id"],old,r["target_open"],target,opening.isoformat(),
                   corrected.isoformat(),"scheduled_market_closure",TWSE_CALENDAR_SOURCE))
        c.execute("UPDATE forward_runs SET target_date=?,target_open=? WHERE run_id=?",
                  (target,opening.isoformat(),r["run_id"]))
        if now()>=opening:
            raise ValueError("已到正確開盤，回滾")
    print(f"[REPAIRED] {stock} {day} | {old} -> {target}")
    print("[AUDIT] 保留原目標日期、實際修正時間、官方來源")
    print("[END] 十模型預測、決策、原始時間及特徵快照均未修改")


def require_correct_calendar(r):
    if r["target_date"]!=calendar_target(r["feature_date"]) or utc(r["target_open"])!=at(r["target_date"],9):
        raise ValueError(f"{r['stock']} {r['feature_date']} 目標交易日不一致；請核對 repair-calendar")


def verify(p,stock):
    stock=_stock(stock)
    with closing(op(p,True)) as c:
        rows=c.execute("""SELECT r.* FROM forward_runs r LEFT JOIN forward_outcomes o USING(run_id)
                          WHERE r.stock=? AND o.run_id IS NULL ORDER BY r.target_date""",(stock,)).fetchall()
    for r in rows:
        require_correct_calendar(r)
    ready=[r for r in rows if now()>=at(r["target_date"],21)]
    for r in rows:
        if r["run_id"] not in {x["run_id"] for x in ready}:
            print(f"[PENDING] {stock} {r['target_date']} 尚未到驗證截點21:00")
    if not ready:
        print("[VALIDATE] 新增 0 筆；未呼叫 API")
        return
    api=client()
    raw=api.taiwan_stock_daily(stock_id=stock,start_date=min(r["feature_date"] for r in ready),
                              end_date=max(r["target_date"] for r in ready))
    if raw.empty:
        print("[PENDING] FinMind 尚無驗證資料");return
    prices=daily(raw,"驗證日行情").set_index("date")
    inserted=0
    with closing(op(p)) as c,c:
        c.execute("BEGIN IMMEDIATE")
        for r in ready:
            current=c.execute("SELECT * FROM forward_runs WHERE run_id=?",(r["run_id"],)).fetchone()
            if current is None or current["target_date"]!=r["target_date"]:
                raise ValueError("驗證期間目標日期變更，請重新驗證")
            require_correct_calendar(current)
            f,t=map(pd.Timestamp,(r["feature_date"],r["target_date"]))
            if f not in prices.index or t not in prices.index:
                print(f"[PENDING] {stock} {t.date()} 缺少指定交易日價格；不順延");continue
            old,new=map(float,(prices.loc[f,"close"],prices.loc[t,"close"]))
            if not all(math.isfinite(v) and v>0 for v in (old,new)):
                print(f"[PENDING] {stock} {t.date()} 收盤無效");continue
            if not math.isclose(old,r["reference_close"],rel_tol=0,abs_tol=1e-8):
                print(f"[PENDING] {stock} {t.date()} 參考收盤已變更；需人工核對");continue
            actual=int(new>old)
            direction="上漲" if actual else "下跌" if new<old else "持平"
            n=c.execute("INSERT OR IGNORE INTO forward_outcomes VALUES(?,?,?,?,?,?)",
                        (r["run_id"],new,actual,direction,now().isoformat(),"FinMind")).rowcount
            inserted+=n
            if n: print(f"[VERIFIED] {stock} {t.date()} | {direction}")
    print(f"[VALIDATE] 新增 {inserted} 筆；原始預測不變")


def status(p):
    with closing(op(p,True)) as c:
        if c.execute("PRAGMA quick_check").fetchone()[0]!="ok" or c.execute("PRAGMA foreign_key_check").fetchone():
            raise ValueError("完整性檢查失敗")
        if c.execute("""SELECT r.run_id FROM forward_runs r
              LEFT JOIN forward_predictions m USING(run_id) LEFT JOIN forward_decisions d USING(run_id)
              GROUP BY r.run_id HAVING COUNT(m.model)!=10 OR COUNT(DISTINCT d.run_id)!=1""").fetchone():
            raise ValueError("批次模型或決策數不符")
        print(f"[DB] {p} | integrity=ok")
        for table in ("forward_runs","forward_predictions","forward_decisions","forward_outcomes"):
            print(f"[TABLE] {table}: {c.execute('SELECT COUNT(*) FROM '+table).fetchone()[0]}")
        print(pd.read_sql_query("""SELECT r.stock,r.feature_date,r.target_date,r.recorded_at,
            d.strategy,d.prediction,ROUND(100*d.up_probability,2) up_pct,
            COALESCE(o.actual_direction,'pending') outcome,r.published
            FROM forward_runs r JOIN forward_decisions d USING(run_id)
            LEFT JOIN forward_outcomes o USING(run_id) ORDER BY r.target_date,r.stock""",c).to_string(index=False))
        if c.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='forward_calendar_corrections'").fetchone():
            print("[CALENDAR CORRECTIONS]")
            print(pd.read_sql_query("""SELECT r.stock,r.feature_date,a.previous_target_date,
                  a.corrected_target_date,a.corrected_at FROM forward_calendar_corrections a
                  JOIN forward_runs r USING(run_id)""",c).to_string(index=False))
        print("[PERFORMANCE] 僅本資料庫已驗證的手動前瞻批次；不含歷史回測")
        print(pd.read_sql_query("""SELECT p.model,COUNT(*) samples,SUM(p.prediction=o.actual) correct,
            ROUND(100.0*AVG(p.prediction=o.actual),2) accuracy_pct
            FROM forward_predictions p JOIN forward_outcomes o USING(run_id) GROUP BY p.model""",c).to_string(index=False))
    print("[END] 未啟用正式網站、發布及排程")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    sub=ap.add_subparsers(dest="command",required=True)
    sub.add_parser("init")
    sub.add_parser("status")
    rec=sub.add_parser("capture")
    rec.add_argument("--stock",required=True)
    rec.add_argument("--feature-date",required=True)
    rec.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    val=sub.add_parser("validate")
    val.add_argument("--stock",required=True)
    fix=sub.add_parser("repair-calendar")
    fix.add_argument("--stock",required=True)
    fix.add_argument("--feature-date",required=True)
    a=ap.parse_args()
    p=path()
    if a.command=="init": init(p)
    elif a.command=="capture": capture(p,a.stock,a.feature_date,a.device)
    elif a.command=="validate": verify(p,a.stock)
    elif a.command=="repair-calendar": repair_calendar(p,a.stock,a.feature_date)
    else: status(p)


if __name__=="__main__":
    main()
