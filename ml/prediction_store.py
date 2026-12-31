"""多模型 SQLite 整合測試：只操作 benchmark_results/multimodel_integration.sqlite3。

預測、模型輸出、實際結果分表；歷史重放不算前瞻績效。
不連接 prediction.db、不使用 FinMind、不發布、不啟動排程。
"""
import argparse
import hashlib
import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd

from . import prediction_engine as engine
from .feature_pipeline import expected_date, localized_at, TW
from .sequence_pipeline import read_audit

DB_NAME = "multimodel_integration.sqlite3"
APP_ID = 0x4D4D4931
SCHEMA_VERSION = 1
SOURCE = "historical_replay"

SCHEMA = """
CREATE TABLE multimodel_runs (
    run_id TEXT PRIMARY KEY,
    source TEXT NOT NULL CHECK(source='historical_replay'),
    stock TEXT NOT NULL,
    feature_date TEXT NOT NULL,
    decision_at TEXT NOT NULL,
    last_training_target_known_at TEXT NOT NULL,
    started_at TEXT NOT NULL,
    completed_at TEXT NOT NULL,
    reference_close REAL NOT NULL CHECK(reference_close>0),
    training_samples INTEGER NOT NULL CHECK(training_samples>=252),
    training_up INTEGER NOT NULL CHECK(training_up>0),
    training_non_up INTEGER NOT NULL CHECK(training_non_up>0),
    engine_version TEXT NOT NULL,
    pipeline_version TEXT NOT NULL,
    source_sha256 TEXT NOT NULL CHECK(length(source_sha256)=64),
    input_sha256 TEXT NOT NULL CHECK(length(input_sha256)=64),
    config_json TEXT NOT NULL,
    probability_unit TEXT NOT NULL CHECK(probability_unit='fraction_0_to_1'),
    model_count INTEGER NOT NULL CHECK(model_count=10),
    successful_models INTEGER NOT NULL CHECK(successful_models BETWEEN 0 AND 10),
    status TEXT NOT NULL CHECK(status IN ('complete','partial','failed')),
    reference_model TEXT NOT NULL CHECK(reference_model='xgboost'),
    reference_available INTEGER NOT NULL CHECK(reference_available IN (0,1)),
    published INTEGER NOT NULL DEFAULT 0 CHECK(published=0),
    CHECK(training_samples=training_up+training_non_up),
    CHECK((status='complete' AND successful_models=model_count) OR
          (status='partial' AND successful_models>0 AND successful_models<model_count) OR
          (status='failed' AND successful_models=0)),
    UNIQUE(source, stock, feature_date)
);
CREATE TABLE multimodel_predictions (
    run_id TEXT NOT NULL REFERENCES multimodel_runs(run_id),
    model TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('ok','failed')),
    prediction INTEGER CHECK(prediction IN (0,1)),
    direction TEXT CHECK(direction IN ('上漲','非上漲')),
    up_probability REAL CHECK(up_probability BETWEEN 0 AND 1),
    non_up_probability REAL CHECK(non_up_probability BETWEEN 0 AND 1),
    raw_confidence REAL CHECK(raw_confidence BETWEEN 0 AND 1),
    elapsed_seconds REAL NOT NULL CHECK(elapsed_seconds>=0),
    device TEXT,
    epochs INTEGER,
    error_type TEXT,
    error_message TEXT,
    PRIMARY KEY(run_id,model),
    CHECK((status='ok' AND prediction IS NOT NULL AND direction IS NOT NULL AND
           up_probability IS NOT NULL AND non_up_probability IS NOT NULL AND raw_confidence IS NOT NULL AND
           abs(up_probability+non_up_probability-1)<=0.000001 AND
           abs(raw_confidence-CASE prediction WHEN 1 THEN up_probability ELSE non_up_probability END)<=0.000001 AND
           direction=CASE prediction WHEN 1 THEN '上漲' ELSE '非上漲' END AND
           device IS NOT NULL AND error_type IS NULL AND error_message IS NULL) OR
          (status='failed' AND prediction IS NULL AND direction IS NULL AND
           up_probability IS NULL AND non_up_probability IS NULL AND raw_confidence IS NULL AND
           device IS NULL AND epochs IS NULL AND error_type IS NOT NULL))
);
CREATE TABLE multimodel_outcomes (
    run_id TEXT PRIMARY KEY REFERENCES multimodel_runs(run_id),
    target_date TEXT NOT NULL,
    target_known_at TEXT NOT NULL,
    actual_close REAL NOT NULL CHECK(actual_close>0),
    actual INTEGER NOT NULL CHECK(actual IN (0,1)),
    actual_direction TEXT NOT NULL CHECK(actual_direction IN ('上漲','下跌','持平')),
    validation_source_sha256 TEXT NOT NULL CHECK(length(validation_source_sha256)=64),
    validated_at TEXT NOT NULL
);
-- 預留決策層；本次不寫入、不選模、不發布。
CREATE TABLE multimodel_decisions (
    run_id TEXT PRIMARY KEY REFERENCES multimodel_runs(run_id),
    policy_version TEXT NOT NULL,
    action TEXT NOT NULL CHECK(action IN ('select','abstain')),
    selected_strategy TEXT,
    reason_json TEXT NOT NULL,
    decision_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    CHECK((action='select' AND selected_strategy IS NOT NULL) OR
          (action='abstain' AND selected_strategy IS NULL))
);
CREATE INDEX multimodel_runs_stock_date ON multimodel_runs(stock,feature_date);
CREATE INDEX multimodel_predictions_model ON multimodel_predictions(model,run_id);
CREATE VIEW multimodel_verified AS
SELECT r.source,r.stock,r.feature_date,p.run_id,p.model,p.prediction,p.up_probability,
       o.target_date,o.actual,
       CASE WHEN p.prediction=o.actual THEN 1 ELSE 0 END AS is_correct
FROM multimodel_runs r JOIN multimodel_predictions p USING(run_id)
JOIN multimodel_outcomes o USING(run_id) WHERE p.status='ok';
"""

RUN_COLUMNS = ("run_id","source","stock","feature_date","decision_at",
               "last_training_target_known_at","started_at","completed_at",
               "reference_close","training_samples","training_up","training_non_up",
               "engine_version","pipeline_version","source_sha256","input_sha256",
               "config_json","probability_unit","model_count","successful_models","status",
               "reference_model","reference_available","published")
PRED_COLUMNS = ("run_id","model","status","prediction","direction","up_probability",
                "non_up_probability","raw_confidence","elapsed_seconds","device","epochs",
                "error_type","error_message")
CONFIG_KEYS = ("features","window","min_train","epochs","batch_size","seed","requested_device","dl_device")


def now():
    return pd.Timestamp.now(tz="UTC").isoformat()


def _path():
    root=Path.cwd().resolve()
    parent=root/"benchmark_results"
    path=parent/DB_NAME
    if parent.is_symlink() or path.is_symlink() or path.resolve().parent!=parent:
        raise ValueError("拒絕使用連結或非預定測試資料庫路徑")
    if path.exists() and not path.is_file():
        raise ValueError("測試資料庫路徑不是一般檔案")
    return path


def _open(path, read_only=False):
    c=sqlite3.connect(path.resolve().as_uri()+("?mode=ro" if read_only else "?mode=rw"),uri=True,timeout=15)
    c.row_factory=sqlite3.Row
    c.execute("PRAGMA foreign_keys=ON")
    try:
        if (c.execute("PRAGMA application_id").fetchone()[0]!=APP_ID or
                c.execute("PRAGMA user_version").fetchone()[0]!=SCHEMA_VERSION):
            raise ValueError("不是本模組的多模型整合測試資料庫")
        return c
    except Exception:
        c.close()
        raise


def init(path):
    if path.exists():
        with closing(_open(path,True)): pass
        return
    path.parent.mkdir(parents=True,exist_ok=True)
    # 專用新檔以排他建立；不覆蓋現有 SQLite。
    with path.open("xb"): pass
    with closing(sqlite3.connect(path)) as c:
        c.executescript(f"BEGIN IMMEDIATE;{SCHEMA}PRAGMA application_id={APP_ID};"
                        f"PRAGMA user_version={SCHEMA_VERSION};COMMIT;")


def _digest(path):
    if not path.is_file() or any(Path(str(path)+s).exists() for s in ("-wal","-journal")):
        raise ValueError("來源快照不存在或仍在寫入")
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def _stock(v):
    v=str(v).strip().split(".")[0]
    if not re.fullmatch(r"\d{4,6}",v): raise ValueError("股票代號異常")
    return v


def _load(path,stock):
    path=Path(path).resolve()
    h=_digest(path)
    b=read_audit(path,stock)
    with closing(sqlite3.connect(path.as_uri()+"?mode=ro",uri=True)) as c:
        meta=c.execute("SELECT audit_json FROM metadata").fetchall()
    if len(meta)!=1: raise ValueError("來源 metadata 異常")
    asof=pd.Timestamp(json.loads(meta[0][0])["asof"])
    if asof.tzinfo is None: raise ValueError("來源快照缺少時區")
    asof=asof.tz_convert("UTC")
    if asof>pd.Timestamp.now(tz="UTC"): raise ValueError("來源快照時間晚於現在")
    b=b.reset_index(drop=True)
    b["date"]=pd.to_datetime(b.date,errors="raise")
    b["decision_at"]=pd.to_datetime(b.decision_at,utc=True,errors="raise")
    b["target_date"]=pd.to_datetime(b.target_date,errors="raise")
    b["target_known_at"]=pd.to_datetime(b.target_known_at,utc=True,errors="raise")
    if (b.empty or b.date.isna().any() or b.date.duplicated().any() or
            not b.date.is_monotonic_increasing or not b.decision_at.eq(localized_at(b.date,TW,21)).all() or
            (b.decision_at>asof).any() or not b.target_date.equals(b.date.shift(-1)) or
            not b.target_known_at.equals(b.decision_at.shift(-1))):
        raise ValueError("快照交易日期或決策時間不一致")
    if _digest(path)!=h: raise ValueError("來源快照在讀取時變更")
    return b,asof,h


def _insert(c,table,columns,rows):
    c.executemany(f"INSERT INTO {table} ({','.join(columns)}) VALUES ({','.join('?' for _ in columns)})",
                  [tuple(r[k] for k in columns) for r in rows])


def _existing(c, stock, day):
    return c.execute("SELECT run_id,source_sha256,status FROM multimodel_runs WHERE source=? AND stock=? AND feature_date=?",
                     (SOURCE,stock,day)).fetchone()


def save_run(path,r):
    if (r["source"]!=SOURCE or r["published"] is not False or r["selected_model"] is not None or
            r["features"]!=list(engine.FEATURES) or r["engine_version"]!=engine.VERSION or
            r["pipeline_version"]!=engine.PIPELINE_VERSION or
            tuple(x["model"] for x in r["models"])!=engine.MODELS or
            len(r["models"])!=10 or
            sum(x["status"]=="ok" for x in r["models"])!=r["successful_models"] or
            r["reference_available"]!=(next(x for x in r["models"] if x["model"]==engine.REFERENCE_MODEL)["status"]=="ok")):
        raise ValueError("不相容或已發布的模型結果")
    # 強制 JSON 可序列化，禁止無限、NaN 或不完整結果。
    json.dumps(r,ensure_ascii=False,allow_nan=False)
    record=dict(r,config_json=json.dumps({k:r[k] for k in CONFIG_KEYS},ensure_ascii=False,allow_nan=False))
    with closing(_open(path)) as c:
        with c:
            c.execute("BEGIN IMMEDIATE")
            old=_existing(c,r["stock"],r["feature_date"])
            if old:
                if old["source_sha256"]!=r["source_sha256"]:
                    raise ValueError("同日已有其他來源快照的紀錄，禁止覆寫")
                return old["run_id"],False
            _insert(c,"multimodel_runs",RUN_COLUMNS,[record])
            _insert(c,"multimodel_predictions",PRED_COLUMNS,[dict(x,run_id=r["run_id"]) for x in r["models"]])
            count=c.execute("SELECT COUNT(*) FROM multimodel_predictions WHERE run_id=?",(r["run_id"],)).fetchone()[0]
            if count!=10: raise RuntimeError("模型紀錄不完整，交易回滾")
    return r["run_id"],True


def record(path,stock,audit,feature_date,device):
    stock=_stock(stock)
    audit=Path(audit).resolve()
    b,asof,h=_load(audit,stock)
    day=expected_date(feature_date) if feature_date else b.date.iloc[-1]
    if not b.date.eq(day).any():
        raise ValueError("指定特徵日不存在於快照")
    day_str=str(day.date())
    with closing(_open(path,True)) as c:
        old=_existing(c,stock,day_str)
    if old:
        if old["source_sha256"]!=h: raise ValueError("同日來源快照不一致，禁止覆寫")
        print(f"[SKIP] {stock} {day_str} 已有批次 {old['run_id']} | {old['status']}，不重訓、不覆寫")
        return old["status"]
    # 歷史重放只能看到選定日期以前的交易列；當日的翌日標籤刻意遮蔽。
    b=b.loc[b.date.le(day)].copy().reset_index(drop=True)
    ix=b.index[-1]
    b.loc[ix,"target_date"]=pd.NaT
    b.loc[ix,"target_known_at"]=pd.NaT
    b.loc[ix,"Target"]=np.nan
    b.loc[ix,"Tomorrow_Close"]=np.nan
    b.loc[ix,["label_ok","eligible"]]=0
    print(f"[REPLAY] {stock} {day_str} | 歷史標籤遮蔽，不使用後續行情",flush=True)
    r=engine.run_models(stock,b,day_str,device=device,source=SOURCE,source_sha256=h,emit=engine.print_model)
    if _digest(audit)!=h: raise ValueError("來源於推論期間變更，拒絕儲存")
    run_id,saved=save_run(path,r)
    print(f"[{'SAVED' if saved else 'SKIP'}] run_id={run_id} | {r['successful_models']}/10 成功 | 未發布")
    print(f"[DB] {path}")
    return r["status"]


def validate(path,stock,audit):
    stock=_stock(stock)
    audit=Path(audit).resolve()
    b,asof,h=_load(audit,stock)
    idx={d:i for i,d in enumerate(b.date)}
    with closing(_open(path)) as c:
        rows=c.execute("""SELECT r.run_id,r.feature_date,r.reference_close
            FROM multimodel_runs r LEFT JOIN multimodel_outcomes o USING(run_id)
            WHERE r.stock=? AND o.run_id IS NULL ORDER BY r.feature_date""",(stock,)).fetchall()
        inserts=[]
        for r in rows:
            ix=idx.get(pd.Timestamp(r["feature_date"]))
            if ix is None or ix+1>=len(b):
                print(f"[PENDING] {stock} {r['feature_date']} 缺少下一交易日資料");continue
            base,nxt=b.iloc[ix],b.iloc[ix+1]
            prices=pd.to_numeric(pd.Series([base.Close,nxt.Close]),errors="coerce")
            if not np.isfinite(prices).all() or not prices.gt(0).all():
                print(f"[PENDING] {stock} {r['feature_date']} 收盤資料不足");continue
            if not np.isclose(prices.iloc[0],r["reference_close"],rtol=0,atol=1e-8):
                raise ValueError(f"{stock} {r['feature_date']} 原始參考收盤與驗證資料不一致")
            known=nxt.decision_at
            label=int(prices.iloc[1]>prices.iloc[0])
            if known>asof or known>pd.Timestamp.now(tz="UTC") or pd.isna(base.Target) or base.label_ok!=1:
                print(f"[PENDING] {stock} {r['feature_date']} 標籤尚未可知");continue
            if base.Target!=label:
                raise ValueError("實際標籤與收盤價不一致")
            direction="上漲" if label else "下跌" if prices.iloc[1]<prices.iloc[0] else "持平"
            inserts.append((r["run_id"],str(nxt.date.date()),known.isoformat(),float(prices.iloc[1]),label,direction,h,now()))
        if _digest(audit)!=h: raise ValueError("驗證資料讀取期間變更")
        with c:
            c.execute("BEGIN IMMEDIATE")
            count=0
            for row in inserts:
                old=c.execute("SELECT target_date,actual_close,actual FROM multimodel_outcomes WHERE run_id=?",(row[0],)).fetchone()
                if old:
                    if tuple(old)!=(row[1],row[3],row[4]):
                        raise ValueError("驗證結果衝突，禁止覆寫")
                    continue
                c.execute("INSERT INTO multimodel_outcomes VALUES(?,?,?,?,?,?,?,?)",row)
                count+=1
        print(f"[VALIDATE] 新驗證 {count} 筆股票日；原始預測不變。持平屬非上漲。")


def status(path):
    with closing(_open(path,True)) as c:
        if c.execute("PRAGMA quick_check").fetchone()[0]!="ok" or c.execute("PRAGMA foreign_key_check").fetchone():
            raise ValueError("資料庫完整性檢查失敗")
        inconsistent=c.execute("""SELECT r.run_id FROM multimodel_runs r
            LEFT JOIN multimodel_predictions p USING(run_id)
            GROUP BY r.run_id HAVING COUNT(p.model)!=r.model_count OR
            SUM(CASE WHEN p.status='ok' THEN 1 ELSE 0 END)!=r.successful_models""").fetchone()
        if inconsistent: raise ValueError("批次與模型紀錄數不一致")
        print(f"[DB] {path} | schema={SCHEMA_VERSION} | integrity=ok")
        for name in ("multimodel_runs","multimodel_predictions","multimodel_outcomes","multimodel_decisions"):
            size=c.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]
            print(f"[TABLE] {name}: {size}")
        print("[RUNS]")
        print(pd.read_sql_query("""SELECT r.stock,r.feature_date,r.status,r.successful_models,r.model_count,
              CASE WHEN o.run_id IS NULL THEN 'pending' ELSE 'verified' END outcome,
              o.target_date,o.actual_direction,r.published
              FROM multimodel_runs r LEFT JOIN multimodel_outcomes o USING(run_id)
              ORDER BY r.feature_date DESC,r.stock""",c).to_string(index=False))
        print("[PERFORMANCE] 歷史重放；僅成功且已驗證模型，非前瞻績效")
        print(pd.read_sql_query("""SELECT model,COUNT(*) samples,SUM(is_correct) correct,
                ROUND(100.0*AVG(is_correct),2) accuracy_pct FROM multimodel_verified
                GROUP BY model ORDER BY model""",c).to_string(index=False))
        print("[END] 未啟用正式決策、發布或排程。")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    sub=ap.add_subparsers(dest="command",required=True)
    sub.add_parser("init")
    sub.add_parser("status")
    for name in ("record","validate"):
        p=sub.add_parser(name)
        p.add_argument("--stock",required=True)
        p.add_argument("--from-audit",required=True,type=Path)
        if name=="record":
            p.add_argument("--feature-date")
            p.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    a=ap.parse_args()
    path=_path()
    if a.command=="init":
        init(path);print(f"[INIT] {path} | schema={SCHEMA_VERSION}")
    elif a.command=="status":
        status(path)
    elif a.command=="record":
        state=record(path,a.stock,a.from_audit,a.feature_date,a.device)
        if state!="complete": raise SystemExit(1)
    else:
        validate(path,a.stock,a.from_audit)


if __name__=="__main__":
    main()
