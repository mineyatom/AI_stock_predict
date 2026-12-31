"""產業類股指數資料稽核（研究專用）。
沿用融資融券研究的來源快照，只讀正式資料之外的研究資料庫。
FinMind 日線一次查一個類股；TWSE 盤後收盤指數抽樣交叉核對。
不訓練、不補值、不使用同日指數，不修改正式系統。
"""
import argparse
import json
import os
import sqlite3
import time
from contextlib import closing
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from experiments.margin_research import (load_source, readonly, digest, now,
                                         check_version as check_margin_version, append)

VERSION = "sector_audit_1"
# 固定研究映射；不是逐期產業分類歷史。FinMind ID 需現場回傳確認。
MAP = {
    "2330": ("Semiconductor", "半導體類指數"),
    "2317": ("OtherElectronic", "其他電子類指數"),
    "1303": ("Plastics", "塑膠類指數"),
    "1101": ("Cement", "水泥類指數"),
    "2603": ("ShippingTransportation", "航運類指數"),
    "2882": ("FinancialInsurance", "金融保險類指數"),
}
FEATURES = ("sector_return_1", "sector_return_5", "sector_volatility_10",
            "sector_vs_market_1", "sector_vs_market_5", "stock_vs_sector_1")
POLICY = ("前一大盤交易日收盤值及之前資料；歷史供應商快照非逐時點驗證。"
          "固定產業映射；未確認歷史成分及實際發布時間。缺值不補。")
TWSE_URL = "https://www.twse.com.tw/rwd/zh/afterTrading/MI_INDEX"
SAMPLE_COUNT = 12


def read_sources(path):
    path = Path(path).resolve()
    with closing(readonly(path)) as c:
        check_margin_version(c)
        rows = c.execute("SELECT stock,source_path,sha256 FROM sources WHERE fetched_at IS NOT NULL").fetchall()
    if {s for s,_,_ in rows} != set(MAP):
        raise ValueError("需要前次六股完整融資融券快照")
    out = {}
    for s,p,h in rows:
        stock,real,sha,b = load_source(p)
        if s!=stock or h!=sha:
            raise ValueError(f"{s} 原始回測資料庫指紋不符")
        with closing(readonly(real)) as c:
            f=pd.read_sql_query("SELECT date, Return, Market_Return FROM audited_features ORDER BY date",c)
        f["date"]=pd.to_datetime(f.date,errors="raise").dt.normalize()
        b=b.merge(f,on="date",how="left",validate="one_to_one")
        if digest(real)!=sha:
            raise ValueError(f"{s} 讀取時來源變更")
        out[s]=(real,sha,b)
    return out


def normalize(raw, sector, b):
    if raw.empty or not {"date","stock_id","close"}.issubset(raw.columns):
        raise ValueError(f"{sector} FinMind 回傳空白或缺 date / stock_id / close")
    d=raw.copy()
    d["date"]=pd.to_datetime(d.date,errors="raise").dt.normalize()
    if d.date.isna().any() or not d.stock_id.astype(str).eq(sector).all():
        raise ValueError(f"{sector} 回傳日期或指數代號錯誤")
    d=d.drop_duplicates()
    if d.date.duplicated().any() or not d.date.isin(b.date).all():
        raise ValueError(f"{sector} 重複日期或非稽核交易日")
    d=d.sort_values("date").reset_index(drop=True)
    val=pd.to_numeric(d.close,errors="coerce")
    return pd.DataFrame({"date":d.date,"close":val.where(np.isfinite(val)&val.gt(0)),
                        "raw_json":[json.dumps(r,ensure_ascii=False,allow_nan=False) for r in
                                     json.loads(d.to_json(orient="records",date_format="iso"))]})


def align(b,raw):
    a=b.copy()
    x=a[["date"]].merge(raw[["date","close"]],on="date",how="left",validate="one_to_one")
    close=x.close
    r=close.pct_change(fill_method=None)
    r5=(close/close.shift(5)-1).where(close.rolling(6).count().eq(6))
    vol=r.rolling(10,min_periods=10).std()
    market=pd.to_numeric(a.Market_Return,errors="coerce").replace([np.inf,-np.inf],np.nan)
    market5=(1+market).where(market.gt(-1)).rolling(5,min_periods=5).apply(np.prod,raw=True)-1
    stock=pd.to_numeric(a.Return,errors="coerce").replace([np.inf,-np.inf],np.nan)
    features=pd.DataFrame(dict(sector_return_1=r,sector_return_5=r5,
                               sector_volatility_10=vol,sector_vs_market_1=r-market,
                               sector_vs_market_5=r5-market5,stock_vs_sector_1=stock-r))
    # 所有候選一律使用前一『大盤交易列』；缺資料不跳過補齊。
    a=a[["date","decision_at","eligible","features_ok"]].rename(columns={"date":"feature_date","features_ok":"original_features_ok"})
    a["expected_source_date"]=x.date.shift(1)
    a["sector_close"]=close.shift(1)
    a["source_date"]=a.expected_source_date.where(a.sector_close.notna())
    for name in FEATURES:
        a[name]=features[name].shift(1).replace([np.inf,-np.inf],np.nan)
    a["sector_features_ok"]=a[list(FEATURES)].notna().all(axis=1)
    if not a.loc[a.source_date.notna(),"source_date"].lt(a.loc[a.source_date.notna(),"feature_date"]).all():
        raise AssertionError("時間對齊錯誤")
    valid=a.eligible.eq(1)
    recent=a.loc[valid].tail(60)
    flat=x.date[close.notna()&close.eq(close.shift(1))]
    m=dict(market_rows=len(a),raw_rows=len(raw),missing_raw_days=int((~x.date.isin(raw.date)).sum()),
           invalid_close_rows=int(raw.close.isna().sum()),flat_close_days=len(flat),
           eligible_rows=int(valid.sum()),usable_feature_rows=int((valid&a.sector_features_ok).sum()),
           recent_days=len(recent),recent_usable=int(recent.sector_features_ok.sum()),
           same_day_matches=int(a.source_date.eq(a.feature_date).sum()))
    return a,m,flat


def parse_twse(payload,day):
    if payload.get("stat")!="OK" or str(payload.get("date","")).replace("-","")!=day.strftime("%Y%m%d"):
        raise ValueError("TWSE 查詢失敗或日期不符")
    wanted={name for _,name in MAP.values()}
    found={}
    for table in payload.get("tables",[]):
        fields=[str(x).strip() for x in table.get("fields",[])]
        if "收盤指數" not in fields:
            continue
        # 只接受價格指數表；避免名義相似的報酬指數。
        if "報酬指數" in str(table.get("title","")):
            continue
        ix=fields.index("收盤指數")
        names=[i for i,x in enumerate(fields) if x in ("指數","指數名稱")]
        if len(names)!=1:
            continue
        j=names[0]
        for row in table.get("data",[]):
            if len(row)<=max(j,ix) or str(row[j]).strip() not in wanted:
                continue
            name=str(row[j]).strip()
            try:val=float(str(row[ix]).replace(",",""))
            except (ValueError,TypeError):continue
            if not np.isfinite(val) or val<=0:continue
            if name in found and not np.isclose(found[name],val,atol=.001,rtol=0):
                raise ValueError("TWSE 同名價格指數有衝突")
            found[name]=val
    if set(found)!=wanted:
        raise ValueError("TWSE 缺少指定類股收盤指數："+",".join(sorted(wanted-set(found))))
    return found


def fetch_twse(day):
    params = urlencode({"date": day.strftime("%Y%m%d"), "type": "ALLBUT0999", "response": "json"})
    req = Request(TWSE_URL + "?" + params, headers={"Accept": "application/json", "User-Agent": "Mozilla/5.0"})
    with urlopen(req, timeout=25) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return parse_twse(payload, day)


def init(c,src_hash,sources):
    c.executescript("""
    CREATE TABLE metadata(version TEXT, created_at TEXT, margin_sha256 TEXT, policy TEXT);
    CREATE TABLE sources(stock TEXT PRIMARY KEY,source_path TEXT,sha256 TEXT,sector_id TEXT,sector_name TEXT,fetched_at TEXT);
    CREATE TABLE raw_sector(stock TEXT,date TEXT,close REAL,raw_json TEXT,PRIMARY KEY(stock,date));
    CREATE TABLE aligned_sector_features(stock TEXT,feature_date TEXT,decision_at TEXT,
        eligible INTEGER,original_features_ok INTEGER,expected_source_date TEXT,sector_close REAL,source_date TEXT,
        sector_return_1 REAL,sector_return_5 REAL,sector_volatility_10 REAL,sector_vs_market_1 REAL,
        sector_vs_market_5 REAL,stock_vs_sector_1 REAL,sector_features_ok INTEGER,PRIMARY KEY(stock,feature_date));
    CREATE TABLE coverage(stock TEXT PRIMARY KEY,market_rows INTEGER,raw_rows INTEGER,missing_raw_days INTEGER,
        invalid_close_rows INTEGER,flat_close_days INTEGER,eligible_rows INTEGER,usable_feature_rows INTEGER,
        recent_days INTEGER,recent_usable INTEGER,same_day_matches INTEGER);
    CREATE TABLE check_days(date TEXT PRIMARY KEY,reason TEXT);
    CREATE TABLE official_checks(stock TEXT,date TEXT,finmind_close REAL,twse_close REAL,difference REAL,
        status TEXT,checked_at TEXT,PRIMARY KEY(stock,date));
    """)
    with c:
        c.execute("INSERT INTO metadata VALUES(?,?,?,?)",(VERSION,now(),src_hash,POLICY))
        c.executemany("INSERT INTO sources VALUES(?,?,?,?,?,NULL)",
                      [(s,str(p),h,*MAP[s]) for s,(p,h,_) in sources.items()])


def checked(c):
    if c.execute("SELECT version FROM metadata").fetchall()!=[(VERSION,)]:
        raise ValueError("不相容的類股研究資料庫")


def check_plan(c,sources):
    # 共同曆日，固定12個分散樣本；另挑選最多8個重複收盤可疑日期。
    dates=sorted(set.intersection(*(set(b.date) for _,_,b in sources.values())))
    if len(dates)<SAMPLE_COUNT:
        raise ValueError("共同交易日不足")
    chosen={dates[i]:"fixed_sample" for i in np.linspace(0,len(dates)-1,SAMPLE_COUNT,dtype=int)}
    raw=pd.read_sql_query("SELECT stock,date,close FROM raw_sector",c)
    raw["date"]=pd.to_datetime(raw.date)
    table=raw.pivot(index="date",columns="stock",values="close").reindex(dates)
    suspicious=(table.eq(table.shift(1)).sum(axis=1)>0) | (table.apply(lambda x:x.dropna().duplicated().any(),axis=1))
    flags=table.index[suspicious]
    for d in flags:
        if d not in chosen and sum(v=="anomaly_sample" for v in chosen.values())<8:
            chosen[d]="anomaly_sample"
    with c:
        c.executemany("INSERT INTO check_days VALUES(?,?)",[(str(d.date()),r) for d,r in sorted(chosen.items())])
    print(f"[CHECK PLAN] 固定 {SAMPLE_COUNT} 日；可疑日期 {len(flags)} 日；總抽樣 {len(chosen)} 日",flush=True)


def show(c):
    checked(c)
    print("\n[COVERAGE] 類股資料完整性，不是準確率")
    print(pd.read_sql_query("""SELECT s.stock,s.sector_id,c.market_rows,c.raw_rows,c.missing_raw_days,
        c.invalid_close_rows,c.flat_close_days,c.eligible_rows,c.usable_feature_rows,c.recent_days,c.recent_usable,c.same_day_matches,
        100.0*c.usable_feature_rows/NULLIF(c.eligible_rows,0) coverage_pct,
        100.0*c.recent_usable/NULLIF(c.recent_days,0) recent_pct
        FROM sources s LEFT JOIN coverage c ON s.stock=c.stock""",c).to_string(index=False))
    print("\n[OFFICIAL CHECK] FinMind 對 TWSE 收盤指數")
    print(pd.read_sql_query("""SELECT s.stock,s.sector_id,COUNT(o.date) checked,
        SUM(CASE WHEN o.status='match' THEN 1 ELSE 0 END) matched,
        SUM(CASE WHEN o.status='mismatch' THEN 1 ELSE 0 END) mismatched,
        SUM(CASE WHEN o.status='missing_finmind' THEN 1 ELSE 0 END) missing_finmind
        FROM sources s LEFT JOIN official_checks o USING(stock) GROUP BY s.stock,s.sector_id""",c).to_string(index=False))
    bad=pd.read_sql_query("SELECT stock,date,finmind_close,twse_close,difference,status FROM official_checks WHERE status!='match' ORDER BY date,stock",c)
    if len(bad):
        print("\n[MISMATCH]");print(bad.to_string(index=False))
    done=c.execute("SELECT COUNT(*) FROM sources WHERE fetched_at IS NOT NULL").fetchone()[0]
    plan=c.execute("SELECT COUNT(*) FROM check_days").fetchone()[0]
    complete=c.execute("SELECT COUNT(*) FROM official_checks").fetchone()[0]
    ok=done==len(MAP) and plan>=SAMPLE_COUNT and complete==plan*len(MAP) and bad.empty
    print(f"[AUDIT] {'sample_match_only' if ok else 'needs_review'} | 已取得 {done}/{len(MAP)} 類股 | 已核對 {complete}/{plan*len(MAP)} 筆")
    print("抽樣相符仍不代表全歷史正確；不自動接受為正式特徵。")
    print(POLICY)


def collect(args):
    mp=args.margin_db.resolve()
    src_hash=digest(mp)
    sources=read_sources(mp)
    if args.resume:
        out=args.resume.resolve()
        with closing(readonly(out)) as c:
            checked(c)
            if c.execute("SELECT margin_sha256 FROM metadata").fetchone()[0]!=src_hash:
                raise ValueError("續跑來源資料庫不同")
    else:
        folder=Path("benchmark_results");folder.mkdir(exist_ok=True)
        out=(folder/f"sector_data_{datetime.now():%Y%m%d_%H%M%S_%f}.sqlite3").resolve()
        with out.open("xb"):pass
        with closing(sqlite3.connect(out)) as c:init(c,src_hash,sources)
    print(f"研究資料庫：{out}",flush=True)
    with closing(sqlite3.connect(out)) as c:
        complete={r[0] for r in c.execute("SELECT stock FROM sources WHERE fetched_at IS NOT NULL")}
        api=None
        for stock,(path,sha,b) in sources.items():
            if stock in complete:
                print(f"[SKIP] {stock} 已完成，不再呼叫 FinMind",flush=True);continue
            if api is None:
                from dotenv import load_dotenv
                from FinMind.data import DataLoader
                load_dotenv()
                api=DataLoader()
                token=os.getenv("FINMIND_API_TOKEN")
                if token:
                    try:api.login_by_token(api_token=token)
                    except Exception:raise RuntimeError("FinMind 登入失敗") from None
            sector,label=MAP[stock]
            print(f"[DATA] {stock} {label} | {sector} | {b.date.iloc[0].date()} ~ {b.date.iloc[-1].date()}",flush=True)
            try:
                raw=api.taiwan_stock_daily(stock_id=sector,start_date=str(b.date.iloc[0].date()),
                                           end_date=str(b.date.iloc[-1].date()))
            except Exception:raise RuntimeError(f"{sector} FinMind 查詢失敗，請確認額度、資料代號及權限") from None
            raw=normalize(raw,sector,b)
            a,metrics,_=align(b,raw)
            with c:
                append(c,"raw_sector",stock,raw)
                append(c,"aligned_sector_features",stock,a)
                append(c,"coverage",stock,pd.DataFrame([metrics]))
                c.execute("UPDATE sources SET fetched_at=? WHERE stock=?",(now(),stock))
            print(f"[SAVED] {stock} | {len(raw)} 筆 | 最近有效 {metrics['recent_usable']}/{metrics['recent_days']}",flush=True)
        if not c.execute("SELECT COUNT(*) FROM check_days").fetchone()[0]:check_plan(c,sources)
        pending=c.execute("""SELECT date FROM check_days WHERE date NOT IN
            (SELECT date FROM official_checks GROUP BY date HAVING COUNT(*)=?) ORDER BY date""",(len(MAP),)).fetchall()
        raw=pd.read_sql_query("SELECT stock,date,close FROM raw_sector",c)
        raw["date"]=pd.to_datetime(raw.date).dt.strftime("%Y-%m-%d")
        lookup=raw.set_index(["stock","date"]).close.to_dict()
        if pending:
            for i,(date,) in enumerate(pending,1):
                print(f"[TWSE] {i}/{len(pending)} {date}",flush=True)
                official=fetch_twse(pd.Timestamp(date))
                rows=[]
                for stock,(_,label) in MAP.items():
                    f=lookup.get((stock,date),np.nan); t=official[label]
                    status="missing_finmind" if not np.isfinite(f) else ("match" if abs(f-t)<=.011 else "mismatch")
                    rows.append((stock,date,None if not np.isfinite(f) else float(f),t,
                                 None if not np.isfinite(f) else float(f-t),status,now()))
                with c:c.executemany("INSERT INTO official_checks VALUES(?,?,?,?,?,?,?)",rows)
                if i<len(pending):time.sleep(3)
        show(c)
    if digest(mp)!=src_hash or any(digest(p)!=h for p,h,_ in sources.values()):
        raise ValueError("來源資料在執行期間變更")
    print("結束：獨立研究 SQLite，未訓練，未修改正式系統。")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    sub=ap.add_subparsers(dest="command",required=True)
    run=sub.add_parser("collect")
    run.add_argument("--margin-db",required=True,type=Path)
    run.add_argument("--resume",type=Path)
    status=sub.add_parser("status")
    status.add_argument("--sector-db",required=True,type=Path)
    args=ap.parse_args()
    try:
        if args.command=="collect":collect(args)
        else:
            with closing(readonly(args.sector_db)) as c:show(c)
    except Exception as e:
        print(f"[ERROR] {type(e).__name__}: {e}" if isinstance(e,(ValueError,RuntimeError,sqlite3.Error,ImportError))
              else f"[ERROR] {type(e).__name__}；請確認網路與資料來源。")
        print("若已建立研究資料庫，使用 --resume 路徑續跑（已保存資料不重取）。")
        raise SystemExit(1)


if __name__=="__main__":main()
