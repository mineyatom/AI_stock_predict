"""融資融券資料擴充稽核（研究專用，不訓練模型或修改正式系統）。

從專案根目錄執行：
python -m experiments.margin_research collect --db 研究資料庫...
python -m experiments.margin_research status --margin-db 新研究資料庫
"""
import argparse
import hashlib
import json
import re
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

VERSION = "margin-audit-1"
DATASET = "TaiwanStockMarginPurchaseShortSale"
FIELDS = {"margin_balance": "MarginPurchaseTodayBalance",
          "short_balance": "ShortSaleTodayBalance"}
FEATURES = tuple(f"{kind}_{suffix}" for kind in ("margin", "short")
                 for suffix in ("log_balance", "change_1", "change_5"))
POLICY = ("僅使用前一個大盤交易日資料；假設於下一交易日決策截點可知；"
          "FinMind 歷史快照未證明實際發布時間或歷史修訂；不補值、不跳過缺失交易日。")


def now():
    return datetime.now(timezone.utc).isoformat()


def readonly(path):
    return sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_source(path):
    path = Path(path).resolve()
    if not path.is_file():
        raise ValueError(f"來源不存在：{path}")
    with closing(readonly(path)) as c:
        meta = c.execute("SELECT stock FROM metadata").fetchall()
        b = pd.read_sql_query(
            "SELECT date,decision_at,eligible,features_ok FROM audited_features ORDER BY date", c)
    if len(meta) != 1 or not re.fullmatch(r"\d{4,6}", str(meta[0][0])):
        raise ValueError(f"非單股稽核資料庫：{path}")
    stock = str(meta[0][0])
    b["date"] = pd.to_datetime(b.date, errors="raise").dt.normalize()
    b["decision_at"] = pd.to_datetime(b.decision_at, utc=True, errors="raise")
    if (b.empty or b.date.isna().any() or b.date.duplicated().any()
            or not b.date.is_monotonic_increasing or b.decision_at.isna().any()
            or not b.decision_at.is_monotonic_increasing
            or b.decision_at.duplicated().any()
            or not b.eligible.isin([0, 1]).all()
            or not b.features_ok.isin([0, 1]).all()):
        raise ValueError(f"{stock} 稽核日期或旗標異常")
    local = b.decision_at.dt.tz_convert("Asia/Taipei").dt.tz_localize(None)
    if not local.dt.normalize().eq(b.date).all() or not local.dt.hour.eq(21).all():
        raise ValueError(f"{stock} 預期台北時間當日21:00決策截點")
    return stock, path, digest(path), b


def normalize(raw, stock, start, end):
    required = {"date", "stock_id", *FIELDS.values()}
    if raw.empty or not required.issubset(raw.columns):
        raise ValueError(f"{stock} 資料空白或缺欄位：{sorted(required - set(raw.columns))}")
    d = raw.copy()
    d["date"] = pd.to_datetime(d.date, errors="raise").dt.normalize()
    if d.date.isna().any() or not d.stock_id.astype(str).eq(stock).all():
        raise ValueError(f"{stock} 日期或股票代號不符")
    d = d.drop_duplicates()
    if d.date.duplicated().any():
        raise ValueError(f"{stock} 日期重複但內容不同，停止，請核查")
    if not d.date.between(start, end).all():
        raise ValueError(f"{stock} 回傳日期超出請求區間")
    d = d.sort_values("date").reset_index(drop=True)
    out = d[["date"]].copy()
    for name, field in FIELDS.items():
        x = pd.to_numeric(d[field], errors="coerce")
        out[name] = x.where(np.isfinite(x) & (x >= 0))
    # 保留原始欄位，供日後查核 FinMind 回傳內容。
    out["raw_json"] = [json.dumps(r, ensure_ascii=False, allow_nan=False)
                       for r in json.loads(d.to_json(orient="records", date_format="iso"))]
    return out


def align(b, raw):
    if not raw.date.isin(b.date).all():
        raise ValueError("融資融券存在大盤稽核快照沒有的日期，請核查")
    calendar = b[["date", "decision_at", "eligible", "features_ok"]].copy()
    source = calendar[["date"]].merge(raw.drop(columns="raw_json"), on="date",
                                      how="left", indicator=True, validate="one_to_one")
    source["matched"] = source["_merge"].eq("both")
    for kind in ("margin", "short"):
        v = source[kind + "_balance"]
        source[kind + "_log_balance"] = np.log1p(v)
        for k in (1, 5):
            old = v.shift(k)
            denominator = v + old
            valid = v.rolling(k + 1, min_periods=k + 1).count().eq(k + 1)
            # 對稱相對變動率；雙方為已觀測的真實零值時才設為 0。
            change = ((v - old) / denominator).where(valid & denominator.gt(0))
            source[f"{kind}_change_{k}"] = change.mask(valid & denominator.eq(0), 0.0)
    a = calendar.rename(columns={"date": "feature_date", "features_ok": "original_features_ok"})
    a["expected_source_date"] = source.date.shift(1)
    a["matched"] = source.matched.shift(1, fill_value=False)
    a["source_date"] = a.expected_source_date.where(a.matched)
    a["assumed_available_at"] = a.decision_at.where(a.matched)
    for k in (*FIELDS, *FEATURES):
        a[k] = source[k].shift(1)
    a["margin_features_ok"] = a[list(FEATURES)].notna().all(axis=1)
    if not a.loc[a.matched, "source_date"].lt(a.loc[a.matched, "feature_date"]).all():
        raise AssertionError("禁止使用同日或未來融資融券資料")
    eligible = a.eligible.eq(1)
    recent = a.loc[eligible].tail(60)
    metrics = dict(market_rows=len(a), raw_rows=len(raw), expected_rows=max(len(a)-1, 0),
                   matched_rows=int(a.matched.sum()), missing_raw_days=int((~source.matched).sum()),
                   invalid_balance_rows=int(raw[list(FIELDS)].isna().any(axis=1).sum()),
                   eligible_rows=int(eligible.sum()),
                   usable_feature_rows=int((eligible & a.margin_features_ok).sum()),
                   recent_days=len(recent), recent_usable=int(recent.margin_features_ok.sum()),
                   same_day_matches=int((a.source_date == a.feature_date).sum()))
    return a, metrics


def scalar(v):
    if pd.isna(v):
        return None
    if isinstance(v, pd.Timestamp):
        return v.isoformat()
    if isinstance(v, (bool, np.bool_)):
        return int(v)
    return v.item() if isinstance(v, np.generic) else v


def append(c, table, stock, frame):
    cols = ["stock", *frame.columns]
    names = ",".join('"' + k + '"' for k in cols)
    rows = [(stock, *(scalar(x) for x in row)) for row in frame.itertuples(index=False, name=None)]
    c.executemany(f"INSERT INTO {table} ({names}) VALUES ({','.join('?' for _ in cols)})", rows)


def init(c, sources):
    c.executescript("""
    CREATE TABLE metadata (version TEXT NOT NULL, created_at TEXT, dataset TEXT, policy TEXT);
    CREATE TABLE sources (stock TEXT PRIMARY KEY, source_path TEXT, sha256 TEXT, fetched_at TEXT);
    CREATE TABLE raw_margin (stock TEXT, date TEXT, margin_balance REAL,
        short_balance REAL, raw_json TEXT, PRIMARY KEY(stock,date));
    CREATE TABLE aligned_margin_features (stock TEXT, feature_date TEXT, decision_at TEXT,
        eligible INTEGER, original_features_ok INTEGER, expected_source_date TEXT,
        matched INTEGER, source_date TEXT, assumed_available_at TEXT,
        margin_balance REAL, short_balance REAL,
        margin_log_balance REAL, margin_change_1 REAL, margin_change_5 REAL,
        short_log_balance REAL, short_change_1 REAL, short_change_5 REAL,
        margin_features_ok INTEGER, PRIMARY KEY(stock,feature_date));
    CREATE TABLE coverage (stock TEXT PRIMARY KEY, market_rows INTEGER, raw_rows INTEGER,
        expected_rows INTEGER, matched_rows INTEGER, missing_raw_days INTEGER,
        invalid_balance_rows INTEGER, eligible_rows INTEGER, usable_feature_rows INTEGER,
        recent_days INTEGER, recent_usable INTEGER, same_day_matches INTEGER);
    """)
    with c:
        c.execute("INSERT INTO metadata VALUES (?,?,?,?)", (VERSION, now(), DATASET, POLICY))
        c.executemany("INSERT INTO sources VALUES (?,?,?,NULL)",
                      [(s, str(p), h) for s, p, h, _ in sources])


def check_version(c):
    rows = c.execute("SELECT version FROM metadata").fetchall()
    if rows != [(VERSION,)]:
        raise ValueError("不是相容的融資融券研究資料庫")


def show(c):
    check_version(c)
    print("[COVERAGE] 尚未取得、缺值與時間對齊")
    df = pd.read_sql_query("""
        SELECT s.stock, c.market_rows, c.raw_rows, c.matched_rows,
               c.missing_raw_days, c.invalid_balance_rows, c.eligible_rows,
               c.usable_feature_rows, c.recent_days, c.recent_usable,
               100.0*c.usable_feature_rows/NULLIF(c.eligible_rows,0) AS coverage_pct,
               100.0*c.recent_usable/NULLIF(c.recent_days,0) AS recent_coverage_pct,
               c.same_day_matches,
               CASE WHEN s.fetched_at IS NULL THEN 'pending' ELSE 'collected' END AS status
        FROM sources s LEFT JOIN coverage c USING(stock) ORDER BY s.stock
    """, c)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print("coverage 為新特徵可用率，非準確率。")
    print(POLICY)


def collect(args):
    sources = [load_source(p) for p in args.db]
    if len({s[0] for s in sources}) != len(sources):
        raise ValueError("每支股票只可指定一份來源快照")
    if args.resume:
        out = Path(args.resume).resolve()
        if not out.is_file():
            raise ValueError("續跑資料庫不存在")
        if out in {p for _, p, _, _ in sources}:
            raise ValueError("不能寫入來源資料庫")
        # 先唯讀核對種類、來源 SHA；不可誤寫正式 DB。
        with closing(readonly(out)) as c:
            check_version(c)
            prior = dict(c.execute("SELECT stock,sha256 FROM sources"))
        if prior != {s: h for s, _, h, _ in sources}:
            raise ValueError("續跑來源不一致")
    else:
        folder = Path("benchmark_results")
        folder.mkdir(exist_ok=True)
        out = folder / ("margin_data_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".sqlite3")
        # 排他建立，避免碰撞或覆寫。
        with out.open("xb"):
            pass
        out = out.resolve()
        with closing(sqlite3.connect(out)) as c:
            init(c, sources)
    print(f"研究資料庫：{out}", flush=True)
    with closing(sqlite3.connect(out)) as c:
        completed = {r[0] for r in c.execute("SELECT stock FROM sources WHERE fetched_at IS NOT NULL")}
        api = None
        for stock, path, sha, b in sources:
            if stock in completed:
                print(f"[SKIP] {stock} 已完成，不重取", flush=True)
                continue
            if api is None:
                import os
                from dotenv import load_dotenv
                from FinMind.data import DataLoader
                load_dotenv()
                api = DataLoader()
                token = os.getenv("FINMIND_API_TOKEN")
                if token:
                    try:
                        api.login_by_token(api_token=token)
                    except Exception:
                        raise RuntimeError("FinMind 登入失敗") from None
            start, end = b.date.iloc[0], b.date.iloc[-1]
            print(f"[DATA] {stock} {start.date()} ~ {end.date()}（一次資料查詢）", flush=True)
            try:
                raw = api.taiwan_stock_margin_purchase_short_sale(
                    stock_id=stock, start_date=str(start.date()), end_date=str(end.date()))
            except Exception:
                raise RuntimeError("FinMind 查詢失敗") from None
            fetched = now()
            raw = normalize(raw, stock, start, end)
            a, metrics = align(b, raw)
            with c:
                append(c, "raw_margin", stock, raw)
                append(c, "aligned_margin_features", stock, a)
                append(c, "coverage", stock, pd.DataFrame([metrics]))
                c.execute("UPDATE sources SET fetched_at=? WHERE stock=?", (fetched, stock))
            print(f"[SAVED] {stock} | {metrics['raw_rows']} 筆 | 最近有效 "
                  f"{metrics['recent_usable']}/{metrics['recent_days']}", flush=True)
        show(c)
    print("完成：僅儲存獨立研究 SQLite；未訓練模型、未修改正式系統。")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    run = sub.add_parser("collect")
    run.add_argument("--db", nargs="+", required=True, type=Path)
    run.add_argument("--resume", type=Path, help="續跑未完成股票，須提供相同來源快照")
    status = sub.add_parser("status")
    status.add_argument("--margin-db", required=True, type=Path)
    a = ap.parse_args()
    try:
        if a.command == "collect":
            collect(a)
        else:
            with closing(readonly(a.margin_db)) as c:
                show(c)
    except Exception as exc:
        # API SDK 例外內容可能包含憑證或請求網址，不直接印出。
        if isinstance(exc, (ValueError, sqlite3.Error, ImportError, OSError)):
            print(f"[ERROR] {type(exc).__name__}: {exc}")
        else:
            print(f"[ERROR] {type(exc).__name__}；請檢查資料來源與額度。")
        print("若已建立研究資料庫，可使用 --resume 原路徑與相同 --db 續跑。")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
