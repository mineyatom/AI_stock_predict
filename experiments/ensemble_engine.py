"""十模型集成引擎：等權、歷史 Brier 加權與 Top-3 加權。
使用決策前已知的同股共同歷史。原始機率未校準，不代表可靠的正確機率。
唯讀重放研究或 Shadow SQLite，不重訓、不呼叫 API、不接正式排程。
"""
import argparse
from contextlib import closing
from datetime import datetime
import json
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

from experiments.model_selector import checked, select, metrics, ro, VERSION as SELECTOR
from experiments.model_analysis import load_history, NAMES, BASELINES

ROOT = Path("benchmark_results")
VERSION = "ensemble_engine_1"
METHODS = ("soft_voting", "weighted_voting", "topk_weighted")
LOOKBACK, MIN_HISTORY, MIN_CLASS, TOP_K = 60, 30, 5, 3
BRIER_FLOOR = .01
CONFIG = json.dumps(dict(version=VERSION, models=list(NAMES), methods=METHODS,
                         lookback=LOOKBACK, min_history=MIN_HISTORY,
                         min_class=MIN_CLASS, top_k=TOP_K,
                         brier_floor=BRIER_FLOOR, threshold=.5,
                         selector=SELECTOR), sort_keys=True)


def combine(history_p, history_y, current_p, current_pred):
    """依固定模型順序集成；不接受當日答案。歷史須為已知且按日期排序。"""
    hp = np.asarray(history_p, dtype=float)
    y = np.asarray(history_y)
    cp, cd = checked(current_p, current_pred)
    n = len(NAMES)
    if (y.ndim != 1 or hp.shape != (len(y), n) or cp.shape != (n,)
            or not np.isfinite(hp).all() or np.any((hp < 0) | (hp > 1))
            or not np.isin(y, [0, 1]).all()):
        raise ValueError("集成輸入的模型數、機率或歷史標籤錯誤")
    hp, y = hp[-LOOKBACK:], y[-LOOKBACK:]
    brier = ((hp - y[:, None]) ** 2).mean(axis=0) if len(y) else np.full(n, np.nan)
    reason = ("fallback_insufficient_history" if len(y) < MIN_HISTORY else
              "fallback_class_balance" if min((y == 0).sum(), (y == 1).sum()) < MIN_CLASS
              else "historical_brier")
    equal = np.full(n, 1/n)
    weighted = equal.copy()
    top = equal.copy()
    if reason == "historical_brier":
        w = 1/np.maximum(brier, BRIER_FLOOR)
        weighted = w / w.sum()
        idx = sorted(range(n), key=lambda j: (brier[j], j))[:TOP_K]
        top = np.zeros(n)
        top[idx] = w[idx] / w[idx].sum()
    results, members = [], []
    for method, weights, status in zip(METHODS, (equal, weighted, top),
                                      ("equal_weight", reason, reason)):
        p = float(np.clip(cp @ weights, 0, 1))
        used = weights > 0
        results.append(dict(strategy=method, up_probability=p, prediction=int(p >= .5),
                            history_samples=len(y), weight_status=status,
                            member_count=int(used.sum()),
                            raw_vote_up_rate=float(cd.mean()),
                            member_vote_up_rate=float(cd[used].mean())))
        members.extend(dict(strategy=method, model=name, weight=float(weights[j]),
                            historical_brier=float(brier[j]) if np.isfinite(brier[j]) else None,
                            model_probability=float(cp[j]), model_prediction=int(cd[j]),
                            selected=int(used[j])) for j, name in enumerate(NAMES))
    return results, members


def benchmark(args):
    comparisons, decisions, members = [], [], []
    seen = set()
    for path in args.db:
        stock, days, p, pred = load_history(path)
        if stock in seen or len(days) <= 60:
            raise ValueError("股票重複，或不足60日暖身及後續評估資料")
        seen.add(stock)
        n = len(NAMES)
        y = days.actual.to_numpy(dtype=int)
        for i in range(60, len(days)):
            cutoff = days.decision_at.iloc[i]
            past = np.flatnonzero((days.decision_at < cutoff) & (days.known_at <= cutoff))[-120:]
            hist = past[-LOOKBACK:]
            result, detail = combine(p[hist,:n], y[hist], p[i,:n], pred[i,:n])
            selector, _ = select(p[past,:n], pred[past,:n], y[past], p[i,:n], pred[i,:n])
            common = dict(stock=stock, feature_date=days.feature_date.iloc[i],
                          target_date=days.target_date.iloc[i], decision_at=cutoff.isoformat())
            timing = dict(latest_history_known_at=days.known_at.iloc[hist].max().isoformat()
                          if len(hist) else None)
            decisions.extend(dict(**common, **timing, **r) for r in result)
            members.extend(dict(**common, **timing, **r) for r in detail)
            # 決策完成才使用當日真實標籤做評估。
            actual = int(y[i])
            def add(name, direction, prob):
                comparisons.append(dict(**common, strategy=name, actual=actual,
                                        prediction=int(direction), up_probability=float(prob)))
            for j, name in enumerate(NAMES + BASELINES):
                add(name, pred[i,j], p[i,j])
            add(SELECTOR, selector["prediction"], selector["up_probability"])
            for r in result:
                add(r["strategy"], r["prediction"], r["up_probability"])
        print(f"[{stock}] 暖身60日，歷史重放 {len(days)-60} 日")
    rows, ds, ms = map(pd.DataFrame, (comparisons, decisions, members))
    overall = metrics(rows, ["strategy"])
    per = metrics(rows, ["stock","strategy"])
    counts = ds.groupby(["stock","strategy","weight_status","member_count"]).size().rename("days").reset_index()
    print("\n[OVERALL] 同股票日期（非獨立樣本）")
    print(overall.sort_values("accuracy", ascending=False).round(4).to_string(index=False))
    print("\n[PER STOCK] 集成、動態選模、XGBoost 與基準")
    print(per[per.strategy.isin([*METHODS, SELECTOR, "xgboost", *BASELINES])].round(4).to_string(index=False))
    print("\n[WEIGHTS] 集成權重狀態")
    print(counts.to_string(index=False))
    ROOT.mkdir(exist_ok=True)
    out = ROOT / f"ensemble_engine_benchmark_{datetime.now():%Y%m%d_%H%M%S_%f}.sqlite3"
    out.touch(exist_ok=False)
    with closing(sqlite3.connect(out)) as c, c:
        for tab, frame in (("predictions",rows), ("ensemble_decisions",ds), ("ensemble_members",ms),
                           ("summary",overall), ("per_stock",per), ("weight_counts",counts),
                           ("metadata",pd.DataFrame([dict(config_json=CONFIG,
                            sources_json=json.dumps([str(x.resolve()) for x in args.db]))]))):
            frame.to_sql(tab,c,index=False,if_exists="fail")
    print(f"研究資料庫：{out.resolve()}；既有歷史重放，非前瞻績效。")


def read_shadow_inputs(conn, stock, date, mode, issued):
    row = conn.execute("""SELECT id,feature_date,decision_at,issued_at,audit_sha256
        FROM runs WHERE stock=? AND (? IS NULL OR feature_date=?)
        ORDER BY feature_date DESC LIMIT 1""", (stock,date,date)).fetchone()
    if row is None:
        raise ValueError(f"{stock} 無指定 Shadow 預測")
    rid, day, decision, run_issued, digest = row
    cutoff = pd.Timestamp(decision)
    if pd.isna(cutoff) or cutoff.tzinfo is None:
        raise ValueError("決策時間錯誤")
    if mode == "live":
        local = issued.tz_convert("Asia/Taipei")
        if day != str(local.date()) or local.hour < 21 or not cutoff <= pd.Timestamp(run_issued) <= issued:
            raise ValueError("live 僅允許當日21:00後的有效預測")
        if conn.execute("SELECT 1 FROM outcomes WHERE run_id=?", (rid,)).fetchone():
            raise ValueError("該日結果已驗證，禁止事後集成")
    curr = pd.read_sql_query("SELECT strategy,prediction,up_probability FROM predictions WHERE run_id=?",
                             conn, params=(rid,))
    curr = curr[curr.strategy.isin(NAMES)].set_index("strategy")
    if curr.index.duplicated().any() or set(curr.index) != set(NAMES):
        raise ValueError("本日十模型不完整")
    curr = curr.loc[list(NAMES)]
    h = pd.read_sql_query("""SELECT r.id,r.feature_date,r.decision_at,r.issued_at,
         o.actual,o.target_known_at,o.verified_at,p.strategy,p.up_probability,p.prediction
         FROM runs r JOIN outcomes o ON r.id=o.run_id JOIN predictions p ON r.id=p.run_id
         WHERE r.stock=? AND r.feature_date<?""", conn, params=(stock,day))
    h = h[h.strategy.isin(NAMES)].copy()
    for key in ("decision_at","issued_at","target_known_at","verified_at"):
        h[key] = pd.to_datetime(h[key],utc=True,errors="raise")
        if h[key].isna().any():
            raise ValueError("歷史時間欄位空缺")
    h = h[(h.decision_at < cutoff) & (h.target_known_at <= cutoff) & (h.target_known_at > h.decision_at)]
    if mode == "live":
        h = h[(h.verified_at <= issued) & (h.issued_at < h.target_known_at) &
              (h.issued_at >= h.decision_at)]
    hp, yy, know = [], [], []
    for _, g in h.sort_values("feature_date").groupby("feature_date",sort=False):
        if (g.strategy.duplicated().any() or set(g.strategy)!=set(NAMES)
                or g.actual.nunique()!=1 or g.id.nunique()!=1 or g.target_known_at.nunique()!=1):
            raise ValueError("歷史共同日期十模型或標籤不一致")
        g = g.set_index("strategy").loc[list(NAMES)]
        probs, _ = checked(g.up_probability.to_numpy(), g.prediction.to_numpy())
        hp.append(probs)
        yy.append(g.actual.iloc[0])
        know.append(g.target_known_at.iloc[0])
    common = dict(stock=stock,feature_date=day,decision_at=cutoff.isoformat(),
                  source_run_id=rid,source_audit_sha256=digest,combined_at=issued.isoformat(),
                  latest_history_known_at=max(know[-LOOKBACK:]).isoformat() if know else None)
    return common, np.asarray(hp).reshape(-1,len(NAMES)), np.asarray(yy), curr.up_probability.to_numpy(), curr.prediction.to_numpy()


def shadow(args):
    source = ROOT / f"shadow_{args.mode}.sqlite3"
    out = ROOT / f"shadow_ensemble_{args.mode}.sqlite3"
    if not source.is_file():
        raise ValueError(f"來源不存在：{source}")
    if out.is_symlink() or (out.exists() and out.stat().st_nlink != 1):
        raise ValueError("集成資料庫不得為符號或硬連結")
    issued = pd.Timestamp.now(tz="UTC")
    todo = []
    with closing(ro(source)) as c:
        c.execute("BEGIN")
        cfg = c.execute("SELECT config_json FROM protocol WHERE id=1").fetchone()
        if cfg is None or json.loads(cfg[0]).get("mode") != args.mode:
            raise ValueError("Shadow 模式或規格錯誤")
        for stock in args.stocks:
            common, hp, y, cp, cd = read_shadow_inputs(c, stock,args.feature_date,args.mode,issued)
            result, detail = combine(hp,y,cp,cd)
            todo.append((common,result,detail))
    if args.mode=="live" and pd.Timestamp.now(tz="Asia/Taipei").date()!=issued.tz_convert("Asia/Taipei").date():
        raise ValueError("集成已逾午夜")
    with closing(sqlite3.connect(out)) as c, c:
        c.execute("BEGIN IMMEDIATE")
        tables = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if tables and tables != {"metadata","ensemble_decisions","ensemble_members"}:
            raise ValueError("集成資料庫結構不符")
        if not tables:
            c.execute("CREATE TABLE metadata(config_json TEXT NOT NULL,source_protocol TEXT NOT NULL)")
            c.execute("INSERT INTO metadata VALUES(?,?)",(CONFIG,cfg[0]))
            common_sql = """stock TEXT,feature_date TEXT,decision_at TEXT,source_run_id INTEGER,
                source_audit_sha256 TEXT,combined_at TEXT,latest_history_known_at TEXT,strategy TEXT"""
            c.execute(f"""CREATE TABLE ensemble_decisions({common_sql},up_probability REAL,prediction INTEGER,
                history_samples INTEGER,weight_status TEXT,member_count INTEGER,raw_vote_up_rate REAL,
                member_vote_up_rate REAL,PRIMARY KEY(stock,feature_date,strategy))""")
            c.execute(f"""CREATE TABLE ensemble_members({common_sql},model TEXT,weight REAL,historical_brier REAL,
                model_probability REAL,model_prediction INTEGER,selected INTEGER,
                PRIMARY KEY(stock,feature_date,strategy,model))""")
        elif c.execute("SELECT config_json,source_protocol FROM metadata").fetchall()!=[(CONFIG,cfg[0])]:
            raise ValueError("既有集成設定或來源規格不符")
        def insert(table, record):
            keys = list(record)
            c.execute(f"INSERT INTO {table} ({','.join(keys)}) VALUES ({','.join('?' for _ in keys)})",
                      list(record.values()))
        for common,result,detail in todo:
            key = common["stock"],common["feature_date"]
            existing = c.execute("""SELECT strategy,source_run_id,source_audit_sha256 FROM ensemble_decisions
                WHERE stock=? AND feature_date=?""",key).fetchall()
            if existing:
                if set(existing)!={(m,common["source_run_id"],common["source_audit_sha256"]) for m in METHODS}:
                    raise ValueError("既存決策不完整或 Shadow 身份已改變")
                count = c.execute("SELECT COUNT(*) FROM ensemble_members WHERE stock=? AND feature_date=?",key).fetchone()[0]
                if count!=len(NAMES)*len(METHODS):
                    raise ValueError("既存模型權重不完整")
                print(f"[SKIP] {key[0]} {key[1]} 已記錄，不覆寫")
                continue
            for r in result:
                insert("ensemble_decisions",dict(**common,**r))
                print(f"[ENSEMBLE] {key[0]} {key[1]} | {r['strategy']} | p={r['up_probability']:.2%} | "
                      f"history={r['history_samples']} | members={r['member_count']} | {r['weight_status']}")
            for r in detail:
                insert("ensemble_members",dict(**common,**r))
    print(f"集成資料庫：{out.resolve()}；來源 Shadow 與正式系統未修改。")


def main():
    ap = argparse.ArgumentParser(description="固定規則十模型集成引擎")
    sub = ap.add_subparsers(dest="command",required=True)
    b = sub.add_parser("benchmark")
    b.add_argument("--db",type=Path,nargs="+",required=True)
    b.set_defaults(fn=benchmark)
    s = sub.add_parser("shadow")
    s.add_argument("--mode",choices=["replay","live"],required=True)
    s.add_argument("--stocks",nargs="+",required=True)
    s.add_argument("--feature-date")
    s.set_defaults(fn=shadow)
    args=ap.parse_args()
    if args.command=="shadow" and (len(set(args.stocks))!=len(args.stocks) or
            any(not x.isascii() or not x.isalnum() for x in args.stocks)):
        ap.error("股票代號重複或格式錯誤")
    args.fn(args)


if __name__=="__main__":
    main()
