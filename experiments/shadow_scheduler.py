"""每日影子任務入口，由 Windows 工作排程器或手動執行。
與正式 scheduler.py 完全獨立；僅操作研究快照及 shadow_live.sqlite3。
先 --dry-run 檢查，再於台北時間 21:00 至午夜前實跑。
不使用歷史回補假裝前瞻預測；不呼叫 OpenAI。
"""
import argparse
from contextlib import closing, contextmanager
from datetime import datetime
import logging
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pandas as pd

from experiments import benchmark, shadow_runner as shadow

DEFAULT_STOCKS = ("2330", "2317", "1303")
ROOT = Path("benchmark_results")
LIVE_DB = ROOT / "shadow_live.sqlite3"
LOG_PATH = ROOT / "shadow_scheduler.log"


def taipei_now():
    return shadow.now().tz_convert(shadow.TZ)


def in_window(day):
    t = taipei_now()
    return t.date().isoformat() == day and t.hour >= 21


def state(stock, day):
    """唯讀查詢；沒有資料庫時不建立空資料庫。"""
    if not LIVE_DB.exists():
        return False, 0
    with closing(shadow.readonly(LIVE_DB)) as conn:
        exists = conn.execute("SELECT 1 FROM runs WHERE stock=? AND feature_date=?",
                              (stock, day)).fetchone() is not None
        pending = conn.execute("""
            SELECT COUNT(*) FROM runs r LEFT JOIN outcomes o ON r.id=o.run_id
            WHERE r.stock=? AND r.feature_date<? AND o.run_id IS NULL
        """, (stock, day)).fetchone()[0]
    return exists, int(pending)


def check_config(tuned_db):
    params, cutoff = shadow.load_parameters(tuned_db)
    # 先檢查設定，錯誤時不要消耗任何行情 API。
    if cutoff > shadow.now():
        raise ValueError("調參資料時間晚於現在")
    cfg = shadow.config("live", params, cutoff)
    if LIVE_DB.exists():
        with closing(shadow.readonly(LIVE_DB)) as conn:
            shadow.check_protocol(conn, cfg)
    return cfg


@contextmanager
def exclusive_job():
    """跨程序鎖；程序退出時由 OS 釋放，不因當機留下永久死鎖。"""
    ROOT.mkdir(exist_ok=True)
    path = ROOT / ".shadow_scheduler.lock"
    with path.open("a+b") as f:
        if f.seek(0, 2) == 0:
            f.write(b"\0")
            f.flush()
        f.seek(0)
        if os.name == "nt":
            import msvcrt
            try:
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError("另一個 Shadow Scheduler 任務仍在執行") from exc
            try:
                yield
            finally:
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            try:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise RuntimeError("另一個 Shadow Scheduler 任務仍在執行") from exc
            try:
                yield
            finally:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def make_logger():
    ROOT.mkdir(exist_ok=True)
    logger = logging.getLogger("shadow_scheduler")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if not logger.handlers:
        class TaipeiFormatter(logging.Formatter):
            def formatTime(self, record, datefmt=None):
                return datetime.fromtimestamp(record.created, tz=taipei_now().tzinfo).isoformat(timespec="seconds")
        fmt = TaipeiFormatter("%(asctime)s %(levelname)s %(message)s")
        for handler in (logging.StreamHandler(sys.stdout),
                        logging.FileHandler(LOG_PATH, encoding="utf-8")):
            handler.setFormatter(fmt)
            logger.addHandler(handler)
    return logger


def snapshot(stock):
    # 沿用使用者現有 benchmark 的 FinMind 認證及資料對齊流程。
    b, audit = benchmark.build_audited(*benchmark.collect(stock))
    cfg = dict(audit_only=True, protocol="shadow_daily_audit", source="FinMind")
    path = benchmark.save_result(stock, b, audit, cfg)
    return Path(path), b


def process_stock(stock, day, args, logger):
    exists, pending = state(stock, day)
    if exists and pending == 0:
        logger.info("[SKIP] %s 今日已預測、無舊待驗證，不再下載資料", stock)
        return "skipped"
    if not in_window(day):
        logger.warning("[STOP] %s 已超過當日預測時窗", stock)
        return "failed"

    path, b = snapshot(stock)
    logger.info("[AUDIT] %s %s", stock, path)
    # 先驗證舊預測，無結果時由 shadow_runner 保留 pending。
    shadow.validate(SimpleNamespace(mode="live", stock=stock, from_audit=path))
    exists, pending = state(stock, day)
    if pending:
        logger.warning("[PENDING] %s 舊待驗證 %s 筆；缺資料不強行結算", stock, pending)
    if exists:
        logger.info("[SKIP] %s 今日預測已存在", stock)
        return "pending" if pending else "skipped"

    # 不假設今天必為交易日；只能使用當日最新大盤列。
    newest = pd.Timestamp(b.date.iloc[-1]).date().isoformat()
    if newest != day:
        logger.warning("[WAIT] %s 最新大盤日 %s，無當日行情（可能休市或資料延遲）", stock, newest)
        return "waiting"
    if not in_window(day):
        logger.warning("[STOP] %s 資料下載後已超過當日預測時窗", stock)
        return "failed"
    shadow.predict(SimpleNamespace(mode="live", stock=stock, from_audit=path,
                                   tuned_db=args.tuned_db, feature_date=None, device=args.device))
    saved, pending = state(stock, day)
    if not saved:
        raise RuntimeError("預測返回後未找到當日完整任務")
    logger.info("[DONE] %s 今日預測已儲存；舊待驗證 %s 筆", stock, pending)
    return "pending" if pending else "saved"


def run_daily(args, logger):
    day = taipei_now().date().isoformat()
    if not in_window(day):
        logger.warning("不在台北時間 21:00 至午夜前，不下載、不補寫預測")
        return 2
    with exclusive_job():
        check_config(args.tuned_db)
        counts = {k: 0 for k in ("saved", "skipped", "waiting", "pending", "failed")}
        logger.info("[START] %s | %s | device=%s", day, ",".join(args.stocks), args.device)
        for stock in args.stocks:
            try:
                result = process_stock(stock, day, args, logger)
            except Exception as exc:
                # API 例外可能帶有憑證/網址，不輸出原始錯誤字串或 traceback。
                logger.error("[ERROR] %s | %s；保留原始預測，下次可重跑", stock, type(exc).__name__)
                result = "failed"
            counts[result] += 1
        logger.info("[SUMMARY] %s", " | ".join(f"{k}={v}" for k,v in counts.items()))
        # 0:全部完成或已存在；1:模型/資料錯誤或待驗證；2:沒有當日行情。
        # 不自動無限重試，避免休市或限流時反覆消耗 API。
        if counts["failed"] or counts["pending"]:
            return 1
        if counts["waiting"]:
            return 2
        return 0


def main():
    ap = argparse.ArgumentParser(description="獨立每日影子任務（單次執行）")
    ap.add_argument("--stocks", nargs="+", default=list(DEFAULT_STOCKS))
    ap.add_argument("--tuned-db", type=Path, required=True)
    ap.add_argument("--device", choices=["auto","cpu","cuda"], default="auto")
    ap.add_argument("--dry-run", action="store_true", help="只檢查設定；不下載、不訓練、不寫入資料庫")
    args = ap.parse_args()
    if (len(set(args.stocks)) != len(args.stocks)
            or any(not s.isascii() or not s.isalnum() for s in args.stocks)):
        ap.error("股票代號重複或格式錯誤")
    if args.dry_run:
        check_config(args.tuned_db)
        for stock in args.stocks:
            exists, pending = state(stock, taipei_now().date().isoformat())
            print(f"[PLAN] {stock} | 今日已預測={exists} | 舊待驗證={pending}")
        print(f"台北時間：{taipei_now().isoformat(timespec='seconds')}")
        print(f"允許正式運行：{in_window(taipei_now().date().isoformat())}")
        print(f"策略數：{len(shadow.STRATEGIES)} | device={args.device}")
        print("[DRY RUN] 設定檢查完成；未呼叫 API、未訓練、未建立或修改資料庫。")
        return 0
    return run_daily(args, make_logger())


if __name__ == "__main__":
    sys.exit(main())
