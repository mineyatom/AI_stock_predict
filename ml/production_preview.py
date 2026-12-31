"""正式介面橋接預覽：只供手動驗證，不註冊 API、不發布、不寫 SQLite。

replay 使用已保存的歷史決策及同一來源快照；collect 手動取得 FinMind
資料，僅作新模型資料入口測試，沒有前瞻績效歷史時保留新 XGBoost 基準。
兩種模式都不會呼叫正式 predictor.predict_stock、排程或 AI 摘要。
"""
import argparse
import json
import math
import os
from contextlib import closing
from pathlib import Path

import pandas as pd

from . import prediction_store as store
from . import prediction_engine as engine
from .feature_pipeline import FeatureBatch, expected_date

VERSION = "production_preview_1"


def preview_payload(stock, day, frame, decision, *, source, run_id):
    """組裝正式 API 既有格式；二元方向的語意另以明確的欄位保留。"""
    if decision.get("action") != "select" or decision.get("published") is not False:
        raise ValueError("缺少可預覽的未發布決策")
    pred = decision.get("prediction")
    p = float(decision["up_probability"])
    if pred not in (0, 1) or not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("分類或機率不正確")
    dates = pd.to_datetime(frame.date, errors="raise")
    if frame.empty or dates.iloc[-1] != expected_date(day):
        raise ValueError("參考價格日期不符")
    closes = pd.to_numeric(frame.Close, errors="coerce")
    last = closes.tail(11)
    if len(last) != 11 or not all(math.isfinite(v) and v > 0 for v in last):
        raise ValueError("計算參考區間所需的連續收盤資料不足")
    close = float(last.iloc[-1])
    vol = float(last.pct_change(fill_method=None).dropna().std())
    if not math.isfinite(vol) or not 0 <= vol < 1:
        raise ValueError("波動率無效；不產生參考區間")
    # 延續現行網站：最近10筆日報酬樣本標準差 × 收盤。
    # 這是單向波動參考區間，不是模型預測收盤或統計信賴區間。
    lower, upper = (close, close*(1+vol)) if pred else (close*(1-vol),close)
    lo,hi = round(lower),round(upper)
    if lo <= 0 or hi < lo:
        raise ValueError("既有整數價格格式無法安全表達此區間")
    # 當前 API 只接受「上漲／下跌」。這裡保留相容格式，僅預覽不發布。
    # 不能將舊欄位的「下跌」當成真正的嚴格下跌預測。
    from predictor import get_stock_name
    name = get_stock_name(stock)
    if pd.isna(name) or not str(name).strip():
        name = stock
    up = round(100*p,2)
    down = round(100*(1-p),2)
    raw = dict(stock_id=stock,stock_name=str(name),direction="上漲" if pred else "下跌",
               confidence=up if pred else down,up_probability=up,down_probability=down,
               latest_close=round(close,2),price_range=f"{lo} ~ {hi}",
               lower_price=lo,upper_price=hi,data_date=day,
               top_features=[],positive_factors=[],negative_factors=[])
    # 實際呼叫現役 API 的純正規化函式，而非另外捏造相容測試。
    from prediction_api import normalize_result
    normalized = normalize_result(raw,stock)
    l,h = map(int,raw["price_range"].split(" ~ "))
    if normalized["direction"]!=raw["direction"] or (l,h)!=(lo,hi):
        raise ValueError("現役介面的回傳格式不相容")
    return dict(preview_version=VERSION,source=source,published=False,
                run_id=run_id,feature_date=day,selected_strategy=decision["selected_strategy"],
                reason=decision["reason"],history_samples=decision["history_samples"],
                calibrated=decision["calibrated"],direction_label="上漲" if pred else "非上漲",
                up_probability_pct=up,non_up_probability_pct=down,
                explanation_status="not_generated",price_range_kind="historical_volatility_reference",
                volatility_10=vol,reference_close=close,
                legacy_direction_note="兼容欄位下跌代表非上漲（含持平），禁止直接發布",
                legacy_api_preview=normalized,
                scheduler_contract_preview=dict(stock_code=stock,stock_name=str(name),
                    prediction_text=raw["direction"],confidence=raw["confidence"],
                    up_probability=up,down_probability=down,predict_close=raw["latest_close"],
                    lower_price=str(l),upper_price=str(h)))


def replay(stock,day,audit):
    stock=store._stock(stock)
    day=str(expected_date(day).date())
    b,_,digest=store._load(audit,stock)
    with closing(store._open(store._path(),True)) as c:
        row=c.execute("""SELECT r.run_id,r.source_sha256,r.reference_close,r.decision_at,
            r.published,r.status,d.policy_version,d.decision_json
            FROM multimodel_runs r JOIN multimodel_decisions d USING(run_id)
            WHERE r.stock=? AND r.feature_date=? AND r.source=?""",
            (stock,day,store.SOURCE)).fetchone()
    if row is None:
        raise ValueError("此股票日沒有已儲存決策")
    if row["published"]!=0 or row["status"]!="complete" or row["source_sha256"]!=digest:
        raise ValueError("預測批次或來源快照不符")
    from .decision_adapter import VERSION as decision_version
    if row["policy_version"]!=decision_version:
        raise ValueError("不支援的決策版本")
    b=b.loc[b.date.le(pd.Timestamp(day))].copy()
    if b.empty or b.date.iloc[-1]!=pd.Timestamp(day):
        raise ValueError("快照找不到特徵日期")
    if (not math.isclose(float(b.Close.iloc[-1]),row["reference_close"],rel_tol=0,abs_tol=1e-8)
            or pd.Timestamp(b.decision_at.iloc[-1])!=pd.Timestamp(row["decision_at"])):
        raise ValueError("快照收盤或截點與既存紀錄不符")
    # 只保留決策當時的原始日期、收盤；不使用目標價格或實際漲跌。
    result=preview_payload(stock,day,b[["date","Close"]],json.loads(row["decision_json"]),
                           source="historical_replay",run_id=row["run_id"])
    if store._digest(Path(audit).resolve())!=digest:
        raise ValueError("來源讀取期間發生變更")
    return result


def collect(stock,day,device):
    stock=store._stock(stock)
    day=str(expected_date(day).date())
    # 只在使用者明確執行 collect 時載入 FinMind/憑證。禁止輸出 token。
    from FinMind.data import DataLoader
    from dotenv import load_dotenv
    load_dotenv(override=False)
    api=DataLoader()
    token=os.getenv("FINMIND_TOKEN") or os.getenv("FINMIND_API_TOKEN")
    if token:
        api.login_by_token(api_token=token)
    batch=FeatureBatch(api,day)
    frame,audit=batch.collect(stock)
    result=engine.run_models(stock,frame,day,device=device,source="collection_preview",
                             emit=engine.print_model)
    if result["status"]!="complete":
        raise ValueError("十模型未全部成功；停止預覽，不產生決策或發布")
    base=next(x for x in result["models"] if x["model"]=="xgboost")
    decision=dict(action="select",published=False,selected_strategy="xgboost",
                  reason="no_prospective_history_preview",history_samples=0,
                  calibrated=False,prediction=base["prediction"],up_probability=base["up_probability"])
    payload=preview_payload(stock,day,frame[["date","Close"]],decision,
                            source="collection_preview_not_prospective",run_id=result["run_id"])
    payload.update(collected_at=audit["collected_at"],decision_at=result["decision_at"],
                   successful_models=result["successful_models"],
                   input_sha256=result["input_sha256"])
    return payload


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    for name in ("replay","collect"):
        cmd=sub.add_parser(name)
        cmd.add_argument("--stock",required=True)
        cmd.add_argument("--feature-date",required=True)
        if name=="replay":
            cmd.add_argument("--from-audit",required=True,type=Path)
        else:
            cmd.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    a=p.parse_args()
    result=(replay(a.stock,a.feature_date,a.from_audit) if a.command=="replay"
            else collect(a.stock,a.feature_date,a.device))
    print("[PREVIEW] "+json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
    print("[PASS] 現役 API 正規化及排程必要欄位格式通過；未發布、未寫入、未啟用排程")


if __name__=="__main__":
    main()
