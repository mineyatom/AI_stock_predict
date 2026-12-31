"""十模型預測核心（正式整合前，手動驗證入口）。

沿用 ml.feature_pipeline 的時間對齊及 ml.model_factory / deep_models 的固定模型。
本模組不寫資料庫、不發布預測、不啟用排程，也不依單次信心值選模。
歷史快照測試：python -m ml.prediction_engine 2330 --from-audit FILE --device cuda
"""
import argparse
import hashlib
import json
import re
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
import pandas as pd

from . import model_factory
from .feature_pipeline import PIPELINE_VERSION, WINDOW, MIN_TRAIN, prepare_inputs
from .sequence_pipeline import read_audit

VERSION = "multi_model_engine_1"
EPOCHS = 15
BATCH_SIZE = 64
SEED = 42
REFERENCE_MODEL = "xgboost"
FEATURES = tuple(model_factory.FEATURES)
MODELS = tuple(model_factory.ALL_MODEL_NAMES)
ML_MODELS = tuple(model_factory.MODEL_NAMES)
DL_MODELS = tuple(model_factory.DL_NAMES)


def _now():
    return pd.Timestamp.now(tz="UTC").isoformat()


def _hash_file(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _input_hash(data):
    """紀錄模型實際輸入，而非僅記錄日期。"""
    h = hashlib.sha256()
    meta = [PIPELINE_VERSION, list(FEATURES), str(data.feature_date),
            data.decision_at.isoformat(), data.last_label_known_at.isoformat(), float(data.close)]
    h.update(json.dumps(meta, ensure_ascii=False, allow_nan=False).encode("utf-8"))
    for arr in (data.X, data.y, data.latest, data.seq_train, data.seq_latest):
        a = np.ascontiguousarray(np.asarray(arr, dtype="<f8"))
        h.update(json.dumps(list(a.shape)).encode("ascii"))
        h.update(a.tobytes())
    return h.hexdigest()


def _normalize(name, raw, expected_device):
    """統一為 0~1 機率，保留既有模型原生分類方向。"""
    if raw.get("model") != name:
        raise ValueError("模型識別不一致")
    direction = raw.get("direction")
    if direction not in ("上漲", "非上漲"):
        raise ValueError("模型方向不符合二分類定義")
    p = float(raw["up_probability"])/100
    q = float(raw["non_up_probability"])/100
    confidence = float(raw["confidence"])/100
    elapsed = float(raw["elapsed_seconds"])
    label = int(direction == "上漲")
    if not all(np.isfinite(v) and 0 <= v <= 1 for v in (p,q,confidence)):
        raise ValueError("模型機率超出範圍")
    if not np.isclose(p+q,1,atol=1e-6,rtol=0):
        raise ValueError("上下方向機率加總異常")
    if not np.isclose(confidence,p if label else q,atol=1e-6,rtol=0):
        raise ValueError("信心值與模型方向不一致")
    if not np.isfinite(elapsed) or elapsed < 0:
        raise ValueError("模型耗時異常")
    used = str(raw.get("device","cpu"))
    if used.split(":")[0] != expected_device:
        raise ValueError("模型執行裝置與要求不一致")
    if name in DL_MODELS and raw.get("epochs") != EPOCHS:
        raise ValueError("深度學習訓練輪數與固定設定不符")
    return dict(model=name,status="ok",prediction=label,direction=direction,
                up_probability=p,non_up_probability=q,raw_confidence=confidence,
                elapsed_seconds=elapsed,device=used,
                epochs=EPOCHS if name in DL_MODELS else None,
                error_type=None,error_message=None)


def _failure(name, exc, elapsed):
    """不將錯誤或缺失偽裝成 50% 機率或非上漲。"""
    return dict(model=name,status="failed",prediction=None,direction=None,
                up_probability=None,non_up_probability=None,raw_confidence=None,
                elapsed_seconds=elapsed,device=None,epochs=None,
                error_type=type(exc).__name__,error_message=str(exc)[:500])


def run_models(stock, frame, feature_date, *, device="auto", source="unpublished",
               source_sha256=None, emit=None):
    """可重用的正式核心候選：接受已稽核資料，一次準備，逐模型推論。

    source 用於區分歷史演練與後續受控資料入口。任何來源均不發布。
    回傳可供未來 SQLite repository 使用的結構；內部機率一律為 0~1。
    """
    stock = str(stock).strip().split(".")[0]
    if not re.fullmatch(r"\d{4,6}",stock):
        raise ValueError("股票代號格式不正確")
    if device not in ("auto","cpu","cuda"):
        raise ValueError("裝置只接受 auto、cpu、cuda")
    if (len(FEATURES)!=17 or len(ML_MODELS)!=6 or len(DL_MODELS)!=4 or
            len(set(MODELS))!=10 or MODELS!=ML_MODELS+DL_MODELS or REFERENCE_MODEL not in ML_MODELS):
        raise RuntimeError("模型或特徵設定與固定研究版本不一致")
    data = prepare_inputs(frame, feature_date, window=WINDOW, minimum=MIN_TRAIN)
    # 一次確認 CUDA；明確指定 CUDA 時不可悄悄退回 CPU。
    deep=None
    deep_error=None
    used_device=None
    try:
        from . import deep_models as deep
        torch=deep.torch
        if device=="cuda" and not torch.cuda.is_available():
            raise RuntimeError("要求 CUDA，但目前無可用 GPU")
        used_device = ("cuda" if torch.cuda.is_available() else "cpu") if device=="auto" else device
    except Exception as exc:
        deep_error=exc
    run_id=uuid4().hex
    started=_now()
    fingerprint=_input_hash(data)
    results=[]
    for name in MODELS:
        start=perf_counter()
        try:
            if name in DL_MODELS:
                if deep_error is not None:
                    raise deep_error
                raw=deep.predict_deep(name,data.seq_train,data.y,data.seq_latest,
                                      epochs=EPOCHS,batch_size=BATCH_SIZE,device=used_device,seed=SEED)
                result=_normalize(name,raw,used_device)
            else:
                raw=model_factory.predict_one(name,data.X,data.y,data.latest)
                result=_normalize(name,raw,"cpu")
        except Exception as exc:
            result=_failure(name,exc,perf_counter()-start)
        results.append(result)
        if emit is not None:
            emit(result)
    ok=sum(r["status"]=="ok" for r in results)
    reference=next(r for r in results if r["model"]==REFERENCE_MODEL)
    # 此 XGBoost 使用新對齊資料。只是研究參考，不等同舊網站的 XGBoost 結果。
    return dict(run_id=run_id,engine_version=VERSION,pipeline_version=PIPELINE_VERSION,
                source=source,source_sha256=source_sha256,input_sha256=fingerprint,
                stock=stock,feature_date=str(data.feature_date.date()),
                decision_at=data.decision_at.isoformat(),
                last_training_target_known_at=data.last_label_known_at.isoformat(),
                started_at=started,completed_at=_now(),reference_close=float(data.close),
                training_samples=len(data.y),training_up=int(data.y.sum()),
                training_non_up=int(len(data.y)-data.y.sum()),
                features=list(FEATURES),window=WINDOW,min_train=MIN_TRAIN,
                epochs=EPOCHS,batch_size=BATCH_SIZE,seed=SEED,
                probability_unit="fraction_0_to_1",requested_device=device,
                dl_device=used_device,model_count=len(MODELS),successful_models=ok,
                status="complete" if ok==len(MODELS) else "partial" if ok else "failed",
                reference_model=REFERENCE_MODEL,reference_available=reference["status"]=="ok",
                selected_model=None,published=False,models=results)


def from_audit(stock,path,*,device="auto",emit=None):
    """唯讀使用既有歷史快照，絕不宣稱為當時實際前瞻預測。"""
    path=Path(path).resolve()
    if not path.is_file() or any(Path(str(path)+s).exists() for s in ("-wal","-journal")):
        raise ValueError("來源快照不存在或仍有寫入中的交易檔")
    old=_hash_file(path)
    stock=str(stock).strip().split(".")[0]
    b=read_audit(path,stock)
    if b.empty:
        raise ValueError("歷史特徵快照為空")
    day=str(pd.Timestamp(b.date.iloc[-1]).date())
    result=run_models(stock,b,day,device=device,source="historical_replay",
                      source_sha256=old,emit=emit)
    if old!=_hash_file(path):
        raise RuntimeError("來源快照於執行期間變更，拒絕使用結果")
    return result


def print_model(row):
    if row["status"]!="ok":
        print(f"[FAIL] {row['model']:22s} | {row['error_type']}: {row['error_message']}",flush=True)
        return
    print(f"[MODEL] {row['model']:22s} | {row['direction']:3s} | "
          f"上漲 {row['up_probability']*100:6.2f}% | "
          f"非上漲 {row['non_up_probability']*100:6.2f}% | "
          f"原始信心 {row['raw_confidence']*100:6.2f}% | "
          f"{row['device']} | {row['elapsed_seconds']:.2f}s",flush=True)


def print_summary(r):
    print("="*70)
    print(f"[INPUT] {r['stock']} | 特徵日 {r['feature_date']} | 參考收盤 {r['reference_close']:.2f}")
    print(f"[TIME] {r['decision_at']} | 最晚已知訓練標籤 {r['last_training_target_known_at']}")
    print(f"[TRAIN] {r['training_samples']} 筆 | 上漲 {r['training_up']} | 非上漲 {r['training_non_up']} | "
          f"{len(r['features'])} 特徵 | Window {r['window']} | Epochs {r['epochs']}")
    print(f"[SUMMARY] {r['successful_models']}/{r['model_count']} 模型成功 | 狀態 {r['status']}")
    print(f"[REFERENCE] {r['reference_model']} | 可用={r['reference_available']}（新對齊資料，非網站現役預測）")
    print("[DECISION] 尚未啟用選模或發布；原始信心值未校準，不代表準確率。")
    print(f"[INPUT SHA256] {r['input_sha256']}")
    print("[END] 歷史重放；未呼叫 API、未寫入資料庫、未修改正式系統。")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock")
    parser.add_argument("--from-audit",required=True,type=Path)
    parser.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    parser.add_argument("--json",action="store_true",help="以 JSON 輸出完整結構，機率 0~1")
    args=parser.parse_args()
    if not args.json:
        print(f"[ENGINE] {VERSION} | 歷史快照手動驗證 | 決策與發布皆停用",flush=True)
    r=from_audit(args.stock,args.from_audit,device=args.device,
                 emit=None if args.json else print_model)
    if args.json:
        print(json.dumps(r,ensure_ascii=False,allow_nan=False,indent=2))
    else:
        print_summary(r)
    if r["status"]!="complete":
        raise SystemExit(1)


if __name__=="__main__":
    main()
