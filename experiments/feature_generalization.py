"""跨股票特徵泛化：固定兩組已通過原股保留期的探索候選。
台泥、長榮、國泰金最近60個回測日，以共同樣本逐日比較原特徵與候選。
不搜尋新參數、不使用 API、不修改正式系統；是歷史跨股驗證，非前瞻驗證。
"""
import argparse
from contextlib import closing
from datetime import datetime
import json
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

from experiments.feature_optimization import ALL, SETS, engineer, load, predict_one
from experiments.feature_validation import matched
from experiments.decision_engine import digest

ROOT = Path("benchmark_results")
VERSION = "feature_generalization_1"
STOCKS = ("1101", "2603", "2882")
# 固定在觀察新股票的新增特徵結果之前；不從全組合挑事後冠軍。
CANDIDATES = {"logistic_regression": "plus_trend", "lightgbm": "plus_range"}
DAYS, WINDOW, MIN_TRAIN = 60, 30, 252


def plan(stock, b, pred):
    dates = pd.Index(pred.feature_date.unique()).sort_values()
    if len(dates)<DAYS or len(b)<WINDOW:
        raise ValueError(f"{stock} 歷史或特徵長度不足")
    evaluation=dates[-DAYS:]
    finite=np.isfinite(b[list(ALL)].to_numpy(dtype=float)).all(axis=1)
    finite &= pd.to_numeric(b.features_ok).eq(1).to_numpy() & b.Close.gt(0).to_numpy()
    # 與上一研究相同的全37特徵及30日共同樣本限制，避免因缺值改變比較樣本。
    common=np.r_[np.zeros(WINDOW-1,dtype=bool),
        np.convolve(finite.astype(int),np.ones(WINDOW,dtype=int),mode="valid")==WINDOW]
    label=pd.to_numeric(b.Target,errors="coerce")
    eligible=(label.isin([0,1]) & pd.to_numeric(b.eligible).eq(1)
              & pd.to_numeric(b.label_ok).eq(1)).to_numpy()
    idx={d:i for i,d in enumerate(b.date)}
    folds=[]; exclusions=[]
    for i,date in enumerate(evaluation):
        ix=idx[date]
        block="first_half" if i<DAYS//2 else "second_half"
        if not common[ix]:
            exclusions.append(dict(stock=stock,feature_date=str(date.date()),block=block,
                                  reason="common_feature_window_missing"))
            continue
        cutoff=b.decision_at.iloc[ix]
        mask=common & eligible & (b.date<date).to_numpy() & (b.target_known_at<=cutoff).to_numpy()
        y=label[mask].astype(int).to_numpy()
        if len(y)<MIN_TRAIN or len(np.unique(y))!=2:
            raise ValueError(f"{stock} {date.date()} 共同訓練樣本不足")
        if not eligible[ix] or not b.target_known_at.iloc[ix]>cutoff:
            raise ValueError(f"{stock} {date.date()} 目標可知時間異常")
        folds.append((ix,mask,y,block))
    if len(folds)<48 or any(sum(f[3]==k for f in folds)<15 for k in ("first_half","second_half")):
        raise ValueError(f"{stock} 有效日期不足；不以更換驗證期間補救")
    print(f"[{stock}] 泛化期 {evaluation[0].date()} ~ {evaluation[-1].date()} | 有效 {len(folds)}/{DAYS} | 排除 {len(exclusions)}",flush=True)
    return folds,exclusions


def run(stock,b,folds):
    rows=[]
    for i,(ix,train,y,block) in enumerate(folds,1):
        info=dict(stock=stock,feature_date=str(b.date.iloc[ix].date()),
                  target_date=str(b.target_date.iloc[ix].date()),
                  decision_at=b.decision_at.iloc[ix].isoformat(),
                  last_training_target_known_at=b.loc[train,"target_known_at"].max().isoformat(),
                  train_samples=len(y),block=block,actual=int(b.Target.iloc[ix]))
        for model,candidate in CANDIDATES.items():
            for name in ("original",candidate):
                cols=list(SETS[name])
                r=predict_one(model,b.loc[train,cols],y,b.iloc[[ix]][cols])
                rows.append(dict(**info,model=model,feature_set=name,n_features=len(cols),
                                 prediction=int(r["direction"]=="上漲"),
                                 up_probability=r["up_probability"]/100,
                                 elapsed_seconds=r["elapsed_seconds"]))
        if i==1 or i%10==0 or i==len(folds):
            print(f"[{stock}] {i}/{len(folds)} | 2 模型 × 2 特徵組",flush=True)
    return pd.DataFrame(rows)


def summarize(rows):
    if rows.duplicated(["stock","feature_date","model","feature_set"]).any():
        raise ValueError("同日、同模型、同特徵組重複")
    if not rows.groupby(["stock","feature_date"]).size().eq(4).all():
        raise ValueError("共同日期比較不完整")
    global_rows=[]; per=[]; blocks=[]; stability=[]
    for model,candidate in CANDIDATES.items():
        g=rows[rows.model==model]
        def compare(f):
            return matched(f[f.feature_set=="original"],f[f.feature_set==candidate])
        a=compare(g)
        global_rows.append(dict(model=model,feature_set=candidate,**a))
        model_cells=[]
        for stock,f in g.groupby("stock"):
            x=compare(f)
            v=dict(stock=stock,model=model,feature_set=candidate,**x)
            per.append(v);model_cells.append(v)
        model_blocks=[]
        for block,f in g.groupby("block"):
            x=compare(f)
            v=dict(block=block,model=model,feature_set=candidate,**x)
            blocks.append(v);model_blocks.append(v)
        positive=sum(x["delta_accuracy_pp"]>1e-9 for x in model_cells)
        balanced_gain=(a["balanced_accuracy"]-a["base_balanced_accuracy"]
                       if pd.notna(a["balanced_accuracy"]) and pd.notna(a["base_balanced_accuracy"])
                       else None)
        # 描述性工程篩選：不事後調整，不等於統計顯著或正式上線批准。
        passed=(a["delta_accuracy_pp"]>=1-1e-9 and a["delta_brier"]<=1e-12
                and balanced_gain is not None and balanced_gain>=-1e-12
                and positive>=2 and len(model_blocks)==2
                and all(x["delta_accuracy_pp"]>1e-9 for x in model_blocks))
        stability.append(dict(model=model,feature_set=candidate,samples=a["samples"],
                         delta_accuracy_pp=a["delta_accuracy_pp"],delta_brier=a["delta_brier"],
                         positive_stocks=positive,stocks=len(model_cells),
                         worst_stock_pp=min(x["delta_accuracy_pp"] for x in model_cells),
                         first_half_pp=next(x["delta_accuracy_pp"] for x in model_blocks if x["block"]=="first_half"),
                         second_half_pp=next(x["delta_accuracy_pp"] for x in model_blocks if x["block"]=="second_half"),
                         screening="research_candidate" if passed else "not_qualified"))
    return tuple(pd.DataFrame(r) for r in (global_rows,per,blocks,stability))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db",type=Path,nargs="+",required=True)
    args=ap.parse_args()
    if len(args.db)!=len(STOCKS):
        ap.error("請指定台泥、長榮、國泰金三份完整回測")
    seen=set();frames=[];exclusions=[];sources=[]
    for path in args.db:
        path=path.resolve()
        if Path(str(path)+"-wal").exists() or Path(str(path)+"-journal").exists():
            raise ValueError("來源資料庫尚未關閉")
        before=digest(path)
        stock,b,pred=load(path)
        if stock not in STOCKS or stock in seen:
            raise ValueError("股票非固定泛化組或重複")
        if digest(path)!=before:
            raise ValueError("讀取時來源變更")
        seen.add(stock)
        b=engineer(b)
        folds,ex=plan(stock,b,pred)
        frames.append(run(stock,b,folds));exclusions.extend(ex)
        sources.append(dict(stock=stock,path=str(path),sha256=before))
    if seen!=set(STOCKS):
        raise ValueError("需完整固定泛化組")
    rows=pd.concat(frames,ignore_index=True)
    overall,per,blocks,stability=summarize(rows)
    cols=["model","feature_set","samples","base_accuracy","accuracy","delta_accuracy_pp","base_brier","brier","delta_brier","improved","worsened"]
    for name,f in (("OVERALL",overall[cols]),("PER STOCK",per[["stock",*cols]]),
                   ("TIME BLOCKS",blocks[["block",*cols]]),("GENERALIZATION SCREEN",stability)):
        print(f"\n[{name}]");print(f.round(4).to_string(index=False))
    ROOT.mkdir(exist_ok=True)
    out=ROOT/f"feature_generalization_{datetime.now():%Y%m%d_%H%M%S_%f}.sqlite3"
    out.touch(exist_ok=False)
    try:
        with closing(sqlite3.connect(out)) as c,c:
            for table,f in (("predictions",rows),("summary",overall),("per_stock",per),
                            ("time_blocks",blocks),("screening",stability),
                            ("exclusions",pd.DataFrame(exclusions,columns=["stock","feature_date","block","reason"])),
                            ("metadata",pd.DataFrame([dict(version=VERSION,config_json=json.dumps(
                                dict(candidates=CANDIDATES,stocks=STOCKS,days=DAYS,window=WINDOW,min_train=MIN_TRAIN)),
                                sources_json=json.dumps(sources),scope="historical cross-stock feature validation; not prospective")]))):
                f.to_sql(table,c,index=False,if_exists="fail")
    except Exception:
        out.unlink(missing_ok=True);raise
    print(f"研究資料庫：{out.resolve()}")
    print("固定候選跨股歷史測試，非獨立前瞻績效。未呼叫 API、未修改來源與正式系統。")


if __name__=="__main__":
    main()
