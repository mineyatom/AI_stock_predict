"""唯讀分析 Decision Engine 的歷史錯誤；不調參、不重訓、不寫資料庫。
比較決策結果與 XGBoost 的同股同日正誤，並按策略、切換時間及方向分組。
所有統計都是事後描述，不能直接作為選模規則或因果證據。
"""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

VERSION = "decision_engine_1"
BASE = "xgboost"
KEY = ["stock", "feature_date"]
LABELS = ["both_correct", "both_wrong", "improved", "worsened"]


def load(path):
    with closing(sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True)) as c:
        c.execute("BEGIN")
        meta=c.execute("SELECT config_json FROM metadata").fetchall()
        if len(meta)!=1 or json.loads(meta[0][0]).get("version")!=VERSION:
            raise ValueError("不是第一版決策引擎研究資料庫")
        d=pd.read_sql_query("SELECT * FROM decisions",c)
        p=pd.read_sql_query("SELECT * FROM predictions WHERE strategy IN (?,?)",c,params=(VERSION,BASE))
        s=pd.read_sql_query("SELECT * FROM candidate_scores",c)
    return d,p,s


def assemble(d,p,s):
    d=d.copy()
    p=p.copy()
    s=s.copy()
    for f in (d,p,s):
        f["stock"]=f.stock.astype(str)
        f["feature_date"]=pd.to_datetime(f.feature_date,errors="raise").dt.strftime("%Y-%m-%d")
        if f[KEY].isna().any().any():
            raise ValueError("缺少股票日期")
    if d.empty or d.duplicated(KEY).any() or p.duplicated(KEY+["strategy"]).any() or s.duplicated(KEY+["strategy"]).any():
        raise ValueError("決策、預測或候選評分空缺／重複")
    if set(p.strategy)!={VERSION,BASE}:
        raise ValueError("必須有決策及 XGBoost 結果")
    for col in ("prediction","actual","up_probability"):
        p[col]=pd.to_numeric(p[col],errors="raise")
    if (not p.prediction.isin([0,1]).all() or not p.actual.isin([0,1]).all()
            or not p.up_probability.between(0,1).all()):
        raise ValueError("無效預測資料")
    for name,prefix in ((VERSION,"decision"),(BASE,"base")):
        raw=p[p.strategy==name][KEY+["prediction","actual","up_probability"]].rename(
            columns={k:f"{prefix}_{k}" for k in ["prediction","actual","up_probability"]})
        if len(raw)!=len(d):
            raise ValueError("預測與決策日期數不一致")
        d=d.merge(raw,on=KEY,how="left",validate="one_to_one")
    if d[["decision_actual","base_actual"]].isna().any().any() or not d.decision_actual.eq(d.base_actual).all():
        raise ValueError("共同標籤不一致")
    if not d.prediction.eq(d.decision_prediction).all() or not np.allclose(d.up_probability,d.decision_up_probability):
        raise ValueError("決策與預測資料不一致")
    d["decision_at"]=pd.to_datetime(d.decision_at,utc=True,errors="raise")
    d["latest_history_known_at"]=pd.to_datetime(d.latest_history_known_at,utc=True,errors="raise")
    if (d.latest_history_known_at>d.decision_at).any() or d.decision_at.isna().any():
        raise ValueError("存在無效決策時間或未來歷史標籤")
    if not d.switched.isin([0,1]).all() or not d.switched.eq((d.previous_champion!=d.selected_strategy).astype(int)).all():
        raise ValueError("切換狀態不一致")
    d=d.sort_values(["stock","feature_date"]).reset_index(drop=True)
    for _,g in d.groupby("stock"):
        if (g.previous_champion.iloc[0]!=BASE or
                not g.previous_champion.iloc[1:].to_numpy().tolist()==g.selected_strategy.iloc[:-1].to_numpy().tolist()):
            raise ValueError("現役策略連續性不一致")
    for role,col in (("chosen","selected_strategy"),("incumbent","previous_champion")):
        r=s[KEY+["strategy","accuracy","balanced_accuracy","brier","recent_accuracy"]].rename(
            columns={"strategy":col,**{k:f"{role}_{k}" for k in ["accuracy","balanced_accuracy","brier","recent_accuracy"]}})
        r[f"{role}_present"]=1
        d=d.merge(r,on=KEY+[col],how="left",validate="one_to_one")
        if d[f"{role}_present"].isna().any():
            raise ValueError("缺少當日候選評分")
    dc=d.decision_prediction.eq(d.decision_actual)
    bc=d.base_prediction.eq(d.base_actual)
    d["outcome"]=np.select([dc&bc,~dc&~bc,dc&~bc],LABELS[:3],default=LABELS[3])
    d["month"]=d.feature_date.str[:7]
    d["actual_direction"]=d.decision_actual.map({0:"non_up",1:"up"})
    d["decision_direction"]=d.decision_prediction.map({0:"non_up",1:"up"})
    # 原始模型方向可能與 0.5 機率門檻並不完全一致，不使用 max(p,1-p) 偽裝信心。
    d["decision_assigned_probability"]=np.where(d.decision_prediction==1,d.decision_up_probability,1-d.decision_up_probability)
    d["base_assigned_probability"]=np.where(d.base_prediction==1,d.base_up_probability,1-d.base_up_probability)
    d["decision_probability_bin"]=pd.cut(d.decision_assigned_probability,[-np.inf,.5,.6,.7,.8,np.inf],
        right=False,labels=["<50%","50-<60%","60-<70%","70-<80%","80%+"])
    d["history_accuracy_gain_pp"]=100*(d.chosen_accuracy-d.incumbent_accuracy)
    d["history_brier_delta"]=d.chosen_brier-d.incumbent_brier
    # 第一段現役 XGBoost 並未切換，另列。切換當日為 age=0。
    age=np.full(len(d),-1,dtype=int)
    for _,g in d.groupby("stock",sort=False):
        last=None
        for k,(idx,row) in enumerate(g.iterrows()):
            if row.switched:
                last=k
            if last is not None:
                age[idx]=k-last
    d["switch_age"]=age
    d["switch_age_group"]=np.select([age<0,age==0,(age>=1)&(age<=4),(age>=5)&(age<=9),(age>=10)&(age<=19)],
        ["before_first_switch","switch_day","1-4","5-9","10-19"],default="20+")
    return d


def summarize(d,keys):
    rows=[]
    for key,g in d.groupby(keys,sort=True,observed=True,dropna=False):
        key=key if isinstance(key,tuple) else (key,)
        counts=g.outcome.value_counts()
        a,b,c,z=[int(counts.get(k,0)) for k in LABELS]
        size=len(g)
        rows.append(dict(**dict(zip(keys,key)),samples=size,both_correct=a,both_wrong=b,
                         improved=c,worsened=z,disagreements=c+z,
                         decision_accuracy=100*(a+c)/size,base_accuracy=100*(a+z)/size,
                         delta_pp=100*(c-z)/size,small_sample="yes" if size<20 else ""))
    return pd.DataFrame(rows)


def run(path):
    d=assemble(*load(path))
    d["scope"]="all"
    print("[OVERALL] 同日正誤變化；準確率及差異以百分比／百分點表示")
    print(summarize(d,["scope"]).round(2).to_string(index=False))
    for title,keys in (("PER STOCK",["stock"]),("SELECTED STRATEGY",["selected_strategy"]),
                       ("UNDERLYING MODEL",["selected_origin"]),("SWITCH AGE",["switch_age_group"]),
                       ("PER MONTH",["month"]),("ACTUAL DIRECTION",["actual_direction"]),
                       ("ASSIGNED PROBABILITY",["decision_probability_bin"])):
        print(f"\n[{title}]")
        print(summarize(d,keys).round(2).to_string(index=False))
    switched=d[d.switched==1]
    print("\n[SWITCH HISTORY] 切換當日之前的歷史優勢，不是未來表現")
    cols=KEY+["previous_champion","selected_strategy","history_accuracy_gain_pp","history_brier_delta","outcome"]
    print(switched[cols].round(4).to_string(index=False) if len(switched) else "無切換")
    print("\n[WORSENED CASES] 原本 XGBoost 正確、決策引擎錯誤")
    bad=d[d.outcome=="worsened"]
    cols=KEY+["selected_strategy","selected_origin","switch_age","actual_direction","decision_direction",
              "decision_assigned_probability","base_assigned_probability","reason"]
    print(bad[cols].round(4).to_string(index=False) if len(bad) else "無")
    print("\n僅事後描述；少於20筆標為 small_sample。方向為非上漲（含持平）／上漲。")
    print("未校準的原始機率不是可信度；分組差異不代表因果或獨立驗證。")
    print("未修改任何資料庫、未重新訓練、未呼叫 API。")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db",type=Path,required=True)
    run(ap.parse_args().db)
