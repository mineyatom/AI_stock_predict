"""共用特徵工程：正式整合前的獨立資料入口。

保持研究版 17 個特徵與原始公式，不載入正式 predictor、排程或 SQLite 寫入模組。
目前僅供手動檢查：python -m ml.feature_pipeline --self-test
或 python -m ml.feature_pipeline 2330 --from-audit FILE
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from .model_factory import FEATURES
from .sequence_pipeline import read_audit, prepare_trial

PIPELINE_VERSION = "aligned_features_1"
WINDOW = 30
MIN_TRAIN = 252

US = {"NVDA": "NVDA", "SOX": "^SOX", "QQQ": "QQQ"}
INST = ["Foreign_Investor", "Investment_Trust", "Dealer_self", "Dealer_Hedging"]
TW = "Asia/Taipei"
NY = "America/New_York"
SCHEMA_VERSION = "V12.0-audit-1"
START = "2024-01-01"


def localized_at(dates, zone, hour):
    # 先建立本地牆鐘時間再轉 UTC，避免夏令時間轉換日的偏移。
    return (pd.to_datetime(dates).dt.normalize() + pd.Timedelta(hours=hour)).dt.tz_localize(zone).dt.tz_convert("UTC")


def dates_only(raw, name):
    if raw.empty or "date" not in raw:
        raise ValueError(f"{name} 資料為空或缺少 date")
    out = raw.copy()
    out["date"] = pd.to_datetime(out["date"], errors="raise").dt.normalize()
    if out.date.isna().any():
        raise ValueError(f"{name} 日期缺失")
    return out


def daily(raw, name):
    out = dates_only(raw, name).drop_duplicates()
    if out.date.duplicated().any():
        raise ValueError(f"{name} 有日期重複且內容不一致，停止而非任意保留")
    return out.sort_values("date").reset_index(drop=True)


def num(data):
    return pd.to_numeric(data, errors="coerce").replace([np.inf, -np.inf], np.nan)


def align_us(base, raw, name):
    # 日行情日期假設為美東交易日；16:00 NY + 2 小時發布緩衝。
    us = daily(raw, name)
    if "Close" not in us and "close" in us:
        us = us.rename(columns={"close": "Close"})
    us["Close"] = num(us["Close"]).where(lambda x: x > 0)
    us[f"{name}_Return"] = us.Close.pct_change(fill_method=None)
    us[f"{name}_source_date"] = us.date
    us[f"{name}_available_at"] = localized_at(us.date, NY, 16) + pd.Timedelta(hours=2)
    source = f"{name}_source_date"
    avail = f"{name}_available_at"
    overlap = int(base.date.isin(us.date[us[f"{name}_Return"].notna()]).sum())
    out = pd.merge_asof(base.sort_values("decision_at"),
                        us[[source, avail, f"{name}_Return"]].sort_values(avail),
                        left_on="decision_at", right_on=avail,
                        direction="backward", allow_exact_matches=True)
    # 休市時保留最近已完成的日報酬，但超過七日標示缺失。
    stale = (out.decision_at - out[avail]) > pd.Timedelta(days=7)
    out.loc[stale, f"{name}_Return"] = np.nan
    matched = out[avail].notna()
    if (out.loc[matched, avail] > out.loc[matched, "decision_at"]).any():
        raise AssertionError(f"{name} 有未到時資料")
    # 台北晚上 21:00 時，美東同名日期的完整收盤不應被使用。
    if (out.loc[matched, source] >= out.loc[matched, "date"]).any():
        raise AssertionError(f"{name} 有同日或未來美東交易日期")
    return out, {"legacy_same_date_match_count": overlap,
                 "aligned_count": int(out[f"{name}_Return"].notna().sum()),
                 "stale_count": int(stale.sum())}


def build_audited(price, market, inst, us, asof=None):
    import ta
    asof = pd.Timestamp.now(tz="UTC") if asof is None else pd.Timestamp(asof).tz_convert("UTC")
    p = daily(price, "個股").rename(columns={"open": "Open", "max": "High", "min": "Low",
                                            "close": "Close", "Trading_Volume": "Volume"})
    for key in ["Open", "High", "Low", "Close", "Volume"]:
        p[key] = num(p[key])
        p[key] = p[key].where(p[key] >= 0 if key == "Volume" else p[key] > 0)
    m = daily(market, "TAIEX")
    m["decision_at"] = localized_at(m.date, TW, 21)
    m = m[m.decision_at <= asof].copy()
    if m.empty:
        raise ValueError("沒有已到決策截點的大盤交易日期")
    p = p[localized_at(p.date, TW, 21) <= asof]
    if not p.date.isin(m.date).all():
        raise ValueError("個股存在大盤缺少的交易日，請檢查資料來源完整性")
    # 保留大盤每個交易日。個股缺行情的日期保持缺失，不跳過後當作隔日。
    m["market_close"] = num(m["close"]).where(lambda x: x > 0)
    m["Market_Return"] = m.market_close.pct_change(fill_method=None)
    m["Market_RSI"] = ta.momentum.RSIIndicator(m.market_close, 14).rsi()
    m["Market_Volatility"] = m.Market_Return.rolling(10).std()
    b = m[["date", "decision_at", "Market_Return", "Market_RSI", "Market_Volatility"]].merge(
        p[["date", "Open", "High", "Low", "Close", "Volume"]], on="date", how="left", validate="one_to_one")
    b = b.sort_values("date").reset_index(drop=True)
    b["target_date"] = b.date.shift(-1)
    b["target_known_at"] = b.decision_at.shift(-1)  # 保守假設下一交易日 21:00 已知台股收盤。
    b["Tomorrow_Close"] = b.Close.shift(-1)
    b["Target"] = np.where(b.Close.notna() & b.Tomorrow_Close.notna(),
                           (b.Tomorrow_Close > b.Close).astype(int), np.nan)
    b["Return"] = b.Close.pct_change(fill_method=None)
    for i in (1, 2, 3):
        b[f"Return_{i}"] = b.Return.shift(i)
    st = ta.momentum.StochasticOscillator(b.High, b.Low, b.Close, 14, 3)
    b["K"], b["D"] = st.stoch(), st.stoch_signal()
    b["Volume_MA5"] = b.Volume.rolling(5).mean()
    ii = dates_only(inst, "法人").drop_duplicates()
    if ii.duplicated(["date", "name"]).any():
        raise ValueError("法人資料同日同類別重複，請核對來源")
    ii["net"] = num(ii.buy) - num(ii.sell)
    pivot = ii.pivot(index="date", columns="name", values="net").reindex(columns=INST).reset_index()
    b = b.merge(pivot, on="date", how="left", validate="one_to_one")
    audit = {}
    for name in US:
        b, audit[name] = align_us(b, us[name], name)
    b[list(FEATURES)] = b[list(FEATURES)].replace([np.inf, -np.inf], np.nan)
    b["features_ok"] = b[list(FEATURES)].notna().all(axis=1) & b.Close.notna()
    b["label_ok"] = b.Target.notna() & b.target_known_at.notna() & (b.target_known_at <= asof)
    b["eligible"] = b.features_ok & b.label_ok
    audit.update({"asof": asof.isoformat(), "market_rows": len(b),
                  "missing_individual_close": int(b.Close.isna().sum()),
                  "feature_valid_rows": int(b.features_ok.sum()),
                  "label_valid_rows": int(b.label_ok.sum()),
                  "eligible_rows": int(b.eligible.sum()),
                  "missing_features": {c: int(b[c].isna().sum()) for c in FEATURES},
                  "first_eligible": str(b.loc[b.eligible, "date"].min()),
                  "last_eligible": str(b.loc[b.eligible, "date"].max())})
    return b, audit



def expected_date(value):
    """只接受明確且不含時刻的台北交易日期。"""
    value = str(value)
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise ValueError("特徵日期必須為 YYYY-MM-DD")
    return pd.Timestamp(value)


def prepare_inputs(frame, feature_date, window=WINDOW, minimum=MIN_TRAIN):
    """嚴格共用訓練終點：不允許跳到較舊日期，不允許未到時行情。"""
    expected = expected_date(feature_date)
    if frame.empty:
        raise ValueError("沒有特徵資料")
    b = frame.reset_index(drop=True)
    dates = pd.to_datetime(b.date, errors="raise")
    if dates.iloc[-1] != expected:
        raise ValueError(f"最新資料日 {dates.iloc[-1].date()} 與預期 {expected.date()} 不符")
    cutoff = pd.to_datetime(b.decision_at, utc=True, errors="raise")
    expected_cutoff = localized_at(dates, TW, 21)
    if not cutoff.eq(expected_cutoff).all():
        raise ValueError("決策時間不是台北當日21:00")
    for name in US:
        stamp = pd.to_datetime(b[f"{name}_available_at"], utc=True, errors="raise")
        src = pd.to_datetime(b[f"{name}_source_date"], errors="raise")
        used = b[f"{name}_Return"].notna()
        if (used & (stamp.isna() | src.isna() | (src >= dates) |
                    (stamp > cutoff) | ((cutoff-stamp) > pd.Timedelta(days=7)))).any():
            raise ValueError(f"{name} 有缺失、同日、未到時或過期的來源")
        if (used & (stamp != (localized_at(src, NY, 16) + pd.Timedelta(hours=2)))).any():
            raise ValueError(f"{name} 來源日期與可知時間不一致")
    # 重新檢查標籤，避免未知翌日結果被誤填為 0。
    close = num(b.Close)
    next_close = close.shift(-1)
    expected_target = np.where(close.gt(0) & next_close.gt(0),
                               (next_close > close).astype(int), np.nan)
    if not np.allclose(num(b.Target), expected_target, equal_nan=True):
        raise ValueError("隔日標籤與原始收盤價不一致")
    if not pd.to_datetime(b.target_date, errors="raise").equals(dates.shift(-1)):
        raise ValueError("標籤日期不符合下一個大盤交易日")
    if not pd.to_datetime(b.target_known_at, utc=True, errors="raise").equals(cutoff.shift(-1)):
        raise ValueError("標籤可知時間不符合下一個決策截點")
    if pd.notna(b.Target.iloc[-1]) or pd.notna(b.target_known_at.iloc[-1]):
        raise ValueError("最新特徵日不可已有未來標籤")
    # 沿用既有研究序列模組，ML/DL 採相同的訓練終點。
    return prepare_trial(b, window=window, minimum=minimum)


class FeatureBatch:
    """每次批次新建；共用大盤和美股請求，不跨批次保留快取。

    feature_date 必須由呼叫端明確提供（之後由市場日曆/排程決定）。
    下載時間可能晚於決策截點，不代表能證明當時資料已發布。
    """
    def __init__(self, api, feature_date, collected_at=None):
        self.api = api
        self.day = expected_date(feature_date)
        self.cutoff = (self.day + pd.Timedelta(hours=21)).tz_localize(TW).tz_convert("UTC")
        self.collected_at = (pd.Timestamp.now(tz="UTC") if collected_at is None
                             else pd.Timestamp(collected_at).tz_convert("UTC"))
        if self.collected_at < self.cutoff:
            raise ValueError("未到指定交易日21:00，不可收集該日決策資料")
        self._shared = None

    def collect(self, stock):
        stock = str(stock).strip().split(".")[0]
        if not re.fullmatch(r"\d{4,6}", stock):
            raise ValueError("股票代號格式錯誤")
        end = str(self.day.date())
        if self._shared is None:
            market = self.api.taiwan_stock_daily(
                stock_id="TAIEX", start_date=START, end_date=end)
            market = daily(market, "TAIEX")
            if market.date.iloc[-1] != self.day:
                raise ValueError("TAIEX 最新資料與預期交易日不同，停止而非使用過期行情")
            us = {name: self.api.get_data(dataset="USStockPrice", data_id=symbol,
                                         start_date=START, end_date=end)
                  for name, symbol in US.items()}
            if any(x.empty for x in us.values()):
                raise ValueError("美股資料未完整取得")
            self._shared = (market, us)
        market, us = self._shared
        price = self.api.taiwan_stock_daily(stock_id=stock, start_date=START, end_date=end)
        inst = self.api.taiwan_stock_institutional_investors(
            stock_id=stock, start_date=START, end_date=end)
        b, audit = build_audited(price, market.copy(), inst,
                                 {k: v.copy() for k, v in us.items()}, asof=self.cutoff)
        audit.update(pipeline_version=PIPELINE_VERSION, feature_date=end,
                     collected_at=self.collected_at.isoformat(),
                     publication_policy="歷史日線及法人發布時間為假設，未驗證逐時點原始快照")
        return b, audit


def report(stock, b, feature_date, source):
    d = prepare_inputs(b, feature_date)
    row = b.iloc[-1]
    print(f"[PIPELINE] {PIPELINE_VERSION} | {source}")
    print(f"[INPUT] {stock} | 特徵日 {d.feature_date.date()} | 收盤 {d.close:.2f}")
    print(f"[TIME] 決策截點 {d.decision_at.isoformat()} | 最晚已知標籤 {d.last_label_known_at.isoformat()}")
    for name in US:
        print(f"[US] {name} | 來源日 {pd.Timestamp(row[f'{name}_source_date']).date()} | "
              f"可知時間 {pd.Timestamp(row[f'{name}_available_at']).isoformat()}")
    print(f"[ML] {d.X.shape} | [DL] {d.seq_train.shape} | 最新序列 {d.seq_latest.shape}")
    print(f"[LABEL] 上漲 {int(d.y.sum())} | 非上漲 {len(d.y)-int(d.y.sum())} | 最新標籤未知")
    print("[PASS] 資料入口通過；未訓練、未寫入任何資料庫、未啟用排程。")


def self_test():
    """合成行情與既有 benchmark 逐欄比對，不消耗 API。"""
    from experiments.benchmark import build_audited as reference
    dates = pd.bdate_range("2024-01-02", periods=420)
    t = np.arange(len(dates))
    close = 100 + .05*t + 2*np.sin(t/4)
    price = pd.DataFrame(dict(date=dates, open=close, max=close+1, min=close-1,
                              close=close, Trading_Volume=10000+t))
    market = pd.DataFrame(dict(date=dates, close=20000+close*10))
    inst = pd.DataFrame([dict(date=d,name=n,buy=100+i,sell=50) for i,d in enumerate(dates) for n in INST])
    ud = pd.bdate_range("2024-01-02", dates[-1])
    us = {name:pd.DataFrame(dict(date=ud,Close=100+np.arange(len(ud))*.1+
                                      np.sin(np.arange(len(ud))/3))) for name in US}
    day = str(dates[-1].date())
    cutoff = (dates[-1]+pd.Timedelta(hours=21)).tz_localize(TW).tz_convert("UTC")
    # 此處故意讓美股快照含尚未收盤的同名日期，確認不會使用它。
    actual, audit = build_audited(price,market,inst,us,asof=cutoff)
    baseline, _ = reference(price,market,inst,us,asof=cutoff)
    pd.testing.assert_frame_equal(actual,baseline)
    d=prepare_inputs(actual,day)
    assert d.seq_latest.shape==(1,WINDOW,len(FEATURES))
    assert d.last_label_known_at <= cutoff
    assert actual.Target.iloc[-1] != actual.Target.iloc[-1]  # NaN
    def rejects(frame, requested):
        try:
            prepare_inputs(frame,requested)
        except ValueError:
            return
        raise AssertionError("異常輸入未攔截")
    rejects(actual.iloc[:-1],day)
    bad=actual.copy();bad.loc[bad.index[-1],"NVDA_source_date"]=dates[-1]
    rejects(bad,day)
    bad=actual.copy();bad.loc[bad.index[-1],"Return"]=np.nan
    rejects(bad,day)
    bad=actual.copy();bad.loc[bad.index[-1],"Target"]=0
    rejects(bad,day)
    class DummyAPI:
        def __init__(self): self.calls=[]
        def taiwan_stock_daily(self,stock_id,**kwargs):
            self.calls.append(stock_id)
            return (market if stock_id=="TAIEX" else price).copy()
        def taiwan_stock_institutional_investors(self,stock_id,**kwargs):
            self.calls.append("inst:"+stock_id)
            return inst.copy()
        def get_data(self,dataset,data_id,**kwargs):
            self.calls.append(data_id)
            return us[next(k for k,v in US.items() if v==data_id)].copy()
    api=DummyAPI()
    batch=FeatureBatch(api,day,collected_at=cutoff)
    for stock in ("2330","2317"):
        b,_=batch.collect(stock)
        pd.testing.assert_frame_equal(b,actual)
        prepare_inputs(b,day)
    assert len(api.calls)==8
    assert api.calls.count("TAIEX")==1
    print("[SELF TEST] 與現有 benchmark 特徵逐欄相符；過期、未到時、缺值、未知標籤均攔截")
    print("[SELF TEST] 兩股票共用行情快取：模擬 8 次請求；無實際 API 呼叫")
    print("[PASS] 合成資料驗證通過；非真實績效。")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stock",nargs="?")
    modes=parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--self-test",action="store_true")
    modes.add_argument("--from-audit",type=Path)
    args=parser.parse_args()
    if args.self_test:
        self_test()
    else:
        if not args.stock:
            parser.error("--from-audit 需指定股票代號")
        b=read_audit(args.from_audit,args.stock)
        # 唯讀歷史演練，明確使用快照最末日，並非 live 預測。
        day=str(pd.Timestamp(b.date.iloc[-1]).date())
        report(args.stock,b,day,"歷史快照（非即時資料）")


if __name__=="__main__":
    main()
