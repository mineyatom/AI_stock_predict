"""
四模型基礎測試（沿用現行正式 predictor.py）。
不修改正式預測、排程、SQLite 或前端。
執行：python model_trial_v2.py 2330 --model all
"""
import argparse
from time import perf_counter

import numpy as np
import pandas as pd

# 沿用目前正式 predictor.py 的 17 個輸入特徵。
FEATURES = (
    "Volume_MA5", "Return", "Return_1", "Return_2", "Return_3",
    "K", "D", "Foreign_Investor", "Investment_Trust", "Dealer_self",
    "Dealer_Hedging", "Market_Return", "Market_RSI", "Market_Volatility",
    "NVDA_Return", "SOX_Return", "QQQ_Return",
)


def prepare_data(df):
    required = ["date", "Close", "Tomorrow_Close", *FEATURES]
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f"缺少欄位：{', '.join(sorted(missing))}")
    if df.empty:
        raise ValueError("沒有行情資料")

    dates = pd.to_datetime(df["date"], errors="coerce")
    if dates.isna().any() or dates.duplicated().any() or not dates.is_monotonic_increasing:
        raise ValueError("行情日期無效、重複或非遞增；請先檢查 predictor.py 的資料順序")

    features = df.loc[:, list(FEATURES)].apply(pd.to_numeric, errors="coerce")
    features = features.replace([np.inf, -np.inf], np.nan)
    close = pd.to_numeric(df["Close"], errors="coerce")
    tomorrow = pd.to_numeric(df["Tomorrow_Close"], errors="coerce")

    if features.iloc[-1].isna().any() or not np.isfinite(close.iloc[-1]) or close.iloc[-1] <= 0:
        raise ValueError("最新交易日資料不完整，不使用舊日期冒充最新預測")
    if pd.notna(tomorrow.iloc[-1]):
        raise ValueError("最後一筆 Tomorrow_Close 應為空值")

    # 訓練標籤必須在最新特徵日已知；先核對原始相鄰交易日收盤價，再篩選。
    if not np.allclose(tomorrow.iloc[:-1].to_numpy(dtype=float),
                       close.iloc[1:].to_numpy(dtype=float), equal_nan=True):
        raise ValueError("Tomorrow_Close 與下一交易列收盤價不一致")
    train_mask = features.notna().all(axis=1) & np.isfinite(close) & np.isfinite(tomorrow)
    train_mask &= (close > 0) & (tomorrow > 0)
    X = features.loc[train_mask]
    y = (tomorrow.loc[train_mask] > close.loc[train_mask]).astype(int)
    if len(X) < 60 or y.nunique() != 2:
        raise ValueError("有效訓練樣本不足或只有單一類別")
    return X, y, features.iloc[[-1]], dates.iloc[-1], float(close.iloc[-1])


def create_model(name):
    if name == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=150, learning_rate=0.05, max_depth=5,
                             random_state=42, n_jobs=1)
    if name == "lightgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=150, learning_rate=0.05, max_depth=5,
                              num_leaves=31, random_state=42, n_jobs=1,
                              verbosity=-1)
    if name == "catboost":
        from catboost import CatBoostClassifier
        return CatBoostClassifier(iterations=150, learning_rate=0.05, depth=5,
                                  random_seed=42, thread_count=1,
                                  verbose=False, allow_writing_files=False)
    if name == "random_forest":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=150, max_depth=5,
                                      random_state=42, n_jobs=1)
    raise ValueError(f"不支援模型：{name}")


def predict_one(name, X, y, latest):
    model = create_model(name)
    start = perf_counter()
    model.fit(X, y)
    probabilities = np.asarray(model.predict_proba(latest)[0], dtype=float)
    if set(model.classes_) != {0, 1} or not np.isfinite(probabilities).all():
        raise ValueError("模型未返回有效二分類機率")
    prob = dict(zip(model.classes_, probabilities))
    if not np.isclose(prob[0] + prob[1], 1.0) or not all(0 <= p <= 1 for p in prob.values()):
        raise ValueError("機率數值異常")
    predicted = int(model.predict(latest)[0])
    return {
        "model": name, "direction": "上漲" if predicted == 1 else "非上漲",
        "up_probability": float(prob[1] * 100),
        "non_up_probability": float(prob[0] * 100),
        "confidence": float(prob[predicted] * 100),
        "elapsed_seconds": perf_counter() - start,
    }


def main():
    parser = argparse.ArgumentParser(description="獨立多模型單股測試（不寫入資料庫）")
    parser.add_argument("stock_id", nargs="?", default="2330")
    parser.add_argument("--model", choices=["xgboost", "lightgbm", "catboost", "random_forest", "both", "all"], default="all")
    args = parser.parse_args()
    if args.model == "all":
        names = ["xgboost", "lightgbm", "catboost", "random_forest"]
    elif args.model == "both":
        names = ["xgboost", "lightgbm"]
    else:
        names = [args.model]
    # 先檢查模型套件，避免缺套件時仍向 FinMind 下載資料。
    for name in names:
        try:
            create_model(name)
        except ImportError as exc:
            parser.exit(1, f"無法載入 {name}：{exc}\n請確認 stock_ai 環境的模型套件。\n")

    from predictor import build_feature_data, resolve_stock_code

    stock = resolve_stock_code(args.stock_id)
    X, y, latest, feature_date, close = prepare_data(build_feature_data(stock))

    print("\n" + "=" * 66)
    print(f"股票: {stock} | 最新特徵日期: {feature_date.date()} | 收盤參考價: {close:.2f}")
    print(f"共用訓練資料: {len(X)} 筆 | 特徵: {len(FEATURES)} | 上漲標籤: {int(y.sum())} 筆")
    print("0 = 非上漲（包含持平）；沿用目前正式模型的二元標籤。")
    print("以下為最新資料的原始機率，不是歷史準確率或校準機率。")
    for name in names:
        result = predict_one(name, X, y, latest)
        print("-" * 66)
        print(f"模型: {name}")
        print(f"預測方向: {result['direction']}")
        print(f"上漲機率: {result['up_probability']:.2f}%")
        print(f"非上漲機率: {result['non_up_probability']:.2f}%")
        print(f"原始信心值: {result['confidence']:.2f}%")
        print(f"模型訓練及推論: {result['elapsed_seconds']:.2f} 秒")
    print("=" * 66)
    print("測試完成。未寫入預測資料庫，也沒有依信心值選擇最佳模型。")


if __name__ == "__main__":
    main()
