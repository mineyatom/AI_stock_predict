"""Shared ML factory: parameters preserved from model_trial_v3.py."""
from time import perf_counter
import numpy as np

FEATURES = (
    "Volume_MA5", "Return", "Return_1", "Return_2", "Return_3",
    "K", "D", "Foreign_Investor", "Investment_Trust", "Dealer_self",
    "Dealer_Hedging", "Market_Return", "Market_RSI", "Market_Volatility",
    "NVDA_Return", "SOX_Return", "QQQ_Return",
)


MODEL_NAMES = ("xgboost", "lightgbm", "catboost", "random_forest", "logistic_regression", "svm")
DL_NAMES = ("lstm", "gru", "tcn", "transformer")
ALL_MODEL_NAMES = (*MODEL_NAMES, *DL_NAMES)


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
    if name in ("logistic_regression", "svm"):
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        # 每次 fit 只在當輪訓練樣本估計尺度；測試資料只做 transform。
        if name == "logistic_regression":
            from sklearn.linear_model import LogisticRegression
            estimator = LogisticRegression(C=1.0, solver="lbfgs",
                                           max_iter=2000, random_state=42)
        else:
            from sklearn.svm import SVC
            # SVC 的內部機率估計只使用外層訓練資料，但不是時序校準實驗。
            estimator = SVC(C=1.0, kernel="rbf", gamma="scale",
                            probability=True, random_state=42)
        return make_pipeline(StandardScaler(), estimator)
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
    # SVC 原始分類與內部機率估計可能不一致，明確使用機率 0.5 門檻。
    # 其他四個模型維持既有 predict() 定義不變。
    predicted = int(prob[1] >= 0.5) if name == "svm" else int(model.predict(latest)[0])
    return {
        "model": name, "direction": "上漲" if predicted == 1 else "非上漲",
        "up_probability": float(prob[1] * 100),
        "non_up_probability": float(prob[0] * 100),
        "confidence": float(prob[predicted] * 100),
        "elapsed_seconds": perf_counter() - start,
    }

