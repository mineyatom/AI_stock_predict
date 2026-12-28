"""Run from project root: python -m experiments.model_trial 2330 --from-audit FILE."""
import argparse
from pathlib import Path
from ml.model_factory import MODEL_NAMES, FEATURES, predict_one
from ml.sequence_pipeline import read_audit, prepare_trial

DL_NAMES = ("lstm", "gru", "tcn")

def main():
    parser = argparse.ArgumentParser(description="Nine model audit snapshot smoke test")
    parser.add_argument("stock", nargs="?", default="2330")
    parser.add_argument("--from-audit", type=Path, required=True)
    parser.add_argument("--model", choices=[*MODEL_NAMES, *DL_NAMES, "ml", "dl", "all"], default="all")
    parser.add_argument("--window", type=int, default=30)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    if args.window < 2 or args.epochs < 1:
        parser.error("window >= 2 and epochs >= 1")
    stock = args.stock.split(".")[0]
    names = {"ml": MODEL_NAMES, "dl": DL_NAMES, "all": (*MODEL_NAMES, *DL_NAMES)}.get(args.model, (args.model,))
    data = prepare_trial(read_audit(args.from_audit, stock), window=args.window)
    print("="*66)
    print(f"股票: {stock} | 快照特徵日期: {data.feature_date.date()} | 收盤參考價: {data.close:.2f}")
    print(f"決策截點 (UTC): {data.decision_at} | 最晚已知訓練標籤 (UTC): {data.last_label_known_at}")
    print(f"九模型共用訓練終點: {len(data.y)} | 上漲: {data.y.sum()} | 特徵: {len(FEATURES)}")
    print(f"DL input: {data.seq_train.shape} | Window: {args.window} | Epochs: {args.epochs}")
    print("快照獨立運行測試，不是即時行情或歷史準確率；0 = 非上漲（含持平）。")
    print("ML 使用相同訓練終點的單日特徵；DL 使用完整序列。")
    for name in names:
        print("-"*66, flush=True)
        print(f"模型: {name}", flush=True)
        if name in DL_NAMES:
            from ml.deep_models import predict_deep
            result = predict_deep(name, data.seq_train, data.y, data.seq_latest,
                                  epochs=args.epochs, device=args.device)
            print(f"Device: {result['device']} | Epochs: {result['epochs']}")
        else:
            result = predict_one(name, data.X, data.y, data.latest)
            print("Device: CPU")
        print(f"預測方向: {result['direction']}")
        print(f"上漲機率: {result['up_probability']:.2f}%")
        print(f"非上漲機率: {result['non_up_probability']:.2f}%")
        print(f"原始信心值: {result['confidence']:.2f}%")
        print(f"模型訓練及推論: {result['elapsed_seconds']:.2f} 秒", flush=True)
    print("="*66)
    print("測試完成。唯讀研究快照；未寫入資料庫、未使用 FinMind，未選擇最佳模型。")

if __name__ == "__main__":
    main()
