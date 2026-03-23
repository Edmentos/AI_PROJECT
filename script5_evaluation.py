"""
script5_evaluation.py

Improved evaluation and backtest:
- evaluates classification quality
- uses tuned economic thresholds
- supports LONG and SHORT trades
- uses TP/SL and max-hold exits
- saves trade log, summary, confusion matrix, equity curve, and sample charts
"""

import argparse
import json
import logging
import pickle
from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Improved evaluation and backtest")
    parser.add_argument("--data_dir", type=str, default="datasets")
    parser.add_argument("--labeled_dir", type=str, default="labeled")
    parser.add_argument("--model_dir", type=str, default="output")
    parser.add_argument("--output_dir", type=str, default="output")
    parser.add_argument("--trading_cost", type=float, default=0.0005)
    parser.add_argument("--max_holding_bars", type=int, default=30)
    parser.add_argument("--num_sample_tickers", type=int, default=5)
    return parser.parse_args()


def load_model_and_metadata(model_dir: Path):
    model = lgb.Booster(model_file=str(model_dir / "models" / "best_model.txt"))
    with open(model_dir / "models" / "model_metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    return model, meta


def load_npz(split_dir: Path):
    data = np.load(split_dir / "dataset.npz")
    X = data["X"]
    y = data["y"]
    with open(split_dir / "metadata.pkl", "rb") as f:
        meta = pickle.load(f)
    return X, y, meta


def flatten_features(X: np.ndarray):
    return X.reshape(X.shape[0], -1).astype(np.float32, copy=False)


def probs_to_signal(probs, long_threshold, short_threshold, min_gap):
    sell_p = probs[:, 0]
    hold_p = probs[:, 1]
    buy_p = probs[:, 2]

    signal = np.ones(len(probs), dtype=np.int32)
    long_mask = (buy_p >= long_threshold) & ((buy_p - np.maximum(sell_p, hold_p)) >= min_gap)
    short_mask = (sell_p >= short_threshold) & ((sell_p - np.maximum(buy_p, hold_p)) >= min_gap)
    signal[long_mask] = 2
    signal[short_mask] = 0
    return signal


def save_confusion_matrix(cm, out_file: Path):
    plt.figure(figsize=(8, 6))
    plt.imshow(cm, interpolation="nearest")
    plt.title("Confusion Matrix")
    plt.colorbar()
    classes = ["SELL", "HOLD", "BUY"]
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes)
    plt.yticks(tick_marks, classes)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")

    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close()


def classification_metrics(y_true, y_pred, report_dir: Path):
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2], zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    report = classification_report(y_true, y_pred, target_names=["SELL", "HOLD", "BUY"], zero_division=0)

    with open(report_dir / "test_metrics.txt", "w", encoding="utf-8") as f:
        f.write("TEST SET EVALUATION\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Overall Accuracy: {accuracy:.6f}\n\n")
        f.write(report)

    save_confusion_matrix(cm, report_dir / "confusion_matrix.png")

    return {
        "overall_accuracy": float(accuracy),
        "sell_precision": float(precision[0]),
        "sell_recall": float(recall[0]),
        "sell_f1": float(f1[0]),
        "sell_support": int(support[0]),
        "hold_precision": float(precision[1]),
        "hold_recall": float(recall[1]),
        "hold_f1": float(f1[1]),
        "hold_support": int(support[1]),
        "buy_precision": float(precision[2]),
        "buy_recall": float(recall[2]),
        "buy_f1": float(f1[2]),
        "buy_support": int(support[2]),
    }


def load_labeled_split(labeled_dir: Path, split_name: str):
    out = {}
    for f in (labeled_dir / split_name).glob("*.csv"):
        if f.name.startswith("_"):
            continue
        df = pd.read_csv(f)
        df["DateTime"] = pd.to_datetime(df["DateTime"])
        out[f.stem] = df.sort_values("DateTime").reset_index(drop=True)
    return out


def build_lookup(ticker_data: dict[str, pd.DataFrame]):
    lookup = {}
    for ticker, df in ticker_data.items():
        use = df[["DateTime", "TradeDate", "Close", "TrailingVol"]].copy()
        use["DateTime"] = pd.to_datetime(use["DateTime"])
        lookup[ticker] = use.set_index("DateTime")
    return lookup


def backtest(pred_probs, pred_classes, metadata, ticker_data, trading_cost, max_holding_bars, long_threshold, short_threshold, min_gap):
    lookup = build_lookup(ticker_data)

    events = []
    for p, c, m in zip(pred_probs, pred_classes, metadata):
        events.append({
            "timestamp": pd.Timestamp(m["timestamp"]),
            "ticker": str(m["ticker"]),
            "pred_class": int(c),
            "sell_p": float(p[0]),
            "hold_p": float(p[1]),
            "buy_p": float(p[2]),
        })
    events.sort(key=lambda x: x["timestamp"])

    trades = []
    position = None

    for ev in events:
        ts = ev["timestamp"]
        ticker = ev["ticker"]

        if ticker not in lookup or ts not in lookup[ticker].index:
            continue

        row = lookup[ticker].loc[ts]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]

        price = float(row["Close"])
        trade_date = row["TradeDate"]
        vol = float(row["TrailingVol"]) if pd.notna(row["TrailingVol"]) else np.nan

        sig = probs_to_signal(
            np.array([[ev["sell_p"], ev["hold_p"], ev["buy_p"]]]),
            long_threshold=long_threshold,
            short_threshold=short_threshold,
            min_gap=min_gap
        )[0]

        if position is None:
            if sig in (0, 2) and np.isfinite(vol) and vol > 0:
                position = {
                    "ticker": ticker,
                    "side": "long" if sig == 2 else "short",
                    "entry_time": ts,
                    "entry_date": trade_date,
                    "entry_price": price,
                    "entry_vol": vol,
                    "bars_held": 0,
                }
            continue

        # one position at a time globally
        if ticker != position["ticker"]:
            continue

        position["bars_held"] += 1

        entry_price = position["entry_price"]
        entry_vol = max(position["entry_vol"], 1e-6)
        log_ret = np.log(price / entry_price)

        tp_ret = 1.8 * entry_vol
        sl_ret = 1.2 * entry_vol

        exit_reason = None
        if position["side"] == "long":
            if log_ret >= tp_ret:
                exit_reason = "tp_long"
            elif log_ret <= -sl_ret:
                exit_reason = "sl_long"
            elif sig == 0:
                exit_reason = "flip_to_short"
            gross = (price - entry_price) / entry_price
        else:
            short_log_ret = -log_ret
            if short_log_ret >= tp_ret:
                exit_reason = "tp_short"
            elif short_log_ret <= -sl_ret:
                exit_reason = "sl_short"
            elif sig == 2:
                exit_reason = "flip_to_long"
            gross = (entry_price - price) / entry_price

        if pd.Timestamp(trade_date).date() != pd.Timestamp(position["entry_date"]).date():
            exit_reason = "day_boundary"
        elif position["bars_held"] >= max_holding_bars:
            exit_reason = exit_reason or "max_hold"
        elif ts.time().hour == 15 and ts.time().minute >= 55:
            exit_reason = exit_reason or "day_end"

        if exit_reason is None:
            continue

        net = gross - trading_cost
        trades.append({
            "ticker": position["ticker"],
            "side": position["side"],
            "entry_time": position["entry_time"],
            "exit_time": ts,
            "entry_price": position["entry_price"],
            "exit_price": price,
            "price_return": gross,
            "trading_cost": trading_cost,
            "net_return": net,
            "reason": exit_reason,
        })
        position = None

    trade_df = pd.DataFrame(trades)
    if trade_df.empty:
        trade_df = pd.DataFrame(columns=[
            "ticker", "side", "entry_time", "exit_time", "entry_price", "exit_price",
            "price_return", "trading_cost", "net_return", "reason"
        ])
        trade_df["cumulative_return"] = pd.Series(dtype=float)
    else:
        trade_df["cumulative_return"] = (1.0 + trade_df["net_return"]).cumprod() - 1.0

    return trade_df


def save_equity_curve(trade_df: pd.DataFrame, out_file: Path):
    plt.figure(figsize=(12, 6))
    if trade_df.empty:
        plt.plot([0], [0])
        plt.text(0, 0, "No trades")
    else:
        plt.plot(np.arange(len(trade_df)), trade_df["cumulative_return"] * 100.0, linewidth=2)
    plt.axhline(0, linestyle="--", alpha=0.6)
    plt.title("Equity Curve")
    plt.xlabel("Trade Number")
    plt.ylabel("Cumulative Return (%)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close()


def plot_sample_ticker_charts(trade_df: pd.DataFrame, ticker_data: dict[str, pd.DataFrame], out_dir: Path, num_sample_tickers: int):
    if trade_df.empty:
        return

    sample_tickers = list(trade_df["ticker"].value_counts().index[:num_sample_tickers])

    for ticker in sample_tickers:
        if ticker not in ticker_data:
            continue

        df = ticker_data[ticker].copy()
        df["DateTime"] = pd.to_datetime(df["DateTime"])

        tdf = trade_df[trade_df["ticker"] == ticker].copy()

        plt.figure(figsize=(14, 7))
        plt.plot(df["DateTime"], df["Close"], linewidth=1, label="Close")

        longs = tdf[tdf["side"] == "long"]
        shorts = tdf[tdf["side"] == "short"]

        if not longs.empty:
            plt.scatter(longs["entry_time"], longs["entry_price"], marker="^", s=60, label="Long Entry")
            plt.scatter(longs["exit_time"], longs["exit_price"], marker="x", s=60, label="Long Exit")

        if not shorts.empty:
            plt.scatter(shorts["entry_time"], shorts["entry_price"], marker="v", s=60, label="Short Entry")
            plt.scatter(shorts["exit_time"], shorts["exit_price"], marker="x", s=60, label="Short Exit")

        plt.title(f"{ticker} - Trades")
        plt.xlabel("DateTime")
        plt.ylabel("Close")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(out_dir / f"{ticker}_predictions.png", dpi=300, bbox_inches="tight")
        plt.close()


def save_results_summary(metrics: dict, trade_df: pd.DataFrame, model_meta: dict, report_dir: Path):
    total_trades = int(len(trade_df))
    total_return = float(trade_df["net_return"].sum()) if total_trades else 0.0
    avg_return = float(trade_df["net_return"].mean()) if total_trades else 0.0
    win_rate = float((trade_df["net_return"] > 0).mean()) if total_trades else 0.0

    rows = []
    for k, v in metrics.items():
        rows.append({"metric": k, "value": v})

    rows.extend([
        {"metric": "total_trades", "value": total_trades},
        {"metric": "total_return", "value": total_return},
        {"metric": "avg_return", "value": avg_return},
        {"metric": "win_rate", "value": win_rate},
    ])

    for k, v in model_meta.items():
        rows.append({"metric": f"model_{k}", "value": v})

    pd.DataFrame(rows).to_csv(report_dir / "results_summary.csv", index=False)


def main(args):
    out_dir = Path(args.output_dir)
    report_dir = out_dir / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    model, model_meta = load_model_and_metadata(Path(args.model_dir))
    X_test, y_test, meta_test = load_npz(Path(args.data_dir) / "test")
    X_test_flat = flatten_features(X_test)

    probs = model.predict(X_test_flat, num_iteration=model.best_iteration)

    long_threshold = float(model_meta.get("long_threshold", 0.55))
    short_threshold = float(model_meta.get("short_threshold", 0.55))
    min_gap = float(model_meta.get("min_gap", 0.05))

    y_pred = probs_to_signal(probs, long_threshold, short_threshold, min_gap)
    metrics = classification_metrics(y_test, y_pred, report_dir)

    ticker_data = load_labeled_split(Path(args.labeled_dir), "test")
    trade_df = backtest(
        pred_probs=probs,
        pred_classes=y_pred,
        metadata=meta_test,
        ticker_data=ticker_data,
        trading_cost=args.trading_cost,
        max_holding_bars=args.max_holding_bars,
        long_threshold=long_threshold,
        short_threshold=short_threshold,
        min_gap=min_gap,
    )

    trade_df.to_csv(report_dir / "trade_log.csv", index=False)
    save_equity_curve(trade_df, report_dir / "equity_curve.png")
    plot_sample_ticker_charts(trade_df, ticker_data, report_dir, args.num_sample_tickers)
    save_results_summary(metrics, trade_df, model_meta, report_dir)

    logger.info("Total trades: %d", len(trade_df))
    if not trade_df.empty:
        logger.info("Total return: %.4f", trade_df["net_return"].sum())
        logger.info("Win rate: %.4f", (trade_df["net_return"] > 0).mean())

    logger.info("Done")


if __name__ == "__main__":
    main(parse_args())