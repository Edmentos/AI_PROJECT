"""
script5_evaluation.py

<<<<<<< HEAD
Improved evaluation and backtest:
- evaluates classification quality
- uses tuned economic thresholds
- supports LONG and SHORT trades
- uses TP/SL and max-hold exits
- saves trade log, summary, confusion matrix, equity curve, and sample charts
=======
Model Evaluation and Backtesting for LightGBM:
- Load trained LightGBM model
- Evaluate on test set
- Confusion matrix and metrics
- Intraday backtesting with trading costs
- Generate trade log and visualizations
>>>>>>> 358e3a8db3390303f8fc05b143ddc3c80a21c015
"""

import argparse
import json
import logging
import pickle
<<<<<<< HEAD
=======
from datetime import time
>>>>>>> 358e3a8db3390303f8fc05b143ddc3c80a21c015
from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
<<<<<<< HEAD
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
=======
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Optional progress bar
try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    tqdm = lambda x, **kwargs: x

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
>>>>>>> 358e3a8db3390303f8fc05b143ddc3c80a21c015
)
logger = logging.getLogger(__name__)


<<<<<<< HEAD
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
=======
def load_model(model_dir):
    """Load trained LightGBM model and metadata."""
    model_path = Path(model_dir) / "models" / "best_model.txt"
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    model = lgb.Booster(model_file=str(model_path))
    logger.info("Loaded model from %s", model_path)

    metadata_path = Path(model_dir) / "models" / "model_metadata.json"
    metadata = {}
    if metadata_path.exists():
        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
        logger.info("Model metadata: %s", metadata)

    return model, metadata


def flatten_features(X):
    """Convert sequence input to 2D tabular features for LightGBM."""
    if X.ndim == 3 and X.shape[-1] == 1:
        X_flat = X[:, :, 0]
    else:
        X_flat = X.reshape(X.shape[0], -1)

    return X_flat.astype(np.float32, copy=False)


def predict_with_threshold(probs, buy_sell_threshold):
    """Convert class probabilities to SELL/HOLD/BUY labels with a confidence threshold."""
    sell_probs = probs[:, 0]
    buy_probs = probs[:, 2]

    preds = np.ones(probs.shape[0], dtype=np.int32)  # default HOLD

    buy_mask = (buy_probs >= buy_sell_threshold) & (buy_probs >= sell_probs)
    sell_mask = (sell_probs >= buy_sell_threshold) & (sell_probs > buy_probs)

    preds[buy_mask] = 2
    preds[sell_mask] = 0

    return preds


def evaluate_model(model, X_test, y_test, buy_sell_threshold):
    """Evaluate model and return true labels and predictions."""
    probs = model.predict(X_test, num_iteration=model.best_iteration)
    y_pred = predict_with_threshold(probs, buy_sell_threshold)
    return y_test, y_pred


def generate_classification_report(y_true, y_pred, output_dir):
    """Generate and save classification metrics."""
    logger.info("%s", "=" * 80)
    logger.info("CLASSIFICATION METRICS")
    logger.info("%s", "=" * 80)

    accuracy = accuracy_score(y_true, y_pred)
    logger.info("Overall Accuracy: %.2f%%", accuracy * 100)

    target_names = ["SELL", "HOLD", "BUY"]
    report = classification_report(y_true, y_pred, target_names=target_names)
    cm = confusion_matrix(y_true, y_pred)

    logger.info("Classification Report:\n%s", report)
    logger.info("Confusion Matrix:\n%s", cm)

    report_dir = Path(output_dir) / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    metrics_file = report_dir / "test_metrics.txt"
    with open(metrics_file, "w", encoding="utf-8") as f:
        f.write("TEST SET EVALUATION\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Overall Accuracy: {accuracy * 100:.2f}%\n\n")
        f.write("Classification Report:\n")
        f.write(report)
        f.write("\n\nConfusion Matrix:\n")
        f.write(str(cm))

    logger.info("Saved metrics to %s", metrics_file)
    plot_confusion_matrix(cm, target_names, report_dir)
    logger.info("%s", "=" * 80)


def plot_confusion_matrix(cm, target_names, output_dir):
    """Plot and save confusion matrix."""
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=target_names,
        yticklabels=target_names,
    )
    plt.title("Confusion Matrix")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()

    plot_file = Path(output_dir) / "confusion_matrix.png"
    plt.savefig(plot_file, dpi=300, bbox_inches="tight")
    plt.close()

    logger.info("Saved confusion matrix plot to %s", plot_file)


def load_test_data_with_metadata(data_dir):
    """Load test data and metadata for backtesting."""
    test_dir = Path(data_dir) / "test"

    dataset_file = test_dir / "dataset.npz"
    if not dataset_file.exists():
        raise FileNotFoundError(f"Dataset file not found: {dataset_file}")

    data = np.load(dataset_file)
    X = data["X"]
    y = data["y"]

    metadata_file = test_dir / "metadata.pkl"
    if not metadata_file.exists():
        raise FileNotFoundError(f"Metadata file not found: {metadata_file}")

    with open(metadata_file, "rb") as f:
        metadata = pickle.load(f)

    logger.info("Loaded test data: %d sequences", len(X))
    return X, y, metadata


def load_labeled_data(labeled_dir):
    """Load labeled CSV files for backtesting."""
    labeled_path = Path(labeled_dir) / "test"
    csv_files = list(labeled_path.glob("*.csv"))
    csv_files = [f for f in csv_files if not f.stem.startswith("_")]

    ticker_data = {}
    for csv_file in csv_files:
        ticker = csv_file.stem
        df = pd.read_csv(csv_file)
        df["DateTime"] = pd.to_datetime(df["DateTime"])
        df = df.sort_values("DateTime").reset_index(drop=True)
        ticker_data[ticker] = df

    logger.info("Loaded labeled data for %d tickers", len(ticker_data))
    return ticker_data


def backtest_intraday(predictions, metadata, ticker_data, trading_cost=0.0005):
    """Intraday backtest with one position at a time and no overnight holding."""
    logger.info("%s", "=" * 80)
    logger.info("BACKTESTING")
    logger.info("%s", "=" * 80)
    logger.info("Trading cost: %.2f%% round-trip", trading_cost * 100)

    trades = []
    in_position = False
    current_ticker = None
    entry_price = None
    entry_time = None
    entry_date = None

    price_lookup = {}
    for ticker, df in ticker_data.items():
        lookup_df = df[["DateTime", "Close", "Date"]].drop_duplicates(subset=["DateTime"], keep="last")
        price_lookup[ticker] = lookup_df.set_index("DateTime")

    for pred, meta in tqdm(zip(predictions, metadata), total=len(predictions), desc="Backtesting", unit="step"):
        timestamp = pd.Timestamp(meta["timestamp"])
        ticker = meta["ticker"]

        if ticker not in price_lookup:
            continue

        # One open position at a time; ignore signals from other tickers until exited.
        if in_position and ticker != current_ticker:
            continue

        ticker_lookup = price_lookup[ticker]
        if timestamp not in ticker_lookup.index:
            continue

        current_row = ticker_lookup.loc[timestamp]
        if isinstance(current_row, pd.DataFrame):
            current_row = current_row.iloc[0]

        current_price = float(current_row["Close"])
        current_date = current_row["Date"]
        current_time = timestamp.time()
        market_close = time(15, 55)

        if in_position and (current_date != entry_date or current_time >= market_close):
            exit_price = current_price
            exit_time = timestamp
            price_return = (exit_price - entry_price) / entry_price
            net_return = price_return - trading_cost

            trades.append({
                "ticker": current_ticker,
                "entry_time": entry_time,
                "exit_time": exit_time,
                "entry_price": entry_price,
                "exit_price": exit_price,
                "price_return": price_return,
                "trading_cost": trading_cost,
                "net_return": net_return,
                "reason": "day_end",
            })

            in_position = False
            current_ticker = None
            entry_price = None
            entry_time = None
            entry_date = None
            continue

        if not in_position:
            if pred == 2:
                in_position = True
                current_ticker = ticker
                entry_price = current_price
                entry_time = timestamp
                entry_date = current_date
        elif pred == 0:
            exit_price = current_price
            exit_time = timestamp
            price_return = (exit_price - entry_price) / entry_price
            net_return = price_return - trading_cost

            trades.append({
                "ticker": current_ticker,
                "entry_time": entry_time,
                "exit_time": exit_time,
                "entry_price": entry_price,
                "exit_price": exit_price,
                "price_return": price_return,
                "trading_cost": trading_cost,
                "net_return": net_return,
                "reason": "sell_signal",
            })

            in_position = False
            current_ticker = None
            entry_price = None
            entry_time = None
            entry_date = None

    logger.info("Total trades: %d", len(trades))

    if trades:
        trade_df = pd.DataFrame(trades)
        total_return = trade_df["net_return"].sum()
        avg_return = trade_df["net_return"].mean()
        win_rate = (trade_df["net_return"] > 0).sum() / len(trade_df)

        logger.info("Total return: %.2f%%", total_return * 100)
        logger.info("Average return per trade: %.4f%%", avg_return * 100)
        logger.info("Win rate: %.2f%%", win_rate * 100)
        logger.info("Number of winning trades: %d", (trade_df["net_return"] > 0).sum())
        logger.info("Number of losing trades: %d", (trade_df["net_return"] < 0).sum())

    logger.info("%s", "=" * 80)
    return trades


def save_trade_log(trades, output_dir):
    """Save trade log to CSV."""
    report_dir = Path(output_dir) / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    if not trades:
        logger.warning("No trades to save, creating empty trade log")
        trade_df = pd.DataFrame(
            columns=[
                "ticker",
                "entry_time",
                "exit_time",
                "entry_price",
                "exit_price",
                "price_return",
                "trading_cost",
                "net_return",
                "reason",
                "cumulative_return",
            ]
        )
    else:
        trade_df = pd.DataFrame(trades)
        trade_df["cumulative_return"] = (1 + trade_df["net_return"]).cumprod() - 1

    trade_log_file = report_dir / "trade_log.csv"
    trade_df.to_csv(trade_log_file, index=False)
    logger.info("Saved trade log to %s", trade_log_file)
>>>>>>> 358e3a8db3390303f8fc05b143ddc3c80a21c015

    return trade_df


<<<<<<< HEAD
def save_equity_curve(trade_df: pd.DataFrame, out_file: Path):
    plt.figure(figsize=(12, 6))
    if trade_df.empty:
        plt.plot([0], [0])
        plt.text(0, 0, "No trades")
    else:
        plt.plot(np.arange(len(trade_df)), trade_df["cumulative_return"] * 100.0, linewidth=2)
    plt.axhline(0, linestyle="--", alpha=0.6)
    plt.title("Equity Curve")
=======
def plot_equity_curve(trade_df, output_dir):
    """Plot equity curve."""
    plt.figure(figsize=(12, 6))

    if trade_df is None or trade_df.empty:
        # Always output an equity curve file, even when there are no trades.
        plt.plot([0], [0], linewidth=2)
        plt.text(0, 0, "No trades generated", fontsize=11, ha="left", va="bottom")
    else:
        plt.plot(trade_df.index, trade_df["cumulative_return"] * 100, linewidth=2)

    plt.axhline(y=0, color="r", linestyle="--", alpha=0.5)

    plt.title("Equity Curve", fontsize=14, fontweight="bold")
>>>>>>> 358e3a8db3390303f8fc05b143ddc3c80a21c015
    plt.xlabel("Trade Number")
    plt.ylabel("Cumulative Return (%)")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
<<<<<<< HEAD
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
=======

    report_dir = Path(output_dir) / "reports"
    plot_file = report_dir / "equity_curve.png"
    plt.savefig(plot_file, dpi=300, bbox_inches="tight")
    plt.close()

    logger.info("Saved equity curve to %s", plot_file)


def plot_sample_predictions(predictions, metadata, ticker_data, output_dir, num_samples=3):
    """Plot sample price charts with buy/sell prediction markers."""
    logger.info("Generating %d sample prediction charts...", num_samples)

    report_dir = Path(output_dir) / "reports"
    tickers = list({m["ticker"] for m in metadata})
    sample_tickers = tickers[:num_samples]

    for ticker in tqdm(sample_tickers, desc="Sample charts", unit="ticker"):
        if ticker not in ticker_data:
            continue

        df = ticker_data[ticker]
        ticker_indices = [i for i, m in enumerate(metadata) if m["ticker"] == ticker]
        ticker_preds = [predictions[i] for i in ticker_indices]
        ticker_times = [metadata[i]["timestamp"] for i in ticker_indices]

        plt.figure(figsize=(14, 7))
        plt.plot(df["DateTime"], df["Close"], linewidth=1, alpha=0.7, label="Close Price")

        for time_stamp, pred in zip(ticker_times, ticker_preds):
            price_row = df[df["DateTime"] == time_stamp]
            if price_row.empty:
                continue

            price = price_row.iloc[0]["Close"]
            if pred == 2:
                plt.scatter(time_stamp, price, color="green", marker="^", s=50, alpha=0.6)
            elif pred == 0:
                plt.scatter(time_stamp, price, color="red", marker="v", s=50, alpha=0.6)

        plt.title(f"{ticker} - Price with Predictions", fontsize=14, fontweight="bold")
        plt.xlabel("Date")
        plt.ylabel("Price ($)")
        plt.legend(["Close Price", "BUY Signal", "SELL Signal"])
        plt.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()

        plot_file = report_dir / f"{ticker}_predictions.png"
        plt.savefig(plot_file, dpi=300, bbox_inches="tight")
        plt.close()

        logger.info("Saved %s prediction chart", ticker)


def main(cli_args):
    """Main evaluation pipeline."""
    logger.info("%s", "=" * 80)
    logger.info("SCRIPT 5: LIGHTGBM EVALUATION AND BACKTESTING")
    logger.info("%s", "=" * 80)

    model, model_metadata = load_model(cli_args.model_dir)
    prediction_threshold = float(model_metadata.get("prediction_threshold", cli_args.prediction_threshold))
    logger.info("Using BUY/SELL prediction threshold: %.2f", prediction_threshold)

    logger.info("Loading test data...")
    X_test, y_test, metadata = load_test_data_with_metadata(cli_args.data_dir)
    X_test_flat = flatten_features(X_test)

    logger.info("Evaluating model...")
    y_true, y_pred = evaluate_model(model, X_test_flat, y_test, prediction_threshold)

    generate_classification_report(y_true, y_pred, cli_args.output_dir)

    logger.info("Loading labeled data for backtesting...")
    ticker_data = load_labeled_data(cli_args.labeled_dir)

    trades = backtest_intraday(y_pred, metadata, ticker_data, cli_args.trading_cost)
    trade_df = save_trade_log(trades, cli_args.output_dir)

    plot_equity_curve(trade_df, cli_args.output_dir)

    plot_sample_predictions(y_pred, metadata, ticker_data, cli_args.output_dir, cli_args.num_samples)

    if model_metadata:
        logger.info("Training device from metadata: %s", model_metadata.get("device_type", "unknown"))

    logger.info("%s", "=" * 80)
    logger.info("EVALUATION COMPLETE")
    logger.info("%s", "=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LightGBM Evaluation and Backtesting")

    # Data
    parser.add_argument("--data_dir", type=str, default="datasets", help="Dataset directory")
    parser.add_argument("--labeled_dir", type=str, default="labeled", help="Labeled data directory")
    parser.add_argument("--model_dir", type=str, default=".", help="Model directory")
    parser.add_argument("--output_dir", type=str, default=".", help="Output directory")

    # Evaluation
    parser.add_argument("--batch_size", type=int, default=256, help=argparse.SUPPRESS)
    parser.add_argument(
        "--trading_cost",
        type=float,
        default=0.0005,
        help="Round-trip trading cost (0.0005 = 0.05%%)",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=3,
        help="Number of sample charts to generate",
    )
    parser.add_argument(
        "--prediction_threshold",
        type=float,
        default=0.40,
        help="Fallback BUY/SELL probability threshold when metadata is missing",
    )

    # Backward-compatible legacy args (ignored)
    parser.add_argument("--hidden_size", type=int, default=64, help=argparse.SUPPRESS)
    parser.add_argument("--num_layers", type=int, default=2, help=argparse.SUPPRESS)
    parser.add_argument("--dropout", type=float, default=0.3, help=argparse.SUPPRESS)

    args = parser.parse_args()
    main(args)
>>>>>>> 358e3a8db3390303f8fc05b143ddc3c80a21c015
