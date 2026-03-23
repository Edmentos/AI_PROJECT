"""
script4_train_lstm.py

<<<<<<< HEAD
Improved LightGBM training:
- trains LightGBM on flattened sequence features
- handles class imbalance
- tunes thresholds using validation PnL, not just F1
- adds progress logging so it does not look frozen
- uses a smaller default threshold grid for speed
- saves model and economically useful thresholds
=======
LightGBM Model Training:
- GPU training (when LightGBM GPU backend is available)
- Class imbalance handling
- Early stopping
- Save best model and training report
>>>>>>> 358e3a8db3390303f8fc05b143ddc3c80a21c015
"""

import argparse
import json
import logging
<<<<<<< HEAD
import pickle
=======
>>>>>>> 358e3a8db3390303f8fc05b143ddc3c80a21c015
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
<<<<<<< HEAD
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
=======
from lightgbm.basic import LightGBMError
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
>>>>>>> 358e3a8db3390303f8fc05b143ddc3c80a21c015
)
logger = logging.getLogger(__name__)


<<<<<<< HEAD
def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Improved LightGBM trainer")
    parser.add_argument("--data_dir", type=str, default="datasets")
    parser.add_argument("--labeled_dir", type=str, default="labeled")
    parser.add_argument("--output_dir", type=str, default="output")

    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--learning_rate", type=float, default=0.03)
    parser.add_argument("--num_leaves", type=int, default=127)
    parser.add_argument("--max_depth", type=int, default=-1)
    parser.add_argument("--min_data_in_leaf", type=int, default=100)
    parser.add_argument("--feature_fraction", type=float, default=0.85)
    parser.add_argument("--bagging_fraction", type=float, default=0.85)
    parser.add_argument("--bagging_freq", type=int, default=1)
    parser.add_argument("--lambda_l1", type=float, default=0.0)
    parser.add_argument("--lambda_l2", type=float, default=2.0)
    parser.add_argument("--max_bin", type=int, default=63)
    parser.add_argument("--num_threads", type=int, default=0)
    parser.add_argument("--patience", type=int, default=40)

    parser.add_argument("--device_type", type=str, default="gpu", choices=["gpu", "cpu"])
    parser.add_argument("--gpu_platform_id", type=int, default=0)
    parser.add_argument("--gpu_device_id", type=int, default=0)
    parser.add_argument("--allow_cpu_fallback", action="store_true")

    parser.add_argument("--max_class_weight", type=float, default=6.0)
    parser.add_argument("--trading_cost", type=float, default=0.0005)
    parser.add_argument("--max_holding_bars", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument(
        "--long_thresholds",
        type=str,
        default="0.50,0.60",
        help="Comma-separated long threshold grid, e.g. 0.45,0.50,0.55"
    )
    parser.add_argument(
        "--short_thresholds",
        type=str,
        default="0.50,0.60",
        help="Comma-separated short threshold grid, e.g. 0.45,0.50,0.55"
    )
    parser.add_argument(
        "--gap_thresholds",
        type=str,
        default="0.03,0.07",
        help="Comma-separated probability gap grid, e.g. 0.00,0.03,0.05"
    )
    return parser.parse_args()


def parse_float_grid(grid_text: str) -> list[float]:
    """Parse comma-separated float grid values."""
    return [float(item.strip()) for item in grid_text.split(",") if item.strip()]


def load_npz(split_dir: Path):
    """Load dataset arrays and metadata for one split."""
    data = np.load(split_dir / "dataset.npz", allow_pickle=False)
    features = data["X"]
    labels = data["y"]
    with open(split_dir / "metadata.pkl", "rb") as file_obj:
        metadata = pickle.load(file_obj)
    return features, labels, metadata


def flatten_features(features: np.ndarray) -> np.ndarray:
    """Flatten sequence features for LightGBM tabular input."""
    return features.reshape(features.shape[0], -1).astype(np.float32, copy=False)


def compute_weights(labels: np.ndarray, max_class_weight: float):
    """Compute capped balanced class weights."""
    classes = np.array([0, 1, 2], dtype=np.int32)
    class_weights = compute_class_weight(class_weight="balanced", classes=classes, y=labels)
    class_weights = np.minimum(class_weights, max_class_weight)
    weight_map = {int(cls): float(weight) for cls, weight in zip(classes, class_weights)}
    sample_weights = np.array([weight_map[int(value)] for value in labels], dtype=np.float32)
    return sample_weights, weight_map


def train_model(
    train_features: np.ndarray,
    train_labels: np.ndarray,
    val_features: np.ndarray,
    val_labels: np.ndarray,
    train_weights: np.ndarray,
    args,
):
    """Train LightGBM model, trying GPU first if requested."""
    train_set = lgb.Dataset(train_features, label=train_labels, weight=train_weights)
    val_set = lgb.Dataset(val_features, label=val_labels)

=======
def setup_environment(cli_args):
    """Log environment and seed information."""
    logger.info("\\n%s", "=" * 80)
    logger.info("LIGHTGBM TRAINING SETUP")
    logger.info("%s", "=" * 80)
    logger.info("LightGBM version: %s", lgb.__version__)
    logger.info("Requested device: %s", "gpu")

    if cli_args.seed is not None:
        np.random.seed(cli_args.seed)
        logger.info("Random seed: %d", cli_args.seed)

    if cli_args.allow_cpu_fallback:
        logger.info("CPU fallback: ENABLED")
    else:
        logger.info("CPU fallback: DISABLED (GPU is required)")

    logger.info("%s\\n", "=" * 80)


def load_dataset(data_dir, split_name):
    """Load dataset from npz file."""
    dataset_file = Path(data_dir) / split_name / "dataset.npz"

    if not dataset_file.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_file}")

    data = np.load(dataset_file)
    X = data["X"]
    y = data["y"]

    logger.info("Loaded %s: X shape=%s, y shape=%s", split_name, X.shape, y.shape)

    return X, y


def flatten_features(X):
    """Convert sequence input to 2D tabular features for LightGBM."""
    if X.ndim == 3 and X.shape[-1] == 1:
        X_flat = X[:, :, 0]
    else:
        X_flat = X.reshape(X.shape[0], -1)

    return X_flat.astype(np.float32, copy=False)


def compute_sample_weights(y, max_class_weight):
    """Compute balanced sample weights from class imbalance."""
    classes = np.array([0, 1, 2], dtype=np.int64)
    class_weights = compute_class_weight(class_weight="balanced", classes=classes, y=y)
    class_weights = np.minimum(class_weights, max_class_weight)
    class_weight_map = {int(cls): float(w) for cls, w in zip(classes, class_weights)}

    logger.info("Class weights:")
    logger.info("  SELL (0): %.4f", class_weight_map[0])
    logger.info("  HOLD (1): %.4f", class_weight_map[1])
    logger.info("  BUY (2): %.4f", class_weight_map[2])

    sample_weights = np.array([class_weight_map[int(label)] for label in y], dtype=np.float32)
    return sample_weights, class_weight_map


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


def tune_prediction_threshold(model, X_val, y_val, threshold_grid):
    """Tune BUY/SELL confidence threshold on validation set to improve class balance."""
    val_probs = model.predict(X_val, num_iteration=model.best_iteration)

    best_threshold = threshold_grid[0]
    best_score = -1.0

    for threshold in threshold_grid:
        preds = predict_with_threshold(val_probs, threshold)
        score = f1_score(y_val, preds, average="macro")
        if score > best_score:
            best_score = score
            best_threshold = threshold

    logger.info("Best prediction threshold (val macro F1): %.2f (score=%.4f)", best_threshold, best_score)

    return best_threshold, best_score


def build_lgb_params(cli_args, device_type):
    """Build LightGBM parameter dictionary."""
>>>>>>> 358e3a8db3390303f8fc05b143ddc3c80a21c015
    params = {
        "objective": "multiclass",
        "num_class": 3,
        "metric": ["multi_logloss", "multi_error"],
<<<<<<< HEAD
        "learning_rate": args.learning_rate,
        "num_leaves": args.num_leaves,
        "max_depth": args.max_depth,
        "min_data_in_leaf": args.min_data_in_leaf,
        "feature_fraction": args.feature_fraction,
        "bagging_fraction": args.bagging_fraction,
        "bagging_freq": args.bagging_freq,
        "lambda_l1": args.lambda_l1,
        "lambda_l2": args.lambda_l2,
        "max_bin": args.max_bin,
        "verbosity": -1,
        "seed": args.seed,
        "num_threads": args.num_threads,
        "device_type": args.device_type,
    }

    if args.device_type == "gpu":
        params["gpu_platform_id"] = args.gpu_platform_id
        params["gpu_device_id"] = args.gpu_device_id

    start_time = time.time()

    try:
        logger.info("Training LightGBM with device_type=%s", args.device_type)
        model = lgb.train(
            params,
            train_set,
            num_boost_round=args.epochs,
            valid_sets=[train_set, val_set],
            valid_names=["train", "val"],
            callbacks=[
                lgb.early_stopping(args.patience),
                lgb.log_evaluation(25),
            ],
        )
        used_device = args.device_type
    except Exception as exc:
        if args.device_type == "gpu" and args.allow_cpu_fallback:
            logger.warning("GPU training failed: %s", exc)
            logger.warning("Falling back to CPU")

            params["device_type"] = "cpu"
            params.pop("gpu_platform_id", None)
            params.pop("gpu_device_id", None)

            model = lgb.train(
                params,
                train_set,
                num_boost_round=args.epochs,
                valid_sets=[train_set, val_set],
                valid_names=["train", "val"],
                callbacks=[
                    lgb.early_stopping(args.patience),
                    lgb.log_evaluation(25),
                ],
            )
            used_device = "cpu"
        else:
            raise

    training_seconds = time.time() - start_time
    return model, used_device, training_seconds


def probs_to_signal(
    probabilities: np.ndarray,
    long_threshold: float,
    short_threshold: float,
    min_gap: float,
) -> np.ndarray:
    """Convert class probabilities into SELL/HOLD/BUY signals."""
    sell_prob = probabilities[:, 0]
    hold_prob = probabilities[:, 1]
    buy_prob = probabilities[:, 2]

    signal = np.ones(len(probabilities), dtype=np.int32)

    long_mask = (buy_prob >= long_threshold) & (
        (buy_prob - np.maximum(sell_prob, hold_prob)) >= min_gap
    )
    short_mask = (sell_prob >= short_threshold) & (
        (sell_prob - np.maximum(buy_prob, hold_prob)) >= min_gap
    )

    signal[long_mask] = 2
    signal[short_mask] = 0
    return signal


def load_labeled_split(labeled_dir: Path, split_name: str):
    """Load labeled CSVs for a given split into a ticker->DataFrame mapping."""
    output = {}
    split_path = labeled_dir / split_name

    for csv_file in split_path.glob("*.csv"):
        if csv_file.name.startswith("_"):
            continue

        data_frame = pd.read_csv(csv_file)
        data_frame["DateTime"] = pd.to_datetime(data_frame["DateTime"])
        output[csv_file.stem] = data_frame.sort_values("DateTime").reset_index(drop=True)

    return output


def build_price_lookup(ticker_data: dict[str, pd.DataFrame]):
    """Build a fast DateTime lookup per ticker."""
    lookup = {}
    for ticker, data_frame in ticker_data.items():
        use = data_frame[["DateTime", "TradeDate", "Close", "TrailingVol"]].copy()
        use["DateTime"] = pd.to_datetime(use["DateTime"])
        lookup[ticker] = use.set_index("DateTime")
    return lookup


def backtest_from_probs(
    probabilities: np.ndarray,
    metadata,
    ticker_data: dict[str, pd.DataFrame],
    trading_cost: float,
    max_holding_bars: int,
    long_threshold: float,
    short_threshold: float,
    min_gap: float,
):
    """
    Validation backtest used to choose thresholds.
    Supports long and short entries.
    """
    price_lookup = build_price_lookup(ticker_data)

    events = []
    for probs, meta in zip(probabilities, metadata):
        events.append(
            {
                "timestamp": pd.Timestamp(meta["timestamp"]),
                "ticker": str(meta["ticker"]),
                "sell_p": float(probs[0]),
                "hold_p": float(probs[1]),
                "buy_p": float(probs[2]),
            }
        )
    events.sort(key=lambda item: item["timestamp"])

    trades = []
    position = None

    for event in events:
        timestamp = event["timestamp"]
        ticker = event["ticker"]

        if ticker not in price_lookup:
            continue
        if timestamp not in price_lookup[ticker].index:
            continue

        row = price_lookup[ticker].loc[timestamp]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]

        price = float(row["Close"])
        trade_date = row["TradeDate"]
        vol = float(row["TrailingVol"]) if pd.notna(row["TrailingVol"]) else np.nan

        signal = probs_to_signal(
            np.array([[event["sell_p"], event["hold_p"], event["buy_p"]]], dtype=np.float32),
            long_threshold=long_threshold,
            short_threshold=short_threshold,
            min_gap=min_gap,
        )[0]

        if position is None:
            if signal in (0, 2) and np.isfinite(vol) and vol > 0:
                side = "long" if signal == 2 else "short"
                position = {
                    "ticker": ticker,
                    "side": side,
                    "entry_time": timestamp,
                    "entry_date": trade_date,
                    "entry_price": price,
                    "entry_vol": vol,
                    "bars_held": 0,
                }
            continue

        if ticker != position["ticker"]:
            continue

        position["bars_held"] += 1
        entry_price = position["entry_price"]
        entry_vol = max(position["entry_vol"], 1e-6)

        log_return = np.log(price / entry_price)
        tp_return = 1.8 * entry_vol
        sl_return = 1.2 * entry_vol

        exit_reason = None

        if position["side"] == "long":
            if log_return >= tp_return:
                exit_reason = "tp_long"
            elif log_return <= -sl_return:
                exit_reason = "sl_long"
            elif signal == 0:
                exit_reason = "flip_to_short"
        else:
            short_log_return = -log_return
            if short_log_return >= tp_return:
                exit_reason = "tp_short"
            elif short_log_return <= -sl_return:
                exit_reason = "sl_short"
            elif signal == 2:
                exit_reason = "flip_to_long"

        if timestamp.date() != pd.Timestamp(position["entry_date"]).date():
            exit_reason = "day_boundary"
        elif position["bars_held"] >= max_holding_bars:
            exit_reason = exit_reason or "max_hold"
        elif timestamp.time().hour == 15 and timestamp.time().minute >= 55:
            exit_reason = exit_reason or "day_end"

        if exit_reason is None:
            continue

        if position["side"] == "long":
            gross_return = (price - entry_price) / entry_price
        else:
            gross_return = (entry_price - price) / entry_price

        net_return = gross_return - trading_cost
        trades.append(net_return)
        position = None

    if not trades:
        return {
            "total_return": -1.0,
            "num_trades": 0,
            "avg_return": 0.0,
            "win_rate": 0.0,
        }

    trade_array = np.array(trades, dtype=np.float64)
    return {
        "total_return": float(trade_array.sum()),
        "num_trades": int(len(trade_array)),
        "avg_return": float(trade_array.mean()),
        "win_rate": float((trade_array > 0).mean()),
    }


def tune_thresholds(
    model,
    val_features: np.ndarray,
    val_labels: np.ndarray,
    val_meta,
    ticker_data: dict[str, pd.DataFrame],
    args,
):
    """Tune thresholds using validation PnL first and macro F1 second."""
    probabilities = model.predict(val_features, num_iteration=model.best_iteration)

    long_grid = parse_float_grid(args.long_thresholds)
    short_grid = parse_float_grid(args.short_thresholds)
    gap_grid = parse_float_grid(args.gap_thresholds)

    best_record = None
    total_combinations = len(long_grid) * len(short_grid) * len(gap_grid)
    combination_index = 0

    logger.info("Starting threshold tuning on %d combinations...", total_combinations)

    for long_thr in long_grid:
        for short_thr in short_grid:
            for gap in gap_grid:
                combination_index += 1
                logger.info(
                    "Threshold tuning %d/%d | long=%.2f short=%.2f gap=%.2f",
                    combination_index,
                    total_combinations,
                    long_thr,
                    short_thr,
                    gap,
                )

                predictions = probs_to_signal(probabilities, long_thr, short_thr, gap)
                macro_f1 = f1_score(val_labels, predictions, average="macro")

                backtest_stats = backtest_from_probs(
                    probabilities=probabilities,
                    metadata=val_meta,
                    ticker_data=ticker_data,
                    trading_cost=args.trading_cost,
                    max_holding_bars=args.max_holding_bars,
                    long_threshold=long_thr,
                    short_threshold=short_thr,
                    min_gap=gap,
                )

                score = backtest_stats["total_return"]
                if backtest_stats["num_trades"] < 50:
                    score -= 0.25
                score += 0.05 * macro_f1

                record = {
                    "long_threshold": float(long_thr),
                    "short_threshold": float(short_thr),
                    "min_gap": float(gap),
                    "macro_f1": float(macro_f1),
                    "total_return": float(backtest_stats["total_return"]),
                    "num_trades": int(backtest_stats["num_trades"]),
                    "avg_return": float(backtest_stats["avg_return"]),
                    "win_rate": float(backtest_stats["win_rate"]),
                    "score": float(score),
                }

                if best_record is None:
                    best_record = record
                    logger.info("Initial best: %s", best_record)
                elif record["score"] > best_record["score"]:
                    best_record = record
                    logger.info("New best: %s", best_record)

    if best_record is None:
        raise RuntimeError("Threshold tuning failed: no valid threshold combination found.")

    logger.info("Best validation threshold set: %s", best_record)
    return best_record


def save_outputs(
    model,
    used_device: str,
    training_seconds: float,
    class_weight_map: dict,
    threshold_info: dict,
    args,
    feature_count: int,
):
    """Save trained model, metadata, and training metrics."""
    output_dir = Path(args.output_dir)
=======
        "learning_rate": cli_args.learning_rate,
        "num_leaves": cli_args.num_leaves,
        "max_depth": cli_args.max_depth,
        "min_data_in_leaf": cli_args.min_data_in_leaf,
        "feature_fraction": cli_args.feature_fraction,
        "bagging_fraction": cli_args.bagging_fraction,
        "bagging_freq": cli_args.bagging_freq,
        "lambda_l1": cli_args.lambda_l1,
        "lambda_l2": cli_args.lambda_l2,
        "verbosity": -1,
        "seed": cli_args.seed,
        "deterministic": bool(cli_args.deterministic),
        "num_threads": cli_args.num_threads,
        "device_type": device_type,
        "max_bin": cli_args.max_bin,
    }

    if device_type == "gpu":
        params["gpu_use_dp"] = False

    return params


def train_lightgbm(X_train, y_train, X_val, y_val, train_weights, cli_args):
    """Train LightGBM model with GPU, optionally falling back to CPU."""
    train_set = lgb.Dataset(X_train, label=y_train, weight=train_weights, free_raw_data=False)
    val_set = lgb.Dataset(X_val, label=y_val, free_raw_data=False)

    evals_result = {}
    callbacks = [
        lgb.early_stopping(stopping_rounds=cli_args.patience, verbose=True),
        lgb.log_evaluation(period=cli_args.log_every),
        lgb.record_evaluation(evals_result),
    ]

    def _run_train(device_type):
        params = build_lgb_params(cli_args, device_type)
        logger.info("Training LightGBM with device_type=%s", device_type)
        model = lgb.train(
            params=params,
            train_set=train_set,
            num_boost_round=cli_args.epochs,
            valid_sets=[train_set, val_set],
            valid_names=["train", "val"],
            callbacks=callbacks,
        )
        return model

    start = time.time()

    try:
        model = _run_train("gpu")
        used_device = "gpu"
    except LightGBMError as exc:
        if not cli_args.allow_cpu_fallback:
            raise RuntimeError(
                "LightGBM GPU training failed. Install/build LightGBM with GPU support "
                "or rerun with --allow_cpu_fallback."
            ) from exc

        logger.warning("GPU training failed, falling back to CPU. Reason: %s", exc)
        evals_result = {}
        callbacks = [
            lgb.early_stopping(stopping_rounds=cli_args.patience, verbose=True),
            lgb.log_evaluation(period=cli_args.log_every),
            lgb.record_evaluation(evals_result),
        ]
        params = build_lgb_params(cli_args, "cpu")
        model = lgb.train(
            params=params,
            train_set=train_set,
            num_boost_round=cli_args.epochs,
            valid_sets=[train_set, val_set],
            valid_names=["train", "val"],
            callbacks=callbacks,
        )
        used_device = "cpu"

    elapsed = time.time() - start
    logger.info("Training time: %.2f seconds", elapsed)
    logger.info("Best iteration: %d", model.best_iteration)
    logger.info("Best score: %s", model.best_score)

    history = {
        "evals_result": evals_result,
        "best_iteration": int(model.best_iteration),
        "best_score": model.best_score,
        "training_time_seconds": float(elapsed),
    }

    return model, history, used_device


def save_model_and_reports(
    model,
    history,
    class_weight_map,
    used_device,
    cli_args,
    feature_count,
    prediction_threshold,
    threshold_score,
):
    """Save model, metadata, and training report."""
    output_dir = Path(cli_args.output_dir)
>>>>>>> 358e3a8db3390303f8fc05b143ddc3c80a21c015
    models_dir = output_dir / "models"
    reports_dir = output_dir / "reports"
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

<<<<<<< HEAD
    model.save_model(str(models_dir / "best_model.txt"), num_iteration=model.best_iteration)
=======
    model_path = models_dir / "best_model.txt"
    model.save_model(str(model_path), num_iteration=model.best_iteration)
    logger.info("Saved model to %s", model_path)
>>>>>>> 358e3a8db3390303f8fc05b143ddc3c80a21c015

    metadata = {
        "model_type": "lightgbm",
        "device_type": used_device,
        "feature_count": int(feature_count),
<<<<<<< HEAD
        "best_iteration": int(model.best_iteration),
        "class_weight_map": class_weight_map,
        "long_threshold": float(threshold_info["long_threshold"]),
        "short_threshold": float(threshold_info["short_threshold"]),
        "min_gap": float(threshold_info["min_gap"]),
        "validation_total_return": float(threshold_info["total_return"]),
        "validation_num_trades": int(threshold_info["num_trades"]),
        "validation_avg_return": float(threshold_info["avg_return"]),
        "validation_win_rate": float(threshold_info["win_rate"]),
        "validation_macro_f1": float(threshold_info["macro_f1"]),
        "training_time_seconds": float(training_seconds),
        "seed": int(args.seed),
    }

    with open(models_dir / "model_metadata.json", "w", encoding="utf-8") as file_obj:
        json.dump(metadata, file_obj, indent=2)

    with open(reports_dir / "training_metrics.txt", "w", encoding="utf-8") as file_obj:
        file_obj.write("LIGHTGBM TRAINING REPORT\n")
        file_obj.write("=" * 60 + "\n")
        file_obj.write(f"Device used: {used_device}\n")
        file_obj.write(f"Best iteration: {model.best_iteration}\n")
        file_obj.write(f"Training time: {training_seconds:.2f} seconds\n")
        file_obj.write(f"Long threshold: {threshold_info['long_threshold']:.2f}\n")
        file_obj.write(f"Short threshold: {threshold_info['short_threshold']:.2f}\n")
        file_obj.write(f"Min probability gap: {threshold_info['min_gap']:.2f}\n")
        file_obj.write(f"Validation macro F1: {threshold_info['macro_f1']:.6f}\n")
        file_obj.write(f"Validation total return: {threshold_info['total_return']:.6f}\n")
        file_obj.write(f"Validation trades: {threshold_info['num_trades']}\n")
        file_obj.write(f"Validation avg return: {threshold_info['avg_return']:.6f}\n")
        file_obj.write(f"Validation win rate: {threshold_info['win_rate']:.6f}\n")

    logger.info("Saved model and training outputs to %s", output_dir)


def main(args):
    """Run full LightGBM training pipeline."""
    np.random.seed(args.seed)

    logger.info("Loading train and validation datasets...")
    train_features, train_labels, _ = load_npz(Path(args.data_dir) / "train")
    val_features, val_labels, val_meta = load_npz(Path(args.data_dir) / "val")

    train_features = flatten_features(train_features)
    val_features = flatten_features(val_features)
    train_labels = train_labels.astype(np.int32, copy=False)
    val_labels = val_labels.astype(np.int32, copy=False)

    logger.info("Train shape: %s", train_features.shape)
    logger.info("Val shape: %s", val_features.shape)

    train_weights, class_weight_map = compute_weights(train_labels, args.max_class_weight)

    model, used_device, training_seconds = train_model(
        train_features=train_features,
        train_labels=train_labels,
        val_features=val_features,
        val_labels=val_labels,
        train_weights=train_weights,
        args=args,
    )

    logger.info("Loading labeled validation data for threshold tuning...")
    val_ticker_data = load_labeled_split(Path(args.labeled_dir), "val")

    threshold_info = tune_thresholds(
        model=model,
        val_features=val_features,
        val_labels=val_labels,
        val_meta=val_meta,
        ticker_data=val_ticker_data,
        args=args,
    )

    save_outputs(
        model=model,
        used_device=used_device,
        training_seconds=training_seconds,
        class_weight_map=class_weight_map,
        threshold_info=threshold_info,
        args=args,
        feature_count=train_features.shape[1],
    )

    logger.info("Done")


if __name__ == "__main__":
    main(parse_args())
=======
        "best_iteration": int(history["best_iteration"]),
        "class_weight_map": class_weight_map,
        "prediction_threshold": float(prediction_threshold),
        "prediction_threshold_val_macro_f1": float(threshold_score),
        "seed": cli_args.seed,
    }

    metadata_path = models_dir / "model_metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    logger.info("Saved metadata to %s", metadata_path)

    metrics_path = reports_dir / "training_metrics.txt"
    with open(metrics_path, "w", encoding="utf-8") as f:
        f.write("LIGHTGBM TRAINING REPORT\n")
        f.write("=" * 60 + "\n")
        f.write(f"Device used: {used_device}\n")
        f.write(f"Best iteration: {history['best_iteration']}\n")
        f.write(f"Training time: {history['training_time_seconds']:.2f} seconds\n")
        f.write(f"Prediction threshold: {prediction_threshold:.2f}\n")
        f.write(f"Threshold val macro F1: {threshold_score:.6f}\n")
        if "val" in history["evals_result"]:
            val_logloss = history["evals_result"]["val"].get("multi_logloss", [])
            val_error = history["evals_result"]["val"].get("multi_error", [])
            if val_logloss:
                f.write(f"Best val multi_logloss: {min(val_logloss):.6f}\n")
            if val_error:
                f.write(f"Best val multi_error: {min(val_error):.6f}\n")

    logger.info("Saved training report to %s", metrics_path)


def main(cli_args):
    """Main training pipeline."""
    logger.info("%s", "=" * 80)
    logger.info("SCRIPT 4: LIGHTGBM TRAINING")
    logger.info("%s", "=" * 80)

    setup_environment(cli_args)

    logger.info("Loading datasets...")
    X_train, y_train = load_dataset(cli_args.data_dir, "train")
    X_val, y_val = load_dataset(cli_args.data_dir, "val")

    X_train_flat = flatten_features(X_train)
    X_val_flat = flatten_features(X_val)
    y_train = y_train.astype(np.int32, copy=False)
    y_val = y_val.astype(np.int32, copy=False)

    logger.info("Flattened train shape: %s", X_train_flat.shape)
    logger.info("Flattened val shape: %s", X_val_flat.shape)

    train_weights, class_weight_map = compute_sample_weights(y_train, cli_args.max_class_weight)

    model, history, used_device = train_lightgbm(
        X_train_flat,
        y_train,
        X_val_flat,
        y_val,
        train_weights,
        cli_args,
    )

    threshold_grid = np.arange(cli_args.threshold_min, cli_args.threshold_max + 0.001, cli_args.threshold_step)
    prediction_threshold, threshold_score = tune_prediction_threshold(model, X_val_flat, y_val, threshold_grid)

    save_model_and_reports(
        model=model,
        history=history,
        class_weight_map=class_weight_map,
        used_device=used_device,
        cli_args=cli_args,
        feature_count=X_train_flat.shape[1],
        prediction_threshold=prediction_threshold,
        threshold_score=threshold_score,
    )

    logger.info("%s", "=" * 80)
    logger.info("TRAINING COMPLETE")
    logger.info("%s", "=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LightGBM Training")

    # Data
    parser.add_argument("--data_dir", type=str, default="datasets", help="Dataset directory")
    parser.add_argument("--output_dir", type=str, default=".", help="Output directory")

    # Core LightGBM training config
    parser.add_argument("--epochs", type=int, default=300, help="Max boosting rounds")
    parser.add_argument("--learning_rate", type=float, default=0.05, help="Learning rate")
    parser.add_argument("--patience", type=int, default=25, help="Early stopping rounds")
    parser.add_argument("--num_leaves", type=int, default=127, help="Number of leaves")
    parser.add_argument("--max_depth", type=int, default=-1, help="Max tree depth (-1 = no limit)")
    parser.add_argument("--min_data_in_leaf", type=int, default=50, help="Min data in leaf")
    parser.add_argument("--feature_fraction", type=float, default=0.9, help="Feature subsample ratio")
    parser.add_argument("--bagging_fraction", type=float, default=0.9, help="Row subsample ratio")
    parser.add_argument("--bagging_freq", type=int, default=1, help="Bagging frequency")
    parser.add_argument("--lambda_l1", type=float, default=0.0, help="L1 regularization")
    parser.add_argument("--lambda_l2", type=float, default=0.0, help="L2 regularization")
    parser.add_argument("--num_threads", type=int, default=0, help="CPU threads for preprocessing")
    parser.add_argument("--max_bin", type=int, default=63, help="Histogram bins (lower is faster on GPU)")
    parser.add_argument("--log_every", type=int, default=25, help="Log eval metrics every N rounds")
    parser.add_argument(
        "--max_class_weight",
        type=float,
        default=8.0,
        help="Cap class weights to avoid over-weighting rare classes",
    )
    parser.add_argument(
        "--threshold_min",
        type=float,
        default=0.40,
        help="Minimum BUY/SELL probability threshold for tuning",
    )
    parser.add_argument(
        "--threshold_max",
        type=float,
        default=0.70,
        help="Maximum BUY/SELL probability threshold for tuning",
    )
    parser.add_argument(
        "--threshold_step",
        type=float,
        default=0.05,
        help="Step size for threshold tuning grid",
    )

    # Reproducibility and device behavior
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--deterministic", action="store_true", help="Enable deterministic mode")
    parser.add_argument(
        "--allow_cpu_fallback",
        action="store_true",
        help="Allow training on CPU when GPU backend is unavailable",
    )

    # Backward-compatible legacy arguments (ignored)
    parser.add_argument("--hidden_size", type=int, default=64, help=argparse.SUPPRESS)
    parser.add_argument("--num_layers", type=int, default=2, help=argparse.SUPPRESS)
    parser.add_argument("--dropout", type=float, default=0.3, help=argparse.SUPPRESS)
    parser.add_argument("--batch_size", type=int, default=256, help=argparse.SUPPRESS)
    parser.add_argument("--amp", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--compile", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--num_workers", type=int, default=0, help=argparse.SUPPRESS)

    args = parser.parse_args()
    main(args)
>>>>>>> 358e3a8db3390303f8fc05b143ddc3c80a21c015
