"""
script4_train_lstm.py

LightGBM Model Training:
- GPU training (when LightGBM GPU backend is available)
- Class imbalance handling
- Early stopping
- Save best model and training report
"""

import argparse
import json
import logging
import subprocess
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
from lightgbm.basic import LightGBMError
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def setup_environment(cli_args):
    """Log environment and seed information."""
    logger.info("\\n%s", "=" * 80)
    logger.info("LIGHTGBM TRAINING SETUP")
    logger.info("%s", "=" * 80)
    logger.info("LightGBM version: %s", lgb.__version__)

    if cli_args.seed is not None:
        np.random.seed(cli_args.seed)
        logger.info("Random seed: %d", cli_args.seed)

    if cli_args.allow_cpu_fallback:
        logger.info("CPU fallback: ENABLED")
    else:
        logger.info("CPU fallback: DISABLED (GPU is required)")

    # Log GPU status (if available)
    try:
        smi = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"]
        ).decode("utf-8").strip()
        logger.info("nvidia-smi: %s", smi)
    except Exception:
        logger.info("nvidia-smi not available or failed; GPU status not shown")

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
    params = {
        "objective": "multiclass",
        "num_class": 3,
        "metric": ["multi_logloss", "multi_error"],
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
        "tree_learner": cli_args.tree_learner,
        "gpu_platform_id": cli_args.gpu_platform_id,
        "gpu_device_id": cli_args.gpu_device_id,
        "force_col_wise": cli_args.force_col_wise,
    }

    if device_type == "gpu":
        params["gpu_use_dp"] = cli_args.gpu_use_dp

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
        logger.warning("GPU training failed (first attempt). Reason: %s", exc)

        # Retry once with safer GPU settings (serial tree learner, no col-wise hist)
        try:
            logger.info("Retrying GPU training with safer parameters...")
            cli_args.tree_learner = "serial"
            cli_args.force_col_wise = False
            cli_args.gpu_use_dp = False
            cli_args.max_bin = min(cli_args.max_bin, 63)
            model = _run_train("gpu")
            used_device = "gpu"
        except LightGBMError as exc2:
            logger.warning("GPU training failed again. Reason: %s", exc2)

            if not cli_args.allow_cpu_fallback:
                raise RuntimeError(
                    "LightGBM GPU training failed. Install/build LightGBM with GPU support "
                    "or rerun with --allow_cpu_fallback."
                ) from exc2

            logger.warning("Falling back to CPU training.")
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
    models_dir = output_dir / "models"
    reports_dir = output_dir / "reports"
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    model_path = models_dir / "best_model.txt"
    model.save_model(str(model_path), num_iteration=model.best_iteration)
    logger.info("Saved model to %s", model_path)

    metadata = {
        "model_type": "lightgbm",
        "device_type": used_device,
        "feature_count": int(feature_count),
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
    parser.add_argument("--tree_learner", type=str, default="data", choices=["serial", "data", "feature"], help="LightGBM tree learner")
    parser.add_argument("--gpu_platform_id", type=int, default=0, help="GPU platform ID")
    parser.add_argument("--gpu_device_id", type=int, default=0, help="GPU device ID")
    parser.add_argument("--gpu_use_dp", action="store_true", help="Use double precision on GPU (slower)")
    parser.add_argument("--force_col_wise", action="store_true", help="Force column-wise histogram (may improve GPU performance)")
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
