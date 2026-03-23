"""
script3_dataset_builder.py

<<<<<<< HEAD
Improved dataset builder:
- creates sequences per ticker per day
- does not cross day boundaries
- uses stronger CLOSE-derived features
- saves metadata needed for better backtesting
=======
Dataset Builder:
- Create rolling 60-minute sequences
- Prevent cross-day windows
- Pool across tickers
- Save PyTorch datasets
>>>>>>> 358e3a8db3390303f8fc05b143ddc3c80a21c015
"""

import argparse
import pickle
import logging
from pathlib import Path

<<<<<<< HEAD
import numpy as np
import pandas as pd

=======
import pandas as pd
import numpy as np

# Optional progress bar
>>>>>>> 358e3a8db3390303f8fc05b143ddc3c80a21c015
try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    tqdm = lambda x, **kwargs: x

<<<<<<< HEAD
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
=======
# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
>>>>>>> 358e3a8db3390303f8fc05b143ddc3c80a21c015
)
logger = logging.getLogger(__name__)


<<<<<<< HEAD
def parse_args():
    parser = argparse.ArgumentParser(description="Improved dataset builder")
    parser.add_argument("--input_dir", type=str, default="labeled")
    parser.add_argument("--output_dir", type=str, default="datasets")
    parser.add_argument("--sequence_length", type=int, default=60)
    return parser.parse_args()


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("DateTime").copy()

    # Time features
    minutes_since_open = (df["DateTime"].dt.hour * 60 + df["DateTime"].dt.minute) - (9 * 60 + 30)
    minutes_since_open = minutes_since_open.clip(lower=0, upper=390)
    frac = minutes_since_open / 390.0
    df["TimeSin"] = np.sin(2 * np.pi * frac)
    df["TimeCos"] = np.cos(2 * np.pi * frac)

    # Rolling features based only on current/past rows
    nr = df["NormalizedReturn"]

    df["RetMA5"] = nr.rolling(5, min_periods=1).mean()
    df["RetMA15"] = nr.rolling(15, min_periods=1).mean()
    df["RetMA30"] = nr.rolling(30, min_periods=1).mean()

    df["RetSTD5"] = nr.rolling(5, min_periods=2).std().fillna(0.0)
    df["RetSTD15"] = nr.rolling(15, min_periods=2).std().fillna(0.0)
    df["RetSTD30"] = nr.rolling(30, min_periods=2).std().fillna(0.0)

    df["CumRet5"] = nr.rolling(5, min_periods=1).sum()
    df["CumRet15"] = nr.rolling(15, min_periods=1).sum()
    df["CumRet30"] = nr.rolling(30, min_periods=1).sum()
    df["CumRet60"] = nr.rolling(60, min_periods=1).sum()

    # Volatility and ratio features
    trv = df["TrailingVol"].fillna(df["TrailingVol"].median())
    df["TrailingVolSafe"] = trv
    df["RetToVol"] = nr / (trv + 1e-8)

    # Distance from short rolling mean in normalized-return space
    roll20 = nr.rolling(20, min_periods=1).mean()
    roll20s = nr.rolling(20, min_periods=2).std().fillna(1.0)
    df["ZScore20"] = (nr - roll20) / (roll20s + 1e-8)

    return df


FEATURE_COLUMNS = [
    "NormalizedReturn",
    "RetMA5", "RetMA15", "RetMA30",
    "RetSTD5", "RetSTD15", "RetSTD30",
    "CumRet5", "CumRet15", "CumRet30", "CumRet60",
    "TrailingVolSafe", "RetToVol", "ZScore20",
    "TimeSin", "TimeCos",
]


def create_sequences_for_day(day_df: pd.DataFrame, sequence_length: int):
    """
    Window = previous `sequence_length` rows.
    Target = label at current row t.
    So sequence ends at t-1 and predicts label at t.
    """
    day_df = add_features(day_df)
    day_df = day_df.reset_index(drop=True)

    if len(day_df) <= sequence_length:
        return None, None, []

    X_list = []
    y_list = []
    meta = []

    feat = day_df[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    labels = day_df["Label"].to_numpy(dtype=np.int32)

    for t in range(sequence_length, len(day_df)):
        x = feat[t - sequence_length:t]
        y = labels[t]

        if np.isnan(x).any():
            continue

        row = day_df.iloc[t]
        X_list.append(x)
        y_list.append(y)
        meta.append({
            "timestamp": str(row["DateTime"]),
            "ticker": str(row["Ticker"]),
            "trade_date": str(row["TradeDate"]),
            "close": float(row["Close"]),
            "trailing_vol": float(row["TrailingVol"]) if pd.notna(row["TrailingVol"]) else np.nan,
            "tp_return": float(row["TPReturn"]) if pd.notna(row["TPReturn"]) else np.nan,
            "sl_return": float(row["SLReturn"]) if pd.notna(row["SLReturn"]) else np.nan,
        })

    if not X_list:
        return None, None, []

    return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.int32), meta


def process_split(split_name: str, args):
    in_dir = Path(args.input_dir) / split_name
    out_dir = Path(args.output_dir) / split_name
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted([f for f in in_dir.glob("*.csv") if not f.name.startswith("_")])
    if not files:
        logger.warning("No files found in %s", in_dir)
        return

    X_all = []
    y_all = []
    meta_all = []

    for csv_file in tqdm(files, desc=f"{split_name} tickers", unit="ticker"):
        try:
            df = pd.read_csv(csv_file)
            df["DateTime"] = pd.to_datetime(df["DateTime"])
            df["TradeDate"] = pd.to_datetime(df["TradeDate"]).dt.date

            for _, day_df in df.groupby("TradeDate", sort=True):
                X, y, meta = create_sequences_for_day(day_df, args.sequence_length)
                if X is not None:
                    X_all.append(X)
                    y_all.append(y)
                    meta_all.extend(meta)

        except Exception as exc:
            logger.error("Failed %s: %s", csv_file.name, exc)

    if not X_all:
        raise RuntimeError(f"No sequences created for split {split_name}")

    X = np.concatenate(X_all, axis=0)
    y = np.concatenate(y_all, axis=0)

    np.savez_compressed(out_dir / "dataset.npz", X=X, y=y)
    with open(out_dir / "metadata.pkl", "wb") as f:
        pickle.dump(meta_all, f)

    vc = pd.Series(y).value_counts().sort_index()
    stats = {
        "split": split_name,
        "num_samples": int(len(y)),
        "sequence_length": int(args.sequence_length),
        "num_features": int(X.shape[-1]),
        "sell_count": int(vc.get(0, 0)),
        "hold_count": int(vc.get(1, 0)),
        "buy_count": int(vc.get(2, 0)),
    }
    pd.DataFrame([stats]).to_csv(out_dir / "dataset_summary.csv", index=False)

    logger.info(
        "%s -> X=%s y=%s SELL=%d HOLD=%d BUY=%d",
        split_name, X.shape, y.shape,
        int(vc.get(0, 0)), int(vc.get(1, 0)), int(vc.get(2, 0))
    )


def main(args):
    for split in ["train", "val", "test"]:
        process_split(split, args)
    logger.info("Done")


if __name__ == "__main__":
    main(parse_args())
=======
def create_sequences(df, sequence_length=60):
    """Create rolling sequences of features using vectorized windows.

    This avoids the per-row Python loop and is much faster for large datasets.

    Args:
        df: DataFrame with NormalizedReturn, Label, DateTime, Date columns
        sequence_length: Input sequence length

    Returns:
        X: numpy array of shape (num_sequences, sequence_length, num_features)
        y: numpy array of shape (num_sequences,)
        metadata: list of dicts with timestamp and ticker info
    """
    df = df.sort_values('DateTime').reset_index(drop=True)

    # Ensure Date column exists
    if 'Date' not in df.columns:
        df['Date'] = df['DateTime'].dt.date

    # Add time-of-day features (sin/cos) to capture intraday cycle
    minutes_since_open = (df['DateTime'].dt.hour * 60 + df['DateTime'].dt.minute) - (9 * 60 + 30)
    minutes_since_open = minutes_since_open.clip(lower=0)
    day_minutes = 6.5 * 60  # 390 minutes
    df['TimeFrac'] = (minutes_since_open / day_minutes).clip(0, 1)
    df['TimeSin'] = np.sin(2 * np.pi * df['TimeFrac'])
    df['TimeCos'] = np.cos(2 * np.pi * df['TimeFrac'])

    # Add rolling volatility and momentum features
    df['Return_MA5'] = df['NormalizedReturn'].rolling(5, min_periods=1).mean()
    df['Return_STD5'] = df['NormalizedReturn'].rolling(5, min_periods=1).std().fillna(0.0)
    df['Return_MA15'] = df['NormalizedReturn'].rolling(15, min_periods=1).mean()
    df['Return_STD15'] = df['NormalizedReturn'].rolling(15, min_periods=1).std().fillna(0.0)

    feature_cols = [
        'NormalizedReturn',
        'Return_MA5',
        'Return_STD5',
        'Return_MA15',
        'Return_STD15',
        'TimeSin',
        'TimeCos',
    ]

    # Build sequences by day to prevent crossing day boundaries.
    X_list = []
    y_list = []
    metadata_list = []

    for date, group in df.groupby('Date', sort=True):
        group = group.reset_index(drop=True)

        if len(group) <= sequence_length:
            continue

        # Make sure label exists for every step
        if 'Label' not in group.columns:
            continue

        # Use sliding window view for speed
        arr = group[feature_cols].to_numpy(dtype=np.float32)
        try:
            windows = np.lib.stride_tricks.sliding_window_view(arr, (sequence_length, arr.shape[1]))
        except AttributeError:
            # Fallback if numpy < 1.20
            windows = np.array([arr[i:i + sequence_length] for i in range(len(arr) - sequence_length + 1)])

        # windows shape: (n_windows, 1, seq_len, n_features) with sliding_window_view
        if windows.ndim == 4:
            windows = windows[:, 0, :, :]

        # Target label is the item immediately after the sequence
        labels = group['Label'].to_numpy()
        target_labels = labels[sequence_length:]

        # Ensure window count matches label count (sliding_window_view includes the last window
        # for which there is no subsequent label)
        if windows.shape[0] > len(target_labels):
            windows = windows[: len(target_labels)]

        # Remove cases with nan label
        valid_mask = ~pd.isna(target_labels)
        if not valid_mask.any():
            continue

        windows = windows[valid_mask]
        target_labels = target_labels[valid_mask].astype(np.int32)

        # Add metadata: timestamp (end-of-window) and ticker
        timestamps = group['DateTime'].to_numpy()[sequence_length:]
        tickers = group['Ticker'].to_numpy()[sequence_length:]
        dates = group['Date'].to_numpy()[sequence_length:]

        timestamps = timestamps[valid_mask]
        tickers = tickers[valid_mask]
        dates = dates[valid_mask]

        X_list.append(windows)
        y_list.append(target_labels)
        metadata_list.extend([
            {'timestamp': ts, 'ticker': tk, 'date': dt}
            for ts, tk, dt in zip(timestamps, tickers, dates)
        ])

    if not X_list:
        return None, None, None

    X = np.concatenate(X_list, axis=0)
    y = np.concatenate(y_list, axis=0)

    return X, y, metadata_list


def process_split(input_dir, output_dir, split_name, cli_args):
    """
    Process a single data split and create pooled dataset.

    Args:
        input_dir: Input directory containing labeled CSV files
        output_dir: Output directory for datasets
        split_name: Name of split (train/val/test)
        cli_args: Command line arguments
    """
    logger.info("\n%s", "="*80)
    logger.info("Processing %s split", split_name.upper())
    logger.info("%s", "="*80)

    input_path = Path(input_dir) / split_name
    output_path = Path(output_dir) / split_name
    output_path.mkdir(parents=True, exist_ok=True)

    csv_files = list(input_path.glob("*.csv"))
    csv_files = [f for f in csv_files if not f.stem.startswith('_')]

    if not csv_files:
        logger.warning("No CSV files found in %s", input_path)
        return

    logger.info("Found %d ticker files", len(csv_files))

    all_X = []
    all_y = []
    all_metadata = []

    for csv_file in tqdm(csv_files, desc=f"{split_name.upper()} tickers", unit="ticker"):
        ticker = csv_file.stem

        try:
            # Load labeled data
            df = pd.read_csv(csv_file)
            df['DateTime'] = pd.to_datetime(df['DateTime'])
            df['Date'] = df['DateTime'].dt.date

            logger.info("%s: %d rows", ticker, len(df))

            # Create sequences
            X, y, metadata = create_sequences(df, sequence_length=cli_args.sequence_length)

            if X is None:
                logger.warning("  No valid sequences created for %s", ticker)
                continue

            logger.info("  Created %d sequences", len(X))

            # Log label distribution
            unique, counts = np.unique(y, return_counts=True)
            label_dist = dict(zip(unique, counts))
            logger.info("  Label distribution: %s", label_dist)

            all_X.append(X)
            all_y.append(y)
            all_metadata.extend(metadata)

        except Exception as e:
            logger.error("Error processing %s: %s", ticker, e)
            continue

    if not all_X:
        logger.error("No sequences created for %s split!", split_name)
        return

    # Combine all tickers
    X_combined = np.concatenate(all_X, axis=0)
    y_combined = np.concatenate(all_y, axis=0)

    logger.info("\n%s DATASET SUMMARY:", split_name.upper())
    logger.info("  Total sequences: %d", len(X_combined))
    logger.info("  X shape: %s", X_combined.shape)
    logger.info("  y shape: %s", y_combined.shape)

    # Label distribution
    unique, counts = np.unique(y_combined, return_counts=True)
    logger.info("  Label distribution:")
    for label, count in zip(unique, counts):
        label_name = ['SELL', 'HOLD', 'BUY'][int(label)]
        pct = count / len(y_combined) * 100
        logger.info("    %s (%d): %d (%.2f%%)", label_name, int(label), count, pct)

    # Save dataset
    dataset_file = output_path / 'dataset.npz'
    np.savez_compressed(
        dataset_file,
        X=X_combined,
        y=y_combined
    )
    logger.info("Saved %s", dataset_file)

    # Save metadata
    metadata_file = output_path / 'metadata.pkl'
    with open(metadata_file, 'wb') as f:
        pickle.dump(all_metadata, f)
    logger.info("Saved %s", metadata_file)

    # Save statistics
    stats_file = output_path / 'dataset_statistics.txt'
    with open(stats_file, 'w', encoding='utf-8') as f:
        f.write(f"{split_name.upper()} DATASET STATISTICS\n")
        f.write("="*50 + "\n\n")
        f.write(f"Total sequences: {len(X_combined)}\n")
        f.write(f"X shape: {X_combined.shape}\n")
        f.write(f"y shape: {y_combined.shape}\n")
        f.write(f"Sequence length: {cli_args.sequence_length}\n")
        f.write(f"Number of tickers: {len(csv_files)}\n\n")

        f.write("Label distribution:\n")
        for label, count in zip(unique, counts):
            label_name = ['SELL', 'HOLD', 'BUY'][int(label)]
            pct = count / len(y_combined) * 100
            f.write(f"  {label_name} ({int(label)}): {count} ({pct:.2f}%)\n")

        f.write("\nX statistics:\n")
        f.write(f"  Mean: {X_combined.mean():.6f}\n")
        f.write(f"  Std:  {X_combined.std():.6f}\n")
        f.write(f"  Min:  {X_combined.min():.6f}\n")
        f.write(f"  Max:  {X_combined.max():.6f}\n")

    logger.info("Saved %s", stats_file)


def main(cli_args):
    """Main pipeline"""

    logger.info("="*80)
    logger.info("SCRIPT 3: DATASET BUILDER")
    logger.info("="*80)
    logger.info("Sequence length: %d minutes", cli_args.sequence_length)

    # Process each split
    for split_name in ['train', 'val', 'test']:
        process_split(cli_args.input_dir, cli_args.output_dir, split_name, cli_args)

    logger.info("\n%s", "="*80)
    logger.info("DATASET BUILDING COMPLETE")
    logger.info("%s", "="*80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Dataset Builder")

    parser.add_argument(
        '--input_dir',
        type=str,
        default='labeled',
        help='Input directory with labeled data'
    )

    parser.add_argument(
        '--output_dir',
        type=str,
        default='datasets',
        help='Output directory for datasets'
    )

    parser.add_argument(
        '--sequence_length',
        type=int,
        default=60,
        help='Input sequence length (minutes)'
    )

    args = parser.parse_args()
    main(args)
>>>>>>> 358e3a8db3390303f8fc05b143ddc3c80a21c015
