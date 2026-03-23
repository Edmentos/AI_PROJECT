"""
script3_dataset_builder.py

Improved dataset builder:
- creates sequences per ticker per day
- does not cross day boundaries
- uses stronger CLOSE-derived features
- saves metadata needed for better backtesting
"""

import argparse
import pickle
import logging
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    tqdm = lambda x, **kwargs: x

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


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