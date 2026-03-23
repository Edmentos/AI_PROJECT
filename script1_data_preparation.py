"""
script1_data_preparation.py

Improved data preparation:
- Loads raw 1-minute files
- Filters to valid market hours and weekdays
- Computes INTRADAY log returns only (resets every day)
- Splits by WHOLE TRADING DAYS
- Fits scaler on TRAIN ONLY, PER TICKER
- Saves processed train / val / test data
"""

import argparse
import json
import logging
import pickle
from pathlib import Path
from datetime import time

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, RobustScaler

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    tqdm = lambda x, **kwargs: x

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


REQUIRED_COLUMNS = ["Date", "Open", "High", "Low", "Close", "Volume", "Ticker"]


def parse_args():
    parser = argparse.ArgumentParser(description="Improved data preparation")
    parser.add_argument("--data_dir", type=str, default="rawSP500data")
    parser.add_argument("--output_dir", type=str, default="data")
    parser.add_argument("--tickers", type=str, default=None, help="Comma-separated tickers; empty = all")
    parser.add_argument("--random_tickers", type=int, default=0)
    parser.add_argument("--random_seed", type=int, default=42)
    parser.add_argument("--train_years", type=int, default=3)
    parser.add_argument("--val_years", type=int, default=1)
    parser.add_argument("--test_years", type=int, default=1)
    parser.add_argument("--scaler_type", type=str, default="standard", choices=["standard", "robust"])
    parser.add_argument("--clip_train_std", type=float, default=8.0, help="Clip train/test/val returns by +/- N train std per ticker")
    return parser.parse_args()


def get_selected_files(data_dir: Path, tickers: str | None, random_tickers: int, seed: int):
    files = sorted(data_dir.glob("*_1min.csv"))
    if not files:
        raise FileNotFoundError(f"No *_1min.csv files found in {data_dir}")

    all_tickers = [f.stem.replace("_1min", "").upper() for f in files]

    if tickers:
        wanted = {t.strip().upper() for t in tickers.split(",") if t.strip()}
        files = [f for f in files if f.stem.replace("_1min", "").upper() in wanted]
    elif random_tickers > 0:
        rng = np.random.default_rng(seed)
        chosen = set(rng.choice(all_tickers, size=min(random_tickers, len(all_tickers)), replace=False))
        files = [f for f in files if f.stem.replace("_1min", "").upper() in chosen]

    if not files:
        raise ValueError("No files matched the requested ticker selection")

    return files


def load_and_clean_one_file(csv_file: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_file)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{csv_file.name} missing required columns: {missing}")

    # Parse Date robustly
    try:
        df["DateTime"] = pd.to_datetime(df["Date"], format="%d/%m/%Y %H:%M")
    except Exception:
        df["DateTime"] = pd.to_datetime(df["Date"], dayfirst=True, errors="coerce")

    df = df.dropna(subset=["DateTime"]).copy()

    df["Ticker"] = df["Ticker"].astype(str).str.upper().str.strip()
    df["TradeDate"] = df["DateTime"].dt.date
    df["TimeOnly"] = df["DateTime"].dt.time
    df["DayOfWeek"] = df["DateTime"].dt.dayofweek

    # Weekdays only
    df = df[df["DayOfWeek"] < 5].copy()

    # Market hours only
    market_open = time(9, 30)
    market_close = time(16, 0)
    df = df[(df["TimeOnly"] >= market_open) & (df["TimeOnly"] <= market_close)].copy()

    df = df.sort_values(["Ticker", "DateTime"]).reset_index(drop=True)

    # Minute-of-day feature
    minutes = df["DateTime"].dt.hour * 60 + df["DateTime"].dt.minute
    df["MinuteOfDay"] = minutes.astype(np.int16)

    numeric_cols = ["Open", "High", "Low", "Close", "Volume"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Close"]).copy()

    return df


def compute_intraday_log_returns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Reset returns every day so no overnight jump is included.
    """
    df = df.sort_values(["Ticker", "TradeDate", "DateTime"]).copy()

    df["LogReturn"] = (
        df.groupby(["Ticker", "TradeDate"])["Close"]
        .transform(lambda s: np.log(s / s.shift(1)))
    )

    df = df.dropna(subset=["LogReturn"]).reset_index(drop=True)
    return df


def split_by_whole_days(df: pd.DataFrame, train_years: int, val_years: int, test_years: int):
    """
    Split by whole trading days using the ratio implied by the requested year counts.
    This avoids cutting through a trading day.
    """
    unique_days = np.array(sorted(df["TradeDate"].unique()))
    total_days = len(unique_days)
    if total_days < 10:
        raise ValueError("Too few trading days after filtering")

    total_parts = train_years + val_years + test_years
    train_days = int(round(total_days * train_years / total_parts))
    val_days = int(round(total_days * val_years / total_parts))
    test_days = total_days - train_days - val_days

    # Make sure all splits are non-empty
    train_days = max(train_days, 1)
    val_days = max(val_days, 1)
    test_days = max(test_days, 1)

    if train_days + val_days + test_days > total_days:
        test_days = total_days - train_days - val_days

    train_end_day = unique_days[train_days - 1]
    val_end_day = unique_days[train_days + val_days - 1]

    train_df = df[df["TradeDate"] <= train_end_day].copy()
    val_df = df[(df["TradeDate"] > train_end_day) & (df["TradeDate"] <= val_end_day)].copy()
    test_df = df[df["TradeDate"] > val_end_day].copy()

    return train_df, val_df, test_df


def get_scaler(scaler_type: str):
    if scaler_type == "robust":
        return RobustScaler()
    return StandardScaler()


def fit_and_apply_scalers(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, scaler_type: str, clip_train_std: float):
    """
    Fit PER-TICKER scalers on TRAIN only.
    Also clip returns using TRAIN stats to reduce extreme outlier domination.
    """
    scalers = {}
    train_parts = []
    val_parts = []
    test_parts = []
    summary_rows = []

    all_tickers = sorted(train_df["Ticker"].unique())

    for ticker in all_tickers:
        tr = train_df[train_df["Ticker"] == ticker].copy()
        va = val_df[val_df["Ticker"] == ticker].copy()
        te = test_df[test_df["Ticker"] == ticker].copy()

        if tr.empty:
            logger.warning("Skipping %s because train split is empty", ticker)
            continue

        train_mean = tr["LogReturn"].mean()
        train_std = tr["LogReturn"].std(ddof=0)
        if pd.isna(train_std) or train_std == 0:
            train_std = 1e-8

        lower = train_mean - clip_train_std * train_std
        upper = train_mean + clip_train_std * train_std

        for part in (tr, va, te):
            if not part.empty:
                part["LogReturnClipped"] = part["LogReturn"].clip(lower=lower, upper=upper)

        scaler = get_scaler(scaler_type)
        scaler.fit(tr[["LogReturnClipped"]].values)
        scalers[ticker] = scaler

        for part in (tr, va, te):
            if not part.empty:
                part["NormalizedReturn"] = scaler.transform(part[["LogReturnClipped"]].values).ravel()

        train_parts.append(tr)
        if not va.empty:
            val_parts.append(va)
        if not te.empty:
            test_parts.append(te)

        summary_rows.append({
            "ticker": ticker,
            "train_rows": len(tr),
            "val_rows": len(va),
            "test_rows": len(te),
            "train_mean": float(train_mean),
            "train_std": float(train_std),
            "clip_lower": float(lower),
            "clip_upper": float(upper),
        })

    if not train_parts:
        raise ValueError("No ticker data available after per-ticker scaling")

    train_out = pd.concat(train_parts, ignore_index=True)
    val_out = pd.concat(val_parts, ignore_index=True) if val_parts else pd.DataFrame(columns=train_out.columns)
    test_out = pd.concat(test_parts, ignore_index=True) if test_parts else pd.DataFrame(columns=train_out.columns)

    summary_df = pd.DataFrame(summary_rows)
    return train_out, val_out, test_out, scalers, summary_df


def save_split_csvs(split_df: pd.DataFrame, split_dir: Path):
    split_dir.mkdir(parents=True, exist_ok=True)
    keep_cols = [
        "DateTime", "TradeDate", "Ticker", "Open", "High", "Low", "Close", "Volume",
        "MinuteOfDay", "LogReturn", "LogReturnClipped", "NormalizedReturn"
    ]
    split_df = split_df[keep_cols].sort_values(["Ticker", "DateTime"]).copy()

    for ticker, part in split_df.groupby("Ticker", sort=True):
        part.to_csv(split_dir / f"{ticker}.csv", index=False)


def main(args):
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    files = get_selected_files(data_dir, args.tickers, args.random_tickers, args.random_seed)
    logger.info("Selected %d files", len(files))

    frames = []
    for csv_file in tqdm(files, desc="Loading raw files", unit="file"):
        try:
            frames.append(load_and_clean_one_file(csv_file))
        except Exception as exc:
            logger.error("Failed to load %s: %s", csv_file.name, exc)

    if not frames:
        raise RuntimeError("No valid files loaded")

    df = pd.concat(frames, ignore_index=True)
    df = compute_intraday_log_returns(df)

    train_df, val_df, test_df = split_by_whole_days(
        df,
        train_years=args.train_years,
        val_years=args.val_years,
        test_years=args.test_years
    )

    train_df, val_df, test_df, scalers, scaler_summary = fit_and_apply_scalers(
        train_df, val_df, test_df,
        scaler_type=args.scaler_type,
        clip_train_std=args.clip_train_std
    )

    save_split_csvs(train_df, output_dir / "train")
    save_split_csvs(val_df, output_dir / "val")
    save_split_csvs(test_df, output_dir / "test")

    with open(output_dir / "scalers.pkl", "wb") as f:
        pickle.dump(scalers, f)

    scaler_summary.to_csv(output_dir / "scaler_summary.csv", index=False)

    meta = {
        "num_tickers": int(df["Ticker"].nunique()),
        "total_rows": int(len(df)),
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "train_days": int(train_df["TradeDate"].nunique()),
        "val_days": int(val_df["TradeDate"].nunique()),
        "test_days": int(test_df["TradeDate"].nunique()),
        "scaler_type": args.scaler_type,
        "clip_train_std": args.clip_train_std,
    }
    with open(output_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, default=str)

    logger.info("Done")
    logger.info("Train rows: %d | Val rows: %d | Test rows: %d", len(train_df), len(val_df), len(test_df))


if __name__ == "__main__":
    main(parse_args())