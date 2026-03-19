"""
script1_data_preparation.py

Data Preparation:
- Load raw 1-minute S&P500 data
- Filter market hours (09:30-16:00)
- Compute log returns
- Chronological train/val/test split
- Normalize returns (fit on train only)
- Save processed data
"""

import argparse
import pickle
import logging
from pathlib import Path
from datetime import time

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

# Optional progress bar
try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    tqdm = lambda x, **kwargs: x

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_raw_data(data_dir, ticker_list=None):
    """
    Load raw CSV files for specified tickers or all available tickers.

    Args:
        data_dir: Directory containing <TICKER>_1min.csv files
        ticker_list: List of tickers to load (None = all)

    Returns:
        DataFrame with all loaded data
    """
    data_dir = Path(data_dir)
    csv_files = list(data_dir.glob("*_1min.csv"))

    if not csv_files:
        raise ValueError(f"No CSV files found in {data_dir}")

    logger.info("Found %d CSV files", len(csv_files))

    all_data = []

    for csv_file in tqdm(csv_files, desc="Loading CSV files", unit="file"):
        ticker = csv_file.stem.replace("_1min", "")

        # Filter by ticker list if provided
        if ticker_list and ticker not in ticker_list:
            continue

        try:
            df = pd.read_csv(csv_file)

            # Ensure Ticker column exists
            if 'Ticker' not in df.columns:
                df['Ticker'] = ticker

            all_data.append(df)
            logger.info("Loaded %s: %d rows", ticker, len(df))

        except Exception as e:
            logger.error("Error loading %s: %s", csv_file, e)
            continue

    if not all_data:
        raise ValueError("No data loaded")

    combined_df = pd.concat(all_data, ignore_index=True)
    logger.info("Combined dataset: %d rows", len(combined_df))

    return combined_df


def filter_market_hours(df):
    """
    Filter data to market hours (09:30-16:00) and remove weekends.

    Args:
        df: DataFrame with Date column

    Returns:
        Filtered DataFrame
    """
    logger.info("Filtering market hours...")

    # Parse datetime - try multiple formats or let pandas infer
    try:
        df['DateTime'] = pd.to_datetime(df['Date'], format='%d/%m/%Y %H:%M')
    except ValueError:
        # Try alternative format or let pandas infer
        df['DateTime'] = pd.to_datetime(df['Date'], infer_datetime_format=True)

    # Extract time and day of week
    df['Time'] = df['DateTime'].dt.time
    df['DayOfWeek'] = df['DateTime'].dt.dayofweek

    # Market hours: 09:30 to 16:00
    market_open = time(9, 30)
    market_close = time(16, 0)

    # Filter
    mask = (
        (df['Time'] >= market_open) &
        (df['Time'] <= market_close) &
        (df['DayOfWeek'] < 5)  # Monday=0, Friday=4
    )

    df_filtered = df[mask].copy()

    logger.info("After filtering: %d rows (%.2f%%)", len(df_filtered), len(df_filtered)/len(df)*100)

    return df_filtered


def compute_log_returns(df):
    """
    Compute log returns for each ticker.
    Do NOT normalize prices directly.

    Args:
        df: DataFrame with Close and Ticker columns

    Returns:
        DataFrame with LogReturn column
    """
    logger.info("Computing log returns...")

    df = df.sort_values(['Ticker', 'DateTime']).reset_index(drop=True)

    # Compute log returns per ticker
    df['LogReturn'] = df.groupby('Ticker')['Close'].transform(
        lambda x: np.log(x / x.shift(1))
    )

    # Drop first NaN per ticker
    df = df.dropna(subset=['LogReturn']).reset_index(drop=True)

    logger.info("After computing returns: %d rows", len(df))
    mean_return = df['LogReturn'].mean()
    std_return = df['LogReturn'].std()
    logger.info("Log return stats: mean=%.6f, std=%.6f", mean_return, std_return)

    return df


def chronological_split(df, train_years=3, val_years=1):
    """
    Split data chronologically (no shuffling).

    Args:
        df: DataFrame with DateTime
        train_years: Number of years for training
        val_years: Number of years for validation

    Returns:
        train_df, val_df, test_df (test = all data after val)
    """
    logger.info("Splitting data chronologically...")

    df = df.sort_values('DateTime').reset_index(drop=True)

    min_date = df['DateTime'].min()
    max_date = df['DateTime'].max()

    logger.info("Date range: %s to %s", min_date, max_date)

    # Calculate split dates
    train_end = min_date + pd.DateOffset(years=train_years)
    val_end = train_end + pd.DateOffset(years=val_years)

    train_df = df[df['DateTime'] < train_end].copy()
    val_df = df[(df['DateTime'] >= train_end) & (df['DateTime'] < val_end)].copy()
    test_df = df[df['DateTime'] >= val_end].copy()

    logger.info(
        "Train: %d rows (%s to %s)",
        len(train_df), train_df['DateTime'].min(), train_df['DateTime'].max()
    )
    logger.info(
        "Val:   %d rows (%s to %s)",
        len(val_df), val_df['DateTime'].min(), val_df['DateTime'].max()
    )
    logger.info(
        "Test:  %d rows (%s to %s)",
        len(test_df), test_df['DateTime'].min(), test_df['DateTime'].max()
    )

    # Check for empty splits
    if len(train_df) == 0 or len(val_df) == 0 or len(test_df) == 0:
        logger.warning("One or more splits are empty!")

    return train_df, val_df, test_df


def normalize_returns(train_df, val_df, test_df):
    """
    Normalize log returns using StandardScaler.
    Fit scaler on TRAIN data only.
    Apply same scaler to val and test.

    Args:
        train_df, val_df, test_df: DataFrames with LogReturn column

    Returns:
        train_df, val_df, test_df with NormalizedReturn column
        scaler: Fitted StandardScaler
    """
    logger.info("Normalizing returns...")

    # Fit scaler on training data only
    scaler = StandardScaler()

    train_returns = train_df['LogReturn'].values.reshape(-1, 1)
    scaler.fit(train_returns)

    # Transform all splits
    train_df['NormalizedReturn'] = scaler.transform(train_returns).flatten()

    val_returns = val_df['LogReturn'].values.reshape(-1, 1)
    val_df['NormalizedReturn'] = scaler.transform(val_returns).flatten()

    test_returns = test_df['LogReturn'].values.reshape(-1, 1)
    test_df['NormalizedReturn'] = scaler.transform(test_returns).flatten()

    logger.info("Scaler - mean: %.6f, std: %.6f", scaler.mean_[0], scaler.scale_[0])
    logger.info(
        "Train normalized - mean: %.6f, std: %.6f",
        train_df['NormalizedReturn'].mean(), train_df['NormalizedReturn'].std()
    )
    logger.info(
        "Val normalized - mean: %.6f, std: %.6f",
        val_df['NormalizedReturn'].mean(), val_df['NormalizedReturn'].std()
    )
    logger.info(
        "Test normalized - mean: %.6f, std: %.6f",
        test_df['NormalizedReturn'].mean(), test_df['NormalizedReturn'].std()
    )

    return train_df, val_df, test_df, scaler


def save_processed_data(train_df, val_df, test_df, scaler, output_dir):
    """
    Save processed data and scaler.

    Args:
        train_df, val_df, test_df: Processed DataFrames
        scaler: Fitted StandardScaler
        output_dir: Output directory
    """
    output_dir = Path(output_dir)

    # Create subdirectories
    for split in ['train', 'val', 'test']:
        (output_dir / split).mkdir(parents=True, exist_ok=True)

    # Save data per ticker
    for split_name, split_df in [('train', train_df), ('val', val_df), ('test', test_df)]:
        split_dir = output_dir / split_name

        for ticker in split_df['Ticker'].unique():
            ticker_df = split_df[split_df['Ticker'] == ticker].copy()
            ticker_file = split_dir / f"{ticker}.csv"
            ticker_df.to_csv(ticker_file, index=False)
            logger.info("Saved %s/%s: %d rows", split_name, ticker, len(ticker_df))

    # Save scaler
    scaler_file = output_dir / 'scaler.pkl'
    with open(scaler_file, 'wb') as f:
        pickle.dump(scaler, f)

    logger.info("Saved scaler to %s", scaler_file)

    # Save metadata
    metadata = {
        'train_rows': len(train_df),
        'val_rows': len(val_df),
        'test_rows': len(test_df),
        'train_tickers': train_df['Ticker'].nunique(),
        'val_tickers': val_df['Ticker'].nunique(),
        'test_tickers': test_df['Ticker'].nunique(),
        'scaler_mean': float(scaler.mean_[0]),
        'scaler_std': float(scaler.scale_[0]),
        'train_date_range': f"{train_df['DateTime'].min()} to {train_df['DateTime'].max()}",
        'val_date_range': f"{val_df['DateTime'].min()} to {val_df['DateTime'].max()}",
        'test_date_range': f"{test_df['DateTime'].min()} to {test_df['DateTime'].max()}"
    }

    metadata_file = output_dir / 'metadata.txt'
    with open(metadata_file, 'w', encoding='utf-8') as f:
        for key, value in metadata.items():
            f.write(f"{key}: {value}\n")

    logger.info("Saved metadata to %s", metadata_file)


def main(cli_args):
    """Main pipeline"""

    logger.info("="*80)
    logger.info("SCRIPT 1: DATA PREPARATION")
    logger.info("="*80)

    # Parse ticker list
    ticker_list = None
    if cli_args.tickers:
        ticker_list = [t.strip().upper() for t in cli_args.tickers.split(',')]
        logger.info("Selected tickers: %s", ticker_list)
    else:
        logger.info("Processing all tickers")

    # Load raw data
    df = load_raw_data(cli_args.data_dir, ticker_list)

    # Filter market hours
    df = filter_market_hours(df)

    # Compute log returns
    df = compute_log_returns(df)

    # Chronological split
    train_df, val_df, test_df = chronological_split(
        df,
        train_years=cli_args.train_years,
        val_years=cli_args.val_years
    )

    # Normalize returns
    train_df, val_df, test_df, scaler = normalize_returns(train_df, val_df, test_df)

    # Save processed data
    save_processed_data(train_df, val_df, test_df, scaler, cli_args.output_dir)

    logger.info("="*80)
    logger.info("DATA PREPARATION COMPLETE")
    logger.info("="*80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Data Preparation")

    parser.add_argument(
        '--data_dir',
        type=str,
        default='rawSP500data',
        help='Directory containing raw CSV files'
    )

    parser.add_argument(
        '--tickers',
        type=str,
        default=None,
        help='Comma-separated list of tickers (empty = all)'
    )

    parser.add_argument(
        '--output_dir',
        type=str,
        default='data',
        help='Output directory for processed data'
    )

    parser.add_argument(
        '--train_years',
        type=int,
        default=3,
        help='Number of years for training'
    )

    parser.add_argument(
        '--val_years',
        type=int,
        default=1,
        help='Number of years for validation'
    )

    parser.add_argument(
        '--test_years',
        type=int,
        default=1,
        help='Number of years for testing'
    )

    args = parser.parse_args()
    main(args)
