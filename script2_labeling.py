"""
script2_labeling.py

Label Generation:
- Compute trailing volatility using .shift(1) (no lookahead)
- Generate TP/SL based labels
- Prevent day boundary crossing
- Save labeled data
"""

import argparse
import logging
from pathlib import Path

import pandas as pd
import numpy as np

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def compute_trailing_volatility(df, window=60):
    """
    Compute trailing volatility using .shift(1) to avoid lookahead bias.
    Current bar must NOT be included in volatility calculation.

    Args:
        df: DataFrame with LogReturn column sorted by DateTime
        window: Rolling window size

    Returns:
        DataFrame with TrailingVol column
    """
    # Rolling standard deviation of log returns
    rolling_std = df['LogReturn'].rolling(window=window).std()

    # Shift by 1 to ensure current bar is not included
    df['TrailingVol'] = rolling_std.shift(1)

    return df


def generate_labels(df, horizon=30, tp_multiplier=1.5, sl_multiplier=1.5):
    """
    Generate labels based on TP/SL hit within forecast horizon.
    Prevent crossing trading day boundaries.

    At time t:
    - Input window: previous 60 minutes
    - Forecast horizon: next 30 minutes
    - TP = tp_multiplier * TrailingVol
    - SL = sl_multiplier * TrailingVol

    Label:
    - 0 = SELL (hit -SL first)
    - 1 = HOLD (neither hit within horizon)
    - 2 = BUY (hit +TP first)

    Args:
        df: DataFrame with Close, TrailingVol, DateTime, and Date columns
        horizon: Forward lookahead window in minutes
        tp_multiplier: Take profit multiplier
        sl_multiplier: Stop loss multiplier

    Returns:
        DataFrame with Label column
    """
    logger.info(
        "Generating labels: horizon=%d, TP=%.1fx, SL=%.1fx",
        horizon, tp_multiplier, sl_multiplier
    )

    df = df.sort_values('DateTime').reset_index(drop=True)

    # Add Date column for boundary detection
    df['Date'] = df['DateTime'].dt.date

    labels = []
    label_counts = {'BUY': 0, 'HOLD': 0, 'SELL': 0}

    for i in range(len(df)):
        # Skip if volatility is NaN
        if pd.isna(df.loc[i, 'TrailingVol']) or df.loc[i, 'TrailingVol'] == 0:
            labels.append(np.nan)
            continue

        current_price = df.loc[i, 'Close']
        current_date = df.loc[i, 'Date']
        vol = df.loc[i, 'TrailingVol']

        # Calculate TP and SL in price terms
        tp_threshold = current_price * (1 + tp_multiplier * vol)
        sl_threshold = current_price * (1 - sl_multiplier * vol)

        # Look forward up to horizon bars
        end_idx = min(i + horizon + 1, len(df))

        hit_tp = False
        hit_sl = False

        for j in range(i + 1, end_idx):
            future_date = df.loc[j, 'Date']

            # Stop if crossing day boundary
            if future_date != current_date:
                break

            future_high = df.loc[j, 'High']
            future_low = df.loc[j, 'Low']

            # Check TP hit
            if future_high >= tp_threshold:
                hit_tp = True
                break

            # Check SL hit
            if future_low <= sl_threshold:
                hit_sl = True
                break

        # Assign label
        if hit_tp and not hit_sl:
            label = 2  # BUY
            label_counts['BUY'] += 1
        elif hit_sl and not hit_tp:
            label = 0  # SELL
            label_counts['SELL'] += 1
        else:
            label = 1  # HOLD
            label_counts['HOLD'] += 1

        labels.append(label)

    df['Label'] = labels

    # Drop NaN labels
    df = df.dropna(subset=['Label']).reset_index(drop=True)
    df['Label'] = df['Label'].astype(int)

    # Log distribution
    total = len(df)
    logger.info("Label distribution:")
    logger.info("  SELL (0): %d (%.2f%%)", label_counts['SELL'], label_counts['SELL']/total*100)
    logger.info("  HOLD (1): %d (%.2f%%)", label_counts['HOLD'], label_counts['HOLD']/total*100)
    logger.info("  BUY  (2): %d (%.2f%%)", label_counts['BUY'], label_counts['BUY']/total*100)

    return df


def process_split(input_dir, output_dir, split_name, cli_args):
    """
    Process a single data split (train/val/test).

    Args:
        input_dir: Input directory containing ticker CSV files
        output_dir: Output directory for labeled data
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

    if not csv_files:
        logger.warning("No CSV files found in %s", input_path)
        return

    logger.info("Found %d ticker files", len(csv_files))

    all_labeled = []

    for csv_file in csv_files:
        ticker = csv_file.stem

        try:
            # Load ticker data
            df = pd.read_csv(csv_file)
            df['DateTime'] = pd.to_datetime(df['DateTime'])
            df = df.sort_values('DateTime').reset_index(drop=True)

            logger.info("\n%s: %d rows", ticker, len(df))

            # Compute trailing volatility
            df = compute_trailing_volatility(df, window=cli_args.window)

            # Generate labels
            df = generate_labels(
                df,
                horizon=cli_args.horizon,
                tp_multiplier=cli_args.tp_multiplier,
                sl_multiplier=cli_args.sl_multiplier
            )

            # Save labeled data
            output_file = output_path / f"{ticker}.csv"
            df.to_csv(output_file, index=False)
            logger.info("Saved %s: %d labeled rows", output_file, len(df))

            all_labeled.append(df)

        except Exception as e:
            logger.error("Error processing %s: %s", ticker, e)
            continue

    # Save combined statistics
    if all_labeled:
        combined = pd.concat(all_labeled, ignore_index=True)

        stats_file = output_path / "_label_statistics.txt"
        with open(stats_file, 'w', encoding='utf-8') as f:
            f.write(f"{split_name.upper()} LABEL STATISTICS\n")
            f.write("="*50 + "\n\n")
            f.write(f"Total rows: {len(combined)}\n")
            f.write(f"Total tickers: {len(all_labeled)}\n\n")

            label_counts = combined['Label'].value_counts().sort_index()
            f.write("Label distribution:\n")
            for label, count in label_counts.items():
                label_name = ['SELL', 'HOLD', 'BUY'][label]
                pct = count / len(combined) * 100
                f.write(f"  {label_name} ({label}): {count} ({pct:.2f}%)\n")

            f.write("\nTrailing volatility stats:\n")
            f.write(f"  Mean: {combined['TrailingVol'].mean():.6f}\n")
            f.write(f"  Std:  {combined['TrailingVol'].std():.6f}\n")
            f.write(f"  Min:  {combined['TrailingVol'].min():.6f}\n")
            f.write(f"  Max:  {combined['TrailingVol'].max():.6f}\n")

        logger.info("Saved statistics to %s", stats_file)


def main(cli_args):
    """Main pipeline"""

    logger.info("="*80)
    logger.info("SCRIPT 2: LABEL GENERATION")
    logger.info("="*80)
    logger.info("Window: %d minutes", cli_args.window)
    logger.info("Horizon: %d minutes", cli_args.horizon)
    logger.info("TP multiplier: %.1fx", cli_args.tp_multiplier)
    logger.info("SL multiplier: %.1fx", cli_args.sl_multiplier)

    # Process each split
    for split_name in ['train', 'val', 'test']:
        process_split(cli_args.input_dir, cli_args.output_dir, split_name, cli_args)

    logger.info("\n%s", "="*80)
    logger.info("LABEL GENERATION COMPLETE")
    logger.info("%s", "="*80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Label Generation")

    parser.add_argument(
        '--input_dir',
        type=str,
        default='data',
        help='Input directory with processed data'
    )

    parser.add_argument(
        '--output_dir',
        type=str,
        default='labeled',
        help='Output directory for labeled data'
    )

    parser.add_argument(
        '--window',
        type=int,
        default=60,
        help='Rolling window size for volatility (minutes)'
    )

    parser.add_argument(
        '--horizon',
        type=int,
        default=30,
        help='Forward lookahead horizon (minutes)'
    )

    parser.add_argument(
        '--tp_multiplier',
        type=float,
        default=1.5,
        help='Take profit multiplier'
    )

    parser.add_argument(
        '--sl_multiplier',
        type=float,
        default=1.5,
        help='Stop loss multiplier'
    )

    args = parser.parse_args()
    main(args)
