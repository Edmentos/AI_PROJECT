"""
script2_labeling.py

<<<<<<< HEAD
Improved labeling:
- trailing volatility computed INTRADAY only
- uses .shift(1)
- labels based on future CLOSE path only
- no day crossing
- stores target TP/SL return thresholds
=======
Label Generation:
- Compute trailing volatility using .shift(1) (no lookahead)
- Generate TP/SL based labels
- Prevent day boundary crossing
- Save labeled data
>>>>>>> 358e3a8db3390303f8fc05b143ddc3c80a21c015
"""

import argparse
import logging
from pathlib import Path

<<<<<<< HEAD
import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
=======
import pandas as pd
import numpy as np

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
>>>>>>> 358e3a8db3390303f8fc05b143ddc3c80a21c015
)
logger = logging.getLogger(__name__)


<<<<<<< HEAD
def parse_args():
    parser = argparse.ArgumentParser(description="Improved labeling")
    parser.add_argument("--input_dir", type=str, default="data")
    parser.add_argument("--output_dir", type=str, default="labeled")
    parser.add_argument("--window", type=int, default=60)
    parser.add_argument("--horizon", type=int, default=30)
    parser.add_argument("--tp_multiplier", type=float, default=1.8)
    parser.add_argument("--sl_multiplier", type=float, default=1.2)
    parser.add_argument("--min_vol_floor", type=float, default=1e-5, help="Floor for tiny volatility regimes")
    return parser.parse_args()


def compute_intraday_trailing_vol(df: pd.DataFrame, window: int) -> pd.DataFrame:
    df = df.sort_values(["TradeDate", "DateTime"]).copy()

    df["TrailingVol"] = (
        df.groupby("TradeDate")["LogReturn"]
        .transform(lambda s: s.rolling(window=window, min_periods=window).std().shift(1))
    )
=======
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
>>>>>>> 358e3a8db3390303f8fc05b143ddc3c80a21c015

    return df


<<<<<<< HEAD
def label_one_day(day_df: pd.DataFrame, horizon: int, tp_multiplier: float, sl_multiplier: float, min_vol_floor: float):
    """
    Label using CLOSE-only path:
    future_cum_log_return = log(Close_future / Close_now)
    earliest hit wins
    """
    day_df = day_df.sort_values("DateTime").reset_index(drop=True).copy()
    closes = day_df["Close"].to_numpy(dtype=np.float64)
    vols = day_df["TrailingVol"].to_numpy(dtype=np.float64)

    labels = np.full(len(day_df), np.nan)
    tp_returns = np.full(len(day_df), np.nan)
    sl_returns = np.full(len(day_df), np.nan)
    hit_steps = np.full(len(day_df), np.nan)

    last_valid_entry = len(day_df) - horizon - 1
    if last_valid_entry <= 0:
        return day_df.assign(Label=labels, TPReturn=tp_returns, SLReturn=sl_returns, HitStep=hit_steps)

    for i in range(len(day_df)):
        vol = vols[i]
        if i >= len(day_df) - horizon:
            continue
        if not np.isfinite(vol):
            continue

        vol = max(vol, min_vol_floor)
        tp = tp_multiplier * vol
        sl = sl_multiplier * vol

        future_closes = closes[i + 1:i + horizon + 1]
        if len(future_closes) == 0:
            continue

        future_log_rets = np.log(future_closes / closes[i])

        tp_idx = np.where(future_log_rets >= tp)[0]
        sl_idx = np.where(future_log_rets <= -sl)[0]

        tp_returns[i] = tp
        sl_returns[i] = sl

        if len(tp_idx) == 0 and len(sl_idx) == 0:
            labels[i] = 1  # HOLD
            hit_steps[i] = horizon
        elif len(tp_idx) > 0 and (len(sl_idx) == 0 or tp_idx[0] < sl_idx[0]):
            labels[i] = 2  # BUY / long edge
            hit_steps[i] = int(tp_idx[0] + 1)
        elif len(sl_idx) > 0 and (len(tp_idx) == 0 or sl_idx[0] < tp_idx[0]):
            labels[i] = 0  # SELL / short edge
            hit_steps[i] = int(sl_idx[0] + 1)
        else:
            labels[i] = 1
            hit_steps[i] = horizon

    day_df["Label"] = labels
    day_df["TPReturn"] = tp_returns
    day_df["SLReturn"] = sl_returns
    day_df["HitStep"] = hit_steps
    return day_df


def process_file(csv_file: Path, out_file: Path, args):
    df = pd.read_csv(csv_file)
    df["DateTime"] = pd.to_datetime(df["DateTime"])
    df["TradeDate"] = pd.to_datetime(df["TradeDate"]).dt.date

    df = compute_intraday_trailing_vol(df, args.window)

    parts = []
    for _, day_df in df.groupby("TradeDate", sort=True):
        parts.append(
            label_one_day(
                day_df,
                horizon=args.horizon,
                tp_multiplier=args.tp_multiplier,
                sl_multiplier=args.sl_multiplier,
                min_vol_floor=args.min_vol_floor
            )
        )

    out = pd.concat(parts, ignore_index=True)
    out = out.dropna(subset=["Label"]).copy()
    out["Label"] = out["Label"].astype(int)
    out.to_csv(out_file, index=False)

    vc = out["Label"].value_counts().sort_index()
    logger.info(
        "%s -> rows=%d | SELL=%d HOLD=%d BUY=%d",
        csv_file.name,
        len(out),
        int(vc.get(0, 0)),
        int(vc.get(1, 0)),
        int(vc.get(2, 0)),
    )


def process_split(split_name: str, args):
    in_dir = Path(args.input_dir) / split_name
    out_dir = Path(args.output_dir) / split_name
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted([f for f in in_dir.glob("*.csv") if not f.name.startswith("_")])
    if not files:
        logger.warning("No files in %s", in_dir)
        return

    for csv_file in files:
        try:
            process_file(csv_file, out_dir / csv_file.name, args)
        except Exception as exc:
            logger.error("Failed %s: %s", csv_file.name, exc)

    # split stats
    frames = []
    for f in out_dir.glob("*.csv"):
        frames.append(pd.read_csv(f, usecols=["Label", "TrailingVol"]))
    if frames:
        all_df = pd.concat(frames, ignore_index=True)
        vc = all_df["Label"].value_counts().sort_index()
        stats = {
            "split": split_name,
            "rows": len(all_df),
            "sell_count": int(vc.get(0, 0)),
            "hold_count": int(vc.get(1, 0)),
            "buy_count": int(vc.get(2, 0)),
            "trailing_vol_mean": float(all_df["TrailingVol"].mean()),
            "trailing_vol_std": float(all_df["TrailingVol"].std()),
        }
        pd.DataFrame([stats]).to_csv(out_dir / "_label_summary.csv", index=False)


def main(args):
    for split in ["train", "val", "test"]:
        logger.info("Processing split: %s", split)
        process_split(split, args)
    logger.info("Done")


if __name__ == "__main__":
    main(parse_args())
=======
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
>>>>>>> 358e3a8db3390303f8fc05b143ddc3c80a21c015
