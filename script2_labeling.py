"""
script2_labeling.py

Improved labeling:
- trailing volatility computed INTRADAY only
- uses .shift(1)
- labels based on future CLOSE path only
- no day crossing
- stores target TP/SL return thresholds
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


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

    return df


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