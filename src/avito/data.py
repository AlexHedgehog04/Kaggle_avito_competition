"""Data loading and a small sample for fast runs.

Usage:
    python -m avito.data make-sample --frac 0.05
"""

import argparse

import pandas as pd

from avito.paths import RAW_DIR, SAMPLE_DIR

SEED = 42


def load(name: str, sample: bool = False, **read_csv_kwargs) -> pd.DataFrame:
    """Read train/test from data/raw (or Kaggle input), or from data/sample."""
    if sample:
        return pd.read_parquet(SAMPLE_DIR / f"{name}.parquet")
    return pd.read_csv(RAW_DIR / f"{name}.csv", **read_csv_kwargs)


def make_sample(frac: float) -> None:
    """Save a random fraction of train and test to data/sample/*.parquet."""
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    for name in ("train", "test"):
        df = load(name, parse_dates=["activation_date"])
        part = df.sample(frac=frac, random_state=SEED)
        part.to_parquet(SAMPLE_DIR / f"{name}.parquet", index=False)
        print(f"{name}: {len(df):,} rows -> sample {len(part):,} rows")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("make-sample")
    p.add_argument("--frac", type=float, default=0.05)
    args = parser.parse_args()
    if args.command == "make-sample":
        make_sample(args.frac)


if __name__ == "__main__":
    main()
