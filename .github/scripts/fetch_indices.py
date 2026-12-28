#!/usr/bin/env python3
"""Download daily OHLCV history for eight global indices from Yahoo Finance
and save each one as an individual CSV file.

Only three things happen here:
  1. Download the eight tickers defined in INDICES.
  2. Normalise each frame to Date/Open/High/Low/Close/Volume.
  3. Write one CSV per index into the output directory.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
import yfinance as yf

INDICES = {
    "sp500": "^GSPC",
    "nasdaq": "^IXIC",
    "nikkei225": "^N225",
    "hangseng": "^HSI",
    "ftse100": "^FTSE",
    "dax": "^GDAXI",
    "cac40": "^FCHI",
    "kospi": "^KS11",
}

REQUIRED_COLS = ["Date", "Open", "High", "Low", "Close", "Volume"]

DATE_ALIASES = ("date", "index", "datetime", "time")


def download_one(ticker, start, end):
    """Download a single ticker and return a normalised frame.

    Yahoo may return the dates as a named index, as an unnamed index, or
    (with group_by/ticker prefixes) as a MultiIndex.  Instead of assuming
    one layout, flatten everything to plain columns first and then hunt for
    whichever column actually holds the dates.
    """
    raw = yf.download(
        ticker,
        start=start,
        end=end,
        auto_adjust=False,
        progress=False,
    )

    if raw is None or raw.empty:
        raise RuntimeError(f"{ticker}: empty dataframe")

    df = raw.copy()

    # Yahoo has been returning a MultiIndex on the column axis, e.g.
    # ("Close", "^GSPC").  Keep the field name, drop the ticker level.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # Push the dates out of the index.  If the index had no name pandas
    # calls the new column "index", which is why the alias list below
    # accepts it.
    df = df.reset_index()
    df.columns = [str(c).strip() for c in df.columns]

    lookup = {str(c).strip().lower(): c for c in df.columns}
    date_col = next((lookup[a] for a in DATE_ALIASES if a in lookup), None)
    if date_col is None:
        raise RuntimeError(
            f"{ticker}: no date column found, got {list(df.columns)}"
        )

    df = df.rename(columns={date_col: "Date"})

    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise RuntimeError(f"{ticker}: missing columns {missing}")

    df = df[REQUIRED_COLS].copy()
    df["Date"] = pd.to_datetime(df["Date"], utc=True).dt.tz_localize(None)
    df = df.dropna(subset=["Date"]).drop_duplicates(subset=["Date"])
    df = df.sort_values("Date").reset_index(drop=True)

    return df


def main():
    parser = argparse.ArgumentParser(
        description="Download the eight Yahoo Finance index CSVs."
    )
    parser.add_argument("--start", default="2015-01-01", help="Start date YYYY-MM-DD")
    parser.add_argument("--end", default="2026-12-31", help="End date YYYY-MM-DD")
    parser.add_argument(
        "--out-dir", default="data/raw", help="Directory to write the CSVs into"
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    failed = []
    for name, ticker in INDICES.items():
        print(f"downloading {name} ({ticker}) ...", flush=True)
        try:
            df = download_one(ticker, args.start, args.end)
        except Exception as exc:  # keep going, report at the end
            print(f"ERROR: {name} ({ticker}): {exc}", flush=True)
            failed.append(name)
            continue

        path = out_dir / f"{name}.csv"
        df.to_csv(path, index=False, date_format="%Y-%m-%d")
        print(f"saved {path.name}: {len(df)} rows", flush=True)

    if failed:
        print(f"failed indices: {failed}", flush=True)
        return 1

    print("all eight indices downloaded", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
