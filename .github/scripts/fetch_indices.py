#!/usr/bin/env python3
"""Download daily OHLCV history for nine global indices from Yahoo Finance
and save each one as an individual CSV file.

Only three things happen here:
  1. Download the nine tickers defined in INDICES.
  2. Normalise each frame to Date/Open/High/Low/Close/Adj_Close/Volume.
  3. Write one CSV per index into the output directory.

The defaults match download_data.py: the pull opens half a year before the
study window so the first study day already has 20/60-day rolling features,
and it closes on the last fully settled session. Keep the two files in step
or a rerun through one entry point will produce a panel of a different length
than the other.
"""

import argparse
import sys
import time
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
    # ^HS300 tracks the published CSI 300 index level directly and pays
    # essentially no dividend, so Close and Adj_Close coincide. Pulling it
    # from the same source as the other eight keeps every series on one
    # column contract and one timezone rule.
    "csi300": "^HS300",
}

# Volume is optional: index series occasionally ship without it, and a
# missing volume column must not fail the whole index.
REQUIRED_COLS = ["Date", "Open", "High", "Low", "Close"]
OUTPUT_COLS = ["Date", "Open", "High", "Low", "Close", "Adj_Close", "Volume"]

DATE_ALIASES = ("date", "index", "datetime", "time")

ATTEMPTS = 2
RETRY_SLEEP = 5


def _fetch_raw(ticker, start, end):
    """Call yfinance with a short retry loop.

    A single rate-limit or DNS hiccup should not cost us an entire index,
    so the request is retried once with a pause before giving up.
    """
    last_exc = None
    for attempt in range(1, ATTEMPTS + 1):
        try:
            raw = yf.download(
                ticker,
                start=start,
                end=end,
                auto_adjust=False,
                progress=False,
            )
            if raw is not None and not raw.empty:
                return raw
            last_exc = RuntimeError(f"{ticker}: empty dataframe")
        except Exception as exc:
            last_exc = exc
        if attempt < ATTEMPTS:
            time.sleep(RETRY_SLEEP * attempt)
    raise last_exc


def _flatten_columns(df):
    """Drop the ticker level from a MultiIndex column axis.

    Yahoo has been returning ("Close", "^GSPC") even for a single ticker,
    so only level zero carries the field name we care about.
    """
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.columns = [str(c).strip() for c in df.columns]
    return df


def _find_date_column(df, ticker):
    lookup = {str(c).strip().lower(): c for c in df.columns}
    date_col = next((lookup[a] for a in DATE_ALIASES if a in lookup), None)
    if date_col is None:
        raise RuntimeError(f"{ticker}: no date column found, got {list(df.columns)}")
    return date_col


def _normalise_dates(series):
    """Convert to tz-naive midnight timestamps without shifting the day.

    `pd.to_datetime(..., utc=True)` would reinterpret a local-midnight
    index as UTC and then strip the zone, moving the date backwards for
    positive offsets. Localising to naive first keeps the calendar day.
    """
    dates = pd.to_datetime(series)
    if getattr(dates.dt, "tz", None) is not None:
        dates = dates.dt.tz_localize(None)
    return dates.dt.normalize()


def download_one(ticker, start, end):
    """Download a single ticker and return a normalised frame.

    Yahoo may return the dates as a named index, as an unnamed index, or
    (with group_by/ticker prefixes) as a MultiIndex.  Instead of assuming
    one layout, flatten everything to plain columns first and then hunt for
    whichever column actually holds the dates.
    """
    raw = _fetch_raw(ticker, start, end)

    df = _flatten_columns(raw.copy()).reset_index()
    df = df.rename(columns={_find_date_column(df, ticker): "Date"})

    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise RuntimeError(f"{ticker}: missing columns {missing}")

    # Adj Close is what the downstream correlation uses; fall back to Close
    # when Yahoo omits it so the column contract stays stable.
    if "Adj Close" not in df.columns:
        df["Adj Close"] = df["Close"]
    df = df.rename(columns={"Adj Close": "Adj_Close"})

    if "Volume" not in df.columns:
        df["Volume"] = 0

    df = df[OUTPUT_COLS].copy()
    df["Date"] = _normalise_dates(df["Date"])
    df = df.dropna(subset=["Date"]).drop_duplicates(subset=["Date"], keep="last")
    return df.sort_values("Date").reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(
        description="Download the nine Yahoo Finance index CSVs."
    )
    parser.add_argument(
        "--start", default="2014-06-01",
        help="Start date YYYY-MM-DD (default opens half a year early so the "
             "first study day has rolling features)",
    )
    parser.add_argument(
        "--end", default="2026-12-28",
        help="End date YYYY-MM-DD (default is the last fully settled session)",
    )
    parser.add_argument(
        "--out-dir", default="data/raw",
        help="Directory to write the CSVs into; must match the artifact "
             "upload path in the workflow",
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

    print("all nine indices downloaded", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())