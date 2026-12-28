"""Download eight index histories from Yahoo Finance and write one CSV per index."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yfinance as yf

# name -> Yahoo Finance ticker; the name is also the CSV file name
INDICES: dict[str, str] = {
    "sp500": "^GSPC",
    "nasdaq": "^IXIC",
    "nikkei225": "^N225",
    "hangseng": "^HSI",
    "ftse100": "^FTSE",
    "dax": "^GDAXI",
    "cac40": "^FCHI",
    "kospi": "^KS11",
}

EXPECTED_COLUMNS = ["Date", "Open", "High", "Low", "Close", "Volume"]


def parse_args() -> argparse.Namespace:
    """Read the date range and the output directory from the command line."""
    parser = argparse.ArgumentParser(
        description="Download eight Yahoo Finance indices as eight CSV files."
    )
    parser.add_argument("--start", default="2015-01-01", help="First date, YYYY-MM-DD.")
    parser.add_argument("--end", default="2026-12-31", help="Last date, YYYY-MM-DD.")
    parser.add_argument(
        "--out-dir",
        default="data/raw",
        help="Directory that receives the eight CSV files.",
    )
    return parser.parse_args()


def download_one(name: str, ticker: str, start: str, end: str, out_dir: Path) -> Path:
    """Download one ticker and save it as <name>.csv. Raises on failure."""
    print(f"downloading {name} ({ticker}) ...")
    frame = yf.download(
        ticker,
        start=start,
        end=end,
        interval="1d",
        auto_adjust=False,
        progress=False,
    )

    if frame is None or frame.empty:
        raise RuntimeError(f"Yahoo returned no data for {ticker}")

    # Yahoo may return a MultiIndex column header; keep the field-name level.
    if hasattr(frame.columns, "levels"):
        frame.columns = frame.columns.get_level_values(0)

    missing = [c for c in EXPECTED_COLUMNS if c not in frame.columns]
    if missing:
        raise RuntimeError(f"{ticker} is missing columns: {missing}")

    frame = frame[EXPECTED_COLUMNS].copy()
    frame.index.name = "Date"

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.csv"
    frame.to_csv(path)
    print(f"saved {path} ({len(frame)} rows)")
    return path


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out_dir)
    failed: list[str] = []

    for name, ticker in INDICES.items():
        try:
            download_one(name, ticker, args.start, args.end, out_dir)
        except Exception as exc:  # keep going so one failure does not hide the rest
            print(f"ERROR: {name} ({ticker}): {exc}", file=sys.stderr)
            failed.append(name)

    if failed:
        print(f"failed indices: {failed}", file=sys.stderr)
        return 1

    print(f"downloaded {len(INDICES)} indices into {out_dir.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
