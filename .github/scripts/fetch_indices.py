"""Download eight global equity index series from Yahoo Finance and pack them into a zip.

Every index is written as one CSV (Date, Open, High, Low, Close, Volume) into a
temporary directory, and that directory is zipped into a single archive whose
name carries the UTC run timestamp. The script is meant to be executed by the
GitHub Actions workflow in .github/workflows/fetch.yml; it has no dependency on
any repository path layout, so it can also be run locally for a dry run.

Network access to Yahoo Finance is required. The runner must therefore be one
that can reach query1.finance.yahoo.com (GitHub-hosted runners can).
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

try:
    import yfinance as yf
except ImportError:  # pragma: no cover - dependency is installed by the workflow
    yf = None


# --- Configuration -----------------------------------------------------------
# Ticker -> file stem. The stems are used verbatim as CSV file names inside the
# archive, so they are kept ASCII-only to avoid encoding issues on Windows.
INDICES: dict[str, str] = {
    "^HSI": "HSI",
    "^GSPC": "GSPC",
    "^IXIC": "IXIC",
    "^N225": "N225",
    "^KS11": "KS11",
    "^GDAXI": "GDAXI",
    "^FCHI": "FCHI",
    "^FTSE": "FTSE",
}

COLUMNS = ["Date", "Open", "High", "Low", "Close", "Volume"]
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/125.0 Safari/537.36"
)
LOOKBACK_DAYS = 30          # buffer so the requested window always includes the last trading day
MAX_ATTEMPTS = 4
BACKOFF_SECONDS = 6
REQUEST_TIMEOUT = 30


# --- Small utilities ---------------------------------------------------------
def log(message: str) -> None:
    print(f"[{dt.datetime.now(dt.timezone.utc):%H:%M:%S}Z] {message}", flush=True)


def fetch_url(url: str, timeout: int = REQUEST_TIMEOUT) -> bytes:
    """GET a URL with a browser-like User-Agent.

    Yahoo answers 403 to the default urllib agent, so the header cannot be
    omitted. Errors are returned to the caller as exceptions on purpose: the
    retry logic decides whether a failure is worth repeating.
    """
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def check_yahoo_reachable() -> None:
    """Fail fast when the runner has no route to Yahoo Finance.

    Without this probe the run would burn through every retry and only then
    report eight identical timeouts, which makes the log hard to read.
    """
    probe = "https://query1.finance.yahoo.com/v8/finance/chart/%5EGSPC?range=1d&interval=1d"
    try:
        fetch_url(probe, timeout=15)
    except Exception as exc:  # noqa: BLE001 - any network error means "not reachable"
        raise SystemExit(
            f"ERROR: Yahoo Finance is not reachable from this runner ({exc}). "
            "A GitHub-hosted runner is required."
        ) from exc
    log("Yahoo Finance endpoint reachable")


# --- Download ---------------------------------------------------------------
def download_index(ticker: str, start: str, end: str) -> tuple["yf.Ticker", object]:
    """Download one ticker through yfinance and return the frame plus the object.

    Using `yf.Ticker(t).history()` instead of `yf.download` keeps the call
    sequential and makes per-ticker retries trivial. The frame keeps the
    DatetimeIndex with a timezone, which is normalised later.
    """
    obj = yf.Ticker(ticker)
    frame = obj.history(start=start, end=end, interval="1d", auto_adjust=False)
    return obj, frame


def normalise_frame(frame) -> "object":
    """Coerce a Yahoo frame into the six-column layout used by the CSV files.

    Yahoo returns either a single-level frame, a frame with a MultiIndex
    column built from (price-field, ticker), or occasionally extra columns such
    as `Dividends` and `Stock Splits`. Only the six OHLCV fields are kept.
    """
    import pandas as pd

    if isinstance(frame.columns, pd.MultiIndex):
        frame = frame.copy()
        frame.columns = frame.columns.get_level_values(0)

    missing = [c for c in COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"unexpected columns {list(frame.columns)}; missing {missing}")

    out = frame[COLUMNS].copy()
    # Yahoo timestamps carry the exchange timezone. Dropping it keeps the CSV
    # comparable across markets, at the cost of losing the offset. That trade
    # off is acceptable for daily bars.
    if out.index.tz is not None:
        out.index = out.index.tz_localize(None)
    out.index = out.index.normalize()
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out


def write_csv(frame, path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index_label="Date", quoting=csv.QUOTE_MINIMAL)
    return len(frame)


# --- Pack -------------------------------------------------------------------
def pack_zip(csv_dir: Path, zip_path: Path) -> int:
    """Zip every CSV in `csv_dir` while dropping the directory structure.

    `arcname` is the bare file name, so the archive unzips to eight files in
    the current directory rather than to a nested folder.
    """
    count = 0
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for csv_file in sorted(csv_dir.glob("*.csv")):
            zf.write(csv_file, arcname=csv_file.name)
            count += 1
    return count


# --- Orchestration ----------------------------------------------------------
def run(start: str, end: str, out_dir: Path) -> tuple[Path, dict[str, int]]:
    import pandas as pd  # imported here so `--help` works without pandas

    if yf is None:
        raise SystemExit("ERROR: yfinance is not installed. Run `pip install yfinance pandas`.")

    csv_dir = out_dir / "csv"
    csv_dir.mkdir(parents=True, exist_ok=True)

    rows: dict[str, int] = {}
    failures: list[str] = []

    for ticker, stem in INDICES.items():
        target = csv_dir / f"{stem}.csv"
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                obj, frame = download_index(ticker, start, end)
                if frame is None or frame.empty:
                    # An empty frame usually means a dead ticker, not a slow
                    # network, so one retry is enough before giving up.
                    if attempt >= 2:
                        raise ValueError("empty frame returned by Yahoo")
                    log(f"{ticker}: empty frame, retrying")
                    time.sleep(BACKOFF_SECONDS)
                    continue
                normalised = normalise_frame(frame)
                rows[stem] = write_csv(normalised, target)
                log(f"{ticker}: {rows[stem]} rows -> {target.name}")
                break
            except Exception as exc:  # noqa: BLE001 - retry on anything transient
                log(f"{ticker}: attempt {attempt}/{MAX_ATTEMPTS} failed ({exc})")
                if attempt == MAX_ATTEMPTS:
                    failures.append(f"{ticker} ({exc})")
                else:
                    time.sleep(BACKOFF_SECONDS * attempt)

        time.sleep(2)  # polite spacing between tickers

    if failures:
        raise SystemExit("ERROR: failed to download: " + "; ".join(failures))

    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    zip_path = out_dir / f"index_data_{stamp}.zip"
    packed = pack_zip(csv_dir, zip_path)
    if packed != len(INDICES):
        raise SystemExit(f"ERROR: expected {len(INDICES)} CSVs in archive, found {packed}")

    # Coverage check: every file must start on or before the first trading day
    # of the requested window, otherwise Yahoo silently truncated the history.
    for stem in INDICES.values():
        frame = pd.read_csv(csv_dir / f"{stem}.csv", index_col=0, parse_dates=True)
        first = frame.index.min().to_pydatetime()
        if first > dt.datetime.strptime(start, "%Y-%m-%d") + dt.timedelta(days=7):
            raise SystemExit(
                f"ERROR: {stem}.csv starts at {first:%Y-%m-%d}, later than expected {start}; "
                "history looks truncated"
            )

    size_mb = zip_path.stat().st_size / 1024 / 1024
    log(f"archive written: {zip_path} ({size_mb:.2f} MB, {packed} files)")
    return zip_path, rows


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    today = dt.datetime.now(dt.timezone.utc).date()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--start",
        default="2015-01-01",
        help="window start, inclusive (default: 2015-01-01)",
    )
    parser.add_argument(
        "--end",
        default=(today + dt.timedelta(days=1)).isoformat(),
        help="window end, exclusive (default: tomorrow UTC)",
    )
    parser.add_argument(
        "--out-dir",
        default="dist",
        type=Path,
        help="directory that receives the CSVs and the zip (default: dist)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    check_yahoo_reachable()
    zip_path, rows = run(args.start, args.end, args.out_dir.resolve())
    log("row counts: " + ", ".join(f"{k}={v}" for k, v in sorted(rows.items())))
    log(f"archive path for downstream steps: {zip_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
