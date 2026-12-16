"""One-time migration: old per-day chain files -> one parquet per ticker.

Reads the legacy layout

    data/chains/ticker=XXX/date=YYYY-MM-DD.parquet     (one file per ticker per day)

and writes the new per-ticker market-data files

    data/market/XXX.parquet                            (every day in one file)

Each day's rows get a ``date`` column and the underlying price columns
(``underlying_spot`` is filled from that day's feature row when one exists;
``--fetch-prices`` additionally pulls the daily OHLCV bars from yfinance).

Safe to re-run: if a ticker already has a market-data file, its rows win and the
legacy days are only added for dates it doesn't have yet. The legacy files are
never modified or deleted. The per-ticker ``tickets/`` folders under
data/chains are not touched (they stay in git as before).

Usage:
    python scripts/migrate_chains_to_ticker_parquet.py                 # all tickers
    python scripts/migrate_chains_to_ticker_parquet.py --tickers AAPL MSFT
    python scripts/migrate_chains_to_ticker_parquet.py --fetch-prices  # + OHLCV bars
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import date as date_cls, timedelta
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gamma_workflow import storage  # noqa: E402

logger = logging.getLogger("migrate_chains")


def legacy_tickers(chains_dir: Path) -> list[str]:
    """Tickers that have at least one legacy ``date=*.parquet`` snapshot."""
    out = []
    for d in sorted(chains_dir.glob("ticker=*")):
        if d.is_dir() and any(d.glob("date=*.parquet")):
            out.append(d.name.split("=", 1)[1])
    return out


def load_spot_map(features_dir: Path) -> dict[tuple[str, date_cls], float]:
    """(ticker, date) -> spot, from the committed per-day feature files."""
    spots: dict[tuple[str, date_cls], float] = {}
    for p in sorted(features_dir.glob("date=*.parquet")):
        d = date_cls.fromisoformat(p.stem.split("=", 1)[1])
        try:
            f = pd.read_parquet(p, columns=["ticker", "spot"])
        except Exception as e:  # a feature file without spot shouldn't stop the migration
            logger.warning("Skipping spot lookup in %s: %s", p.name, e)
            continue
        for t, s in zip(f["ticker"], f["spot"]):
            spots[(str(t), d)] = float(s) if pd.notna(s) else float("nan")
    return spots


def fetch_daily_bars(symbol: str, start: date_cls, end: date_cls) -> pd.DataFrame:
    """Raw (unadjusted) daily OHLCV for [start, end] from yfinance, indexed by date.
    Empty frame on any failure — prices are a nice-to-have for migrated history."""
    try:
        import yfinance as yf
        df = yf.Ticker(symbol).history(
            start=start.isoformat(), end=(end + timedelta(days=1)).isoformat(),
            auto_adjust=False,
        )
    except Exception as e:
        logger.warning("%s: price fetch failed: %s", symbol, e)
        return pd.DataFrame()
    if df is None or df.empty:
        return pd.DataFrame()
    df.index = pd.to_datetime(df.index.date).date
    return df.sort_index()


def build_legacy_frame(
    symbol: str,
    chains_dir: Path,
    spots: dict[tuple[str, date_cls], float],
    bars: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """All of ``symbol``'s legacy daily snapshots stacked into one long frame."""
    frames = []
    for p in sorted((chains_dir / f"ticker={symbol}").glob("date=*.parquet")):
        d = date_cls.fromisoformat(p.stem.split("=", 1)[1])
        try:
            day = pd.read_parquet(p)
        except Exception as e:
            logger.warning("%s: unreadable snapshot %s skipped: %s", symbol, p.name, e)
            continue
        if day.empty:
            continue
        day = storage.normalize_market_frame(day)
        day.insert(0, storage.MARKET_DATE_COLUMN, d)
        day["underlying_spot"] = spots.get((symbol, d), float("nan"))
        # Latest bar on or before d (a Saturday snapshot gets Friday's bar),
        # at most 5 calendar days old — same rule as the daily run.
        bar, bar_day = None, None
        if bars is not None and not bars.empty:
            prior = [b for b in bars.index if b <= d]
            if prior and (d - prior[-1]).days <= 5:
                bar_day = prior[-1]
                bar = bars.loc[bar_day]
        day[storage.UNDERLYING_BAR_DATE] = pd.Series([bar_day] * len(day), index=day.index, dtype="object")
        for src, dst in (("Open", "underlying_open"), ("High", "underlying_high"),
                         ("Low", "underlying_low"), ("Close", "underlying_close"),
                         ("Volume", "underlying_volume")):
            day[dst] = float(bar[src]) if bar is not None and src in bar.index else float("nan")
        frames.append(day)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def migrate_ticker(
    symbol: str,
    chains_dir: Path,
    spots: dict[tuple[str, date_cls], float],
    fetch_prices: bool = False,
) -> tuple[str, int, int]:
    """Migrate one ticker. Returns (symbol, legacy days added, total days stored)."""
    bars = None
    if fetch_prices:
        dates = [date_cls.fromisoformat(p.stem.split("=", 1)[1])
                 for p in (chains_dir / f"ticker={symbol}").glob("date=*.parquet")]
        if dates:
            bars = fetch_daily_bars(symbol, min(dates) - timedelta(days=7), max(dates))

    legacy = build_legacy_frame(symbol, chains_dir, spots, bars)
    if legacy.empty:
        return symbol, 0, 0

    existing = storage.read_market_data(symbol)
    if existing is not None and not existing.empty:
        have = set(existing[storage.MARKET_DATE_COLUMN])
        legacy = legacy[~legacy[storage.MARKET_DATE_COLUMN].isin(have)]
        combined = pd.concat(
            [storage.normalize_market_frame(existing), legacy], ignore_index=True
        )
    else:
        combined = legacy

    added = legacy[storage.MARKET_DATE_COLUMN].nunique() if not legacy.empty else 0
    if added:
        storage.write_market_data(symbol, combined)
    return symbol, int(added), int(combined[storage.MARKET_DATE_COLUMN].nunique())


def _worker(args):
    symbol, chains_dir, market_dir, spots, fetch_prices = args
    storage.MARKET_DIR = market_dir  # child processes re-import storage
    return migrate_ticker(symbol, chains_dir, spots, fetch_prices)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tickers", nargs="*", help="only these tickers (default: all legacy tickers)")
    ap.add_argument("--chains-dir", type=Path, default=storage.CHAINS_DIR)
    ap.add_argument("--features-dir", type=Path, default=storage.FEATURES_DIR)
    ap.add_argument("--dest", type=Path, default=storage.MARKET_DIR,
                    help="where to write <TICKER>.parquet (default: data/market)")
    ap.add_argument("--fetch-prices", action="store_true",
                    help="also pull daily OHLCV bars from yfinance (one call per ticker)")
    ap.add_argument("--workers", type=int, default=4,
                    help="parallel processes (forced to 1 with --fetch-prices)")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    storage.MARKET_DIR = args.dest

    tickers = args.tickers or legacy_tickers(args.chains_dir)
    if not tickers:
        logger.error("No legacy chain snapshots found under %s", args.chains_dir)
        return 1
    spots = load_spot_map(args.features_dir)
    logger.info("Migrating %d tickers from %s -> %s", len(tickers), args.chains_dir, args.dest)

    t0 = time.time()
    results = []
    if args.fetch_prices or args.workers <= 1:
        for i, t in enumerate(tickers):
            if i and args.fetch_prices:
                time.sleep(1.0)  # be polite to Yahoo
            results.append(migrate_ticker(t, args.chains_dir, spots, args.fetch_prices))
    else:
        # Hand each worker only its own ticker's spots (not the whole map).
        jobs = [
            (t, args.chains_dir, args.dest,
             {k: v for k, v in spots.items() if k[0] == t}, False)
            for t in tickers
        ]
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            results = list(ex.map(_worker, jobs, chunksize=8))

    added_days = sum(r[1] for r in results)
    files = [storage.market_data_path(r[0]) for r in results if r[2]]
    size_mb = sum(f.stat().st_size for f in files if f.exists()) / 1e6
    logger.info(
        "Done in %.0fs: %d ticker files, %d ticker-days added, %.1f MB total",
        time.time() - t0, len(files), added_days, size_mb,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
