"""Partitioned-parquet storage.

Layout:
    data/features/date=YYYY-MM-DD.parquet   one row per ticker, full feature vector
    data/signals/date=YYYY-MM-DD.parquet    one row per fired signal
    data/rates/dgs3mo.parquet               appended daily, single file (small)
    data/market/<TICKER>.parquet            one file per ticker: every day's option
                                            chain + underlying price (kept in a
                                            GitHub release, not in git)
    data/tickets/YYYY-MM-DD_TICKER_PLAYBOOK.md  human-readable trade tickets

Design notes:
- Per-date partitioning (not per-ticker-per-date) keeps file count low while letting
  us load a single day's snapshot cheaply. Forward-return backfills read a window of
  date files, append the realized return column, and rewrite — atomic via temp file.
- All writes are idempotent: writing the same date twice overwrites.
"""
from __future__ import annotations
from pathlib import Path
from datetime import date as date_cls
import logging
import math
import pandas as pd

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
FEATURES_DIR = DATA_DIR / "features"
SIGNALS_DIR = DATA_DIR / "signals"
TICKETS_DIR = DATA_DIR / "tickets"
RATES_DIR = DATA_DIR / "rates"


def _ensure_dirs() -> None:
    for d in (FEATURES_DIR, SIGNALS_DIR, TICKETS_DIR, RATES_DIR):
        d.mkdir(parents=True, exist_ok=True)


def _date_path(base: Path, d: date_cls) -> Path:
    return base / f"date={d.isoformat()}.parquet"


def write_features(df: pd.DataFrame, d: date_cls) -> Path:
    """Write the full day's feature frame (one row per ticker). Overwrites."""
    _ensure_dirs()
    if "ticker" not in df.columns:
        raise ValueError("features frame must have a 'ticker' column")
    path = _date_path(FEATURES_DIR, d)
    df.to_parquet(path, index=False)
    return path


def read_features(d: date_cls) -> pd.DataFrame | None:
    path = _date_path(FEATURES_DIR, d)
    return pd.read_parquet(path) if path.exists() else None


def read_previous_tech_recs(
    asof: date_cls, max_back_days: int = 7
) -> tuple[dict[str, str], date_cls | None]:
    """Return each ticker's most recent ``tech_recommendation`` from runs strictly
    before ``asof``, plus the date of the newest earlier run found.

    Runs are dated Tuesday to Saturday (each covers the prior trading day), so the
    run before a Tuesday run is the Saturday run, three days back. Looking back
    exactly one calendar day found nothing on Tuesdays, which reset every rating
    to HOLD. Instead we walk back day by day, up to ``max_back_days`` calendar
    days (the same window ``read_chain_snapshot`` uses), and keep the newest
    rating seen for each ticker. A ticker missing from the latest run (for
    example, a failed data fetch) keeps its rating from the run before that.
    """
    from datetime import timedelta
    recs: dict[str, str] = {}
    newest: date_cls | None = None
    for back in range(1, max_back_days + 1):
        d = asof - timedelta(days=back)
        df = read_features(d)
        if df is None or df.empty or "ticker" not in df.columns \
                or "tech_recommendation" not in df.columns:
            continue
        if newest is None:
            newest = d
        for ticker, val in zip(df["ticker"], df["tech_recommendation"]):
            if isinstance(ticker, str) and ticker not in recs and isinstance(val, str) and val:
                recs[ticker] = val
    return recs, newest


def read_features_range(start: date_cls, end: date_cls) -> pd.DataFrame:
    """Concatenate features across a date range. Missing dates skipped."""
    _ensure_dirs()
    frames = []
    for p in sorted(FEATURES_DIR.glob("date=*.parquet")):
        d_str = p.stem.split("=", 1)[1]
        d = date_cls.fromisoformat(d_str)
        if start <= d <= end:
            df = pd.read_parquet(p)
            df["date"] = d
            frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def write_signals(df: pd.DataFrame, d: date_cls) -> Path:
    """Write all signals fired on date d. Overwrites."""
    _ensure_dirs()
    path = _date_path(SIGNALS_DIR, d)
    df.to_parquet(path, index=False)
    return path


def read_signals(d: date_cls) -> pd.DataFrame | None:
    path = _date_path(SIGNALS_DIR, d)
    return pd.read_parquet(path) if path.exists() else None


def write_ticket(d: date_cls, ticker: str, playbook: str, content: str) -> Path:
    """Persist a markdown trade ticket. Filename: YYYY-MM-DD_TICKER_PLAYBOOK.md."""
    _ensure_dirs()
    path = TICKETS_DIR / f"{d.isoformat()}_{ticker}_{playbook}.md"
    path.write_text(content)
    return path


# ---- Open positions (Stage 8) ----------------------------------------------
# Minimal JSON store the PM maintains. Each position is a dict; see stage8 for
# the expected schema. This is intentionally simple — there's no execution layer,
# so positions are entered/closed by the PM and this file just tracks state.
POSITIONS_PATH = DATA_DIR / "positions.json"


def read_positions() -> list[dict]:
    """Return the list of open positions, or [] if none recorded."""
    import json
    if not POSITIONS_PATH.exists():
        return []
    try:
        return json.loads(POSITIONS_PATH.read_text())
    except Exception:
        return []


def write_positions(positions: list[dict]) -> Path:
    """Overwrite the positions file."""
    import json
    _ensure_dirs()
    POSITIONS_PATH.write_text(json.dumps(positions, indent=2, default=str))
    return POSITIONS_PATH


# ---- Option-chain snapshots (Stage 4 OI-delta needs yesterday's chain) ------
CHAINS_DIR = DATA_DIR / "chains"
UPWARD_WATCHLIST_DIR   = DATA_DIR / "Upward-Watchlist"
DOWNWARD_WATCHLIST_DIR = DATA_DIR / "Downward-Watchlist"


def write_techsignal_ticket(symbol: str, d: date_cls, content: str) -> Path:
    """Persist a Stage 5.5 technical-signal ticket per ticker.

    Path: data/chains/ticker=XXX/tickets/YYYY-MM-DD_XXX_techsignal.md
    """
    ticket_dir = CHAINS_DIR / f"ticker={symbol}" / "tickets"
    ticket_dir.mkdir(parents=True, exist_ok=True)
    path = ticket_dir / f"{d.isoformat()}_{symbol}_techsignal.md"
    path.write_text(content)
    return path


def write_watchlist_ticket(symbol: str, d: date_cls, content: str, direction: str) -> Path:
    """Persist a tech-signal ticket in the appropriate watchlist directory.

    direction: "upward" or "downward"
    Path: data/{Upward,Downward}-Watchlist/YYYY-MM-DD/YYYY-MM-DD_XXX_techsignal.md
    """
    base = UPWARD_WATCHLIST_DIR if direction == "upward" else DOWNWARD_WATCHLIST_DIR
    day_dir = base / d.isoformat()
    day_dir.mkdir(parents=True, exist_ok=True)
    path = day_dir / f"{d.isoformat()}_{symbol}_techsignal.md"
    path.write_text(content)
    return path


# ---- Tech-signal ticket log (append-only, long-term assessment) -------------
# A single parquet that accumulates every day's tech-signal tickets — the same
# content written to the per-ticker <date>_<ticker>_techsignal.md files — so the
# full history lives in one queryable table that just keeps growing. Each row is
# one ticket: its date/ticker/recommendation/score/watchlist plus the complete
# markdown body. Writes are idempotent per date (re-running a day replaces that
# day's rows rather than duplicating them) and atomic via a temp file.
#
# The path is derived from DATA_DIR at call time (not cached in a constant) so a
# test that monkeypatches DATA_DIR redirects it too, like the other stores.
TECHSIGNAL_LOG_NAME = "techsignal_log.parquet"

TECHSIGNAL_LOG_COLUMNS = [
    "date", "ticker", "recommendation", "score", "watchlist", "content",
]


def techsignal_log_path() -> Path:
    """Location of the growing tech-signal ticket log (``data/techsignal_log.parquet``)."""
    return DATA_DIR / TECHSIGNAL_LOG_NAME


def append_techsignal_log(records: list[dict], d: date_cls) -> Path | None:
    """Append the day's tech-signal ticket rows to the growing parquet log.

    ``records`` is a list of dicts with the keys in :data:`TECHSIGNAL_LOG_COLUMNS`
    (``date`` as an ISO string). Any existing rows for date ``d`` are replaced
    first, so a same-day re-run overwrites rather than duplicates. Returns the log
    path, or None if ``records`` is empty. The write is atomic (temp file + os
    replace) so a crash mid-write can't corrupt the accumulated history.
    """
    if not records:
        return None
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame(records, columns=TECHSIGNAL_LOG_COLUMNS)

    path = techsignal_log_path()
    if path.exists():
        existing = pd.read_parquet(path)
        if "date" in existing.columns:
            existing = existing[existing["date"] != d.isoformat()]
        combined = pd.concat([existing, new], ignore_index=True)
    else:
        combined = new

    tmp = path.with_suffix(".parquet.tmp")
    combined.to_parquet(tmp, index=False)
    tmp.replace(path)  # atomic on the same filesystem
    logger.info("Tech-signal log now %d rows (+%d for %s)", len(combined), len(new), d)
    return path


def read_techsignal_log() -> pd.DataFrame:
    """Return the full accumulated tech-signal ticket log (empty frame if none)."""
    path = techsignal_log_path()
    if path.exists():
        return pd.read_parquet(path)
    return pd.DataFrame(columns=TECHSIGNAL_LOG_COLUMNS)


def _chain_path(symbol: str, d: date_cls) -> Path:
    """Legacy (pre-consolidation) location of one day's chain snapshot.

    Only read as a fallback now; new snapshots go to the per-ticker market-data
    file (see :func:`market_data_path`)."""
    return CHAINS_DIR / f"ticker={symbol}" / f"date={d.isoformat()}.parquet"


# ---- Per-ticker market-data store (options chains + underlying price) -------
# ONE parquet file per ticker, ``data/market/<TICKER>.parquet``, holding every
# day's refined option chain for that ticker plus the underlying's price for the
# day. This replaces the old one-file-per-ticker-per-day layout
# (``data/chains/ticker=XXX/date=YYYY-MM-DD.parquet``), which produced ~500 new
# files a day and made the git repo balloon.
#
# Row layout (long format): one row per option contract per day.
#   date                 the EOD run date the snapshot belongs to
#   <chain columns>      exactly what the engine's refined chain carries
#                        (contractSymbol, strike, oi, iv, is_call, expiry_str, T, ...)
#   underlying_spot      the spot price the pipeline used that day
#   underlying_open/high/low/close/volume
#                        the underlying's latest daily bar as of that date (NaN
#                        when no bar was available)
#   underlying_bar_date  the session that bar belongs to (a Saturday run stores
#                        Friday's bar)
# The underlying_* values repeat on every row of a day; parquet's run-length /
# dictionary encoding stores that repetition almost for free.
#
# The folder is NOT committed to git. The GitHub Action downloads it from the
# repo's "market-data" release before the run and uploads it back afterwards
# (scripts/market_data_release.py). Writes are idempotent per date (re-running a
# day replaces that day's rows) and atomic (temp file + os.replace).
#
# The directory is looked up at call time so tests can monkeypatch MARKET_DIR.
MARKET_DIR = DATA_DIR / "market"

MARKET_DATE_COLUMN = "date"
UNDERLYING_BAR_DATE = "underlying_bar_date"
UNDERLYING_COLUMNS = [
    "underlying_spot",
    "underlying_open",
    "underlying_high",
    "underlying_low",
    "underlying_close",
    "underlying_volume",
]

# Older daily snapshots were written with drifting dtypes (oi/volume as int64 or
# float64, lastTradeDate in ms or us, strings as string/large_string). One file
# needs one schema, so everything is coerced to these on write.
_FLOAT_COLUMNS = [
    "strike", "lastPrice", "bid", "ask", "change", "percentChange",
    "volume", "oi", "iv", "T", *UNDERLYING_COLUMNS,
]
_STRING_COLUMNS = ["contractSymbol", "contractSize", "currency", "expiry_str"]
_BOOL_COLUMNS = ["inTheMoney", "is_call"]


def market_data_path(symbol: str) -> Path:
    """Location of ``symbol``'s consolidated market-data file."""
    return MARKET_DIR / f"{symbol}.parquet"


def normalize_market_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce a chain / market-data frame to the store's fixed column types.

    Unknown columns pass through untouched. The ``date`` column (if present)
    becomes a plain ``datetime.date`` so parquet stores it as date32."""
    out = df.copy()
    for c in _FLOAT_COLUMNS:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce").astype("float64")
    for c in _STRING_COLUMNS:
        if c in out.columns:
            out[c] = out[c].astype("string")
    for c in _BOOL_COLUMNS:
        if c in out.columns:
            out[c] = out[c].astype("boolean").fillna(False).astype(bool)
    if "lastTradeDate" in out.columns:
        out["lastTradeDate"] = pd.to_datetime(out["lastTradeDate"], utc=True, errors="coerce").astype(
            "datetime64[us, UTC]"
        )
    for c in (MARKET_DATE_COLUMN, UNDERLYING_BAR_DATE):
        if c in out.columns:
            ts = pd.to_datetime(out[c])
            out[c] = ts.dt.date.astype(object).where(ts.notna(), None)
    return out


def write_market_data(symbol: str, df: pd.DataFrame) -> Path:
    """Atomically replace ``symbol``'s market-data file with ``df``.

    ``df`` must have a ``date`` column. Rows are sorted by date (stable, so the
    chain's own row order is kept within a day)."""
    if MARKET_DATE_COLUMN not in df.columns:
        raise ValueError("market-data frame must have a 'date' column")
    MARKET_DIR.mkdir(parents=True, exist_ok=True)
    out = normalize_market_frame(df)
    out = out.sort_values(MARKET_DATE_COLUMN, kind="stable").reset_index(drop=True)
    cols = [MARKET_DATE_COLUMN] + [c for c in out.columns if c != MARKET_DATE_COLUMN]
    path = market_data_path(symbol)
    tmp = path.with_suffix(".parquet.tmp")
    out[cols].to_parquet(tmp, index=False, compression="zstd")
    tmp.replace(path)  # atomic on the same filesystem
    return path


def read_market_data(
    symbol: str,
    start: date_cls | None = None,
    end: date_cls | None = None,
) -> pd.DataFrame | None:
    """Return ``symbol``'s stored chain + price rows, optionally limited to
    ``start <= date <= end``. None if the ticker has no market-data file."""
    path = market_data_path(symbol)
    if not path.exists():
        return None
    filters = []
    if start is not None:
        filters.append((MARKET_DATE_COLUMN, ">=", start))
    if end is not None:
        filters.append((MARKET_DATE_COLUMN, "<=", end))
    df = pd.read_parquet(path, filters=filters or None)
    if MARKET_DATE_COLUMN in df.columns:
        df[MARKET_DATE_COLUMN] = pd.to_datetime(df[MARKET_DATE_COLUMN]).dt.date
    return df


def write_chain_snapshot(
    symbol: str,
    d: date_cls,
    chain: pd.DataFrame,
    underlying: dict | None = None,
) -> Path:
    """Persist the day's refined chain (and the underlying's price) into the
    ticker's market-data file so tomorrow's run can compute OI deltas.

    ``underlying`` may carry any of :data:`UNDERLYING_COLUMNS` (missing ones are
    stored as NaN) plus ``underlying_bar_date``. Any rows already stored for date ``d`` are replaced, so a
    same-day re-run overwrites rather than duplicates."""
    day = chain.copy()
    day.insert(0, MARKET_DATE_COLUMN, d)
    underlying = underlying or {}
    for c in UNDERLYING_COLUMNS:
        v = underlying.get(c, float("nan"))
        try:
            day[c] = float(v)
        except (TypeError, ValueError):
            day[c] = float("nan")
    day[UNDERLYING_BAR_DATE] = pd.Series([underlying.get(UNDERLYING_BAR_DATE)] * len(day),
                                         index=day.index, dtype="object")

    existing = read_market_data(symbol)
    if existing is not None and not existing.empty:
        existing = existing[existing[MARKET_DATE_COLUMN] != d]
        frames = [normalize_market_frame(existing), normalize_market_frame(day)]
        combined = pd.concat([f for f in frames if not f.empty], ignore_index=True)
    else:
        combined = day
    return write_market_data(symbol, combined)


def _strip_market_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Drop the store-only columns so callers see the chain exactly as before."""
    drop = [c for c in (MARKET_DATE_COLUMN, UNDERLYING_BAR_DATE, *UNDERLYING_COLUMNS)
            if c in df.columns]
    return df.drop(columns=drop).reset_index(drop=True)


def read_chain_snapshot(symbol: str, asof: date_cls) -> pd.DataFrame | None:
    """Return the most recent chain snapshot strictly before `asof`, or None.

    We look back up to 7 calendar days to skip weekends/holidays. The per-ticker
    market-data file is checked first; the old one-file-per-day layout is still
    read as a fallback so un-migrated history keeps working."""
    from datetime import timedelta
    window_start = asof - timedelta(days=7)
    window_end = asof - timedelta(days=1)

    try:
        stored = read_market_data(symbol, start=window_start, end=window_end)
    except Exception as e:
        logger.warning("Failed to read market-data file for %s: %s", symbol, e)
        stored = None
    if stored is not None and not stored.empty:
        latest = max(stored[MARKET_DATE_COLUMN])
        return _strip_market_columns(stored[stored[MARKET_DATE_COLUMN] == latest])

    # Legacy fallback: data/chains/ticker=XXX/date=YYYY-MM-DD.parquet
    for back in range(1, 8):
        p = _chain_path(symbol, asof - timedelta(days=back))
        if p.exists():
            return pd.read_parquet(p)

    logger.warning(
        "No prior chain snapshot for %s within 7 days before %s; OI-delta will be NaN.",
        symbol, asof,
    )
    return None


# ---- Fundamentals evolution cache (Stage 5.5, Feature 3) --------------------
# Append-only, dated snapshots of the fundamental/analyst scalar payloads — but a
# new snapshot is written ONLY when the payload differs from the latest cached one.
# Two independent buckets ("financials" and "analyst") so a change in analyst
# coverage doesn't rewrite the (unchanged) financials, and vice versa. Stored as
# JSON (small flat dicts, like positions.json) and kept forever until the PM
# deletes them. This versioned history is the substrate the next Stage 5.5 build
# uses to narrate how analyst views have evolved.
FUNDAMENTALS_DIR = DATA_DIR / "fundamentals"


def _fund_dir(symbol: str, bucket: str) -> Path:
    return FUNDAMENTALS_DIR / f"ticker={symbol}" / bucket


def read_latest_fundamentals(symbol: str, bucket: str) -> dict | None:
    """Most recent cached payload for (symbol, bucket), or None if none stored."""
    import json
    d = _fund_dir(symbol, bucket)
    if not d.exists():
        return None
    files = sorted(d.glob("date=*.json"))
    if not files:
        return None
    try:
        return json.loads(files[-1].read_text())
    except Exception as e:
        logger.warning("Failed to read fundamentals cache %s/%s: %s", symbol, bucket, e)
        return None


def _payloads_equal(a: dict, b: dict) -> bool:
    """Dict equality with NaN==NaN (so an all-NaN refetch doesn't churn the cache)."""
    if a is None or b is None:
        return False
    if set(a.keys()) != set(b.keys()):
        return False
    for k in a:
        va, vb = a[k], b[k]
        if isinstance(va, float) and isinstance(vb, float) and math.isnan(va) and math.isnan(vb):
            continue
        if va != vb:
            return False
    return True


def append_fundamentals_if_changed(symbol: str, bucket: str, payload: dict, d: date_cls) -> bool:
    """Write a dated snapshot for (symbol, bucket) only if `payload` differs from the
    latest cached one. Returns True if a new snapshot was written, else False."""
    import json
    latest = read_latest_fundamentals(symbol, bucket)
    if _payloads_equal(latest, payload):
        return False
    out_dir = _fund_dir(symbol, bucket)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"date={d.isoformat()}.json"
    path.write_text(json.dumps(payload, indent=2, default=str, sort_keys=True))
    logger.info("Fundamentals cache updated: %s/%s @ %s", symbol, bucket, d)
    return True


# ---- Fundamentals freshness snapshot (TTL gate for the network fetch) -------
# Distinct from the evolution cache above: that one is append-on-change history,
# so its newest file reflects the last time the values *changed* — useless for a
# "have we fetched recently?" check (values that hold steady for a month would
# look stale and trigger a needless refetch). This snapshot records the last
# *fetch* date plus the full computed scalar set, so run_eod can (a) decide
# whether the TTL has lapsed and (b) reuse the scalars on skip days without
# touching the network. One file per ticker, overwritten on each real fetch.

def _fund_snapshot_path(symbol: str) -> Path:
    return FUNDAMENTALS_DIR / f"ticker={symbol}" / "snapshot.json"


def read_fundamentals_snapshot(symbol: str) -> dict | None:
    """Return {"asof": "YYYY-MM-DD", "scalars": {...}} for the last fetch, or None."""
    import json
    p = _fund_snapshot_path(symbol)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception as e:
        logger.warning("Failed to read fundamentals snapshot for %s: %s", symbol, e)
        return None


def write_fundamentals_snapshot(symbol: str, d: date_cls, scalars: dict) -> Path:
    """Record the fetch date + computed scalar set for `symbol`. Overwrites."""
    import json
    p = _fund_snapshot_path(symbol)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {"asof": d.isoformat(), "scalars": scalars}
    p.write_text(json.dumps(payload, indent=2, default=str, sort_keys=True))
    return p


# ---- Earnings-date cache (Stage 1, TTL gate for Ticker.calendar) ------------
# Earnings dates move at roughly a quarterly cadence, so pulling Ticker.calendar
# every day for every ticker is wasted network. We persist the last fetched
# earnings date per ticker here; Stage 1 refreshes only after the TTL lapses.
# Tracked in data/ so it survives the Action's ephemeral runner like other caches.
EARNINGS_DIR = DATA_DIR / "earnings"


def read_earnings_cache(symbol: str) -> dict | None:
    """Return {"fetched": "YYYY-MM-DD", "earnings_date": "YYYY-MM-DD"|None}, or None."""
    import json
    p = EARNINGS_DIR / f"{symbol}.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except Exception as e:
        logger.warning("Failed to read earnings cache for %s: %s", symbol, e)
        return None


def write_earnings_cache(symbol: str, fetched: date_cls, earnings_date: date_cls | None) -> Path:
    """Record the fetch date and resolved next-earnings date for `symbol`. Overwrites."""
    import json
    EARNINGS_DIR.mkdir(parents=True, exist_ok=True)
    p = EARNINGS_DIR / f"{symbol}.json"
    payload = {
        "fetched": fetched.isoformat(),
        "earnings_date": earnings_date.isoformat() if earnings_date is not None else None,
    }
    p.write_text(json.dumps(payload, indent=2))
    return p
