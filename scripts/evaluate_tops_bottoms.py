"""Evaluate how well Watchtower's watchlist signals called tops and bottoms.

Bottom calls = Upward-Watchlist entries (rating moved up to BUY / STRONG_BUY).
Top calls    = Downward-Watchlist entries (rating moved down to SELL / STRONG_SELL).

Each signal is scored against real prices downloaded from Yahoo Finance and
compared with the average of every tracked stock on the same day ("the market").

Usage (run from the repo root):
    python scripts/evaluate_tops_bottoms.py              # last 4 weeks of signals
    python scripts/evaluate_tops_bottoms.py --weeks 8    # last 8 weeks
    python scripts/evaluate_tops_bottoms.py --start 2026-11-13 --end 2026-12-12
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

LOG_PATH = Path(__file__).resolve().parent.parent / "data" / "techsignal_log.parquet"
HORIZONS = (1, 3, 5, 10)   # trading days after the signal
WINDOW = 5                 # days each side used to find the "true" local low/high


def load_signals(start: str | None, end: str | None, weeks: int) -> pd.DataFrame:
    t = pd.read_parquet(LOG_PATH)
    t["d"] = pd.to_datetime(t["date"])
    t = t.sort_values(["ticker", "d"])
    # Rating at the previous run (to spot repeat signals that were already BUY).
    t["prev_run_rec"] = t.groupby("ticker")["recommendation"].shift(1)
    end_d = pd.Timestamp(end) if end else t["d"].max()
    start_d = pd.Timestamp(start) if start else end_d - pd.Timedelta(weeks=weeks) + pd.Timedelta(days=1)
    return t[(t["d"] >= start_d) & (t["d"] <= end_d)].copy()


def download_prices(tickers: list[str], first: pd.Timestamp) -> tuple[pd.DataFrame, ...]:
    print(f"Downloading prices for {len(tickers)} tickers (this can take a minute)...")
    px = yf.download(
        tickers,
        start=(first - pd.Timedelta(days=30)).date().isoformat(),
        end=(pd.Timestamp.today() + pd.Timedelta(days=1)).date().isoformat(),
        progress=False, auto_adjust=False, group_by="column", threads=True,
    )
    # Drop today's bar: while the market is open it is not a finished day.
    px = px[pd.to_datetime(px.index).normalize() < pd.Timestamp.today().normalize()]
    close, high, low = px["Close"], px["High"], px["Low"]
    close.index = pd.to_datetime(close.index)
    high.index = low.index = close.index
    return close, high, low


def score(w: pd.DataFrame, close, high, low) -> pd.DataFrame:
    days = close.index
    # A run dated D uses the close of the last trading day before D.
    w["bar"] = w["d"].map(lambda x: days[days < x].max())

    def one(r):
        tk = r["ticker"]
        if tk not in close.columns or pd.isna(r["bar"]) or pd.isna(close[tk].loc[r["bar"]]):
            return pd.Series(dtype=float)
        i = days.get_loc(r["bar"])
        c0 = close[tk].iloc[i]
        n_fwd = len(days) - 1 - i
        out = {f"r{h}": close[tk].iloc[i + h] / c0 - 1 if n_fwd >= h else np.nan for h in HORIZONS}
        if n_fwd >= WINDOW and i >= WINDOW:
            lo = low[tk].iloc[i - WINDOW:i + WINDOW + 1].min()
            hi = high[tk].iloc[i - WINDOW:i + WINDOW + 1].max()
            out["dist_low"] = c0 / lo - 1
            out["dist_high"] = 1 - c0 / hi
            out["pos"] = (c0 - lo) / (hi - lo) if hi > lo else np.nan
            out["worst_dip"] = low[tk].iloc[i + 1:i + WINDOW + 1].min() / c0 - 1
            out["best_rally"] = high[tk].iloc[i + 1:i + WINDOW + 1].max() / c0 - 1
        return pd.Series(out)

    w = pd.concat([w, w.apply(one, axis=1)], axis=1)
    for h in HORIZONS:  # return relative to the same-day average of all stocks
        w[f"x{h}"] = w[f"r{h}"] - w.groupby("d")[f"r{h}"].transform("mean")
    return w


def summary_table(g: pd.DataFrame, direction: int) -> pd.DataFrame:
    """direction=+1 for bottom calls (want price up), -1 for top calls (want price down)."""
    rows = []
    for h in HORIZONS:
        r, x = g[f"r{h}"].dropna(), g[f"x{h}"].dropna()
        rows.append({
            "days after": h,
            "signals scored": len(r),
            "avg move %": round(100 * r.mean(), 2) if len(r) else np.nan,
            "moved right way %": round(100 * ((direction * r) > 0).mean()) if len(r) else np.nan,
            "avg vs market %": round(100 * x.mean(), 2) if len(x) else np.nan,
            "beat market %": round(100 * ((direction * x) > 0).mean()) if len(x) else np.nan,
        })
    return pd.DataFrame(rows).set_index("days after")


def timing(g: pd.DataFrame, col: str) -> str:
    v = g[col].dropna()
    if v.empty:
        return "  (not enough days after the signal yet)"
    return (f"  signals checked: {len(v)}\n"
            f"  typical distance from the actual {'low' if col == 'dist_low' else 'high'}: {100 * v.median():.1f}%\n"
            f"  within 2% of it: {100 * (v <= .02).mean():.0f}%\n"
            f"  typical position in range (0 = low, 1 = high): {g['pos'].median():.2f}\n"
            f"  typical worst dip in next {WINDOW} days: {100 * g['worst_dip'].median():.1f}%\n"
            f"  typical best rally in next {WINDOW} days: {100 * g['best_rally'].median():.1f}%")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weeks", type=int, default=4, help="how many weeks back from the last run (default 4)")
    ap.add_argument("--start", help="first run date, YYYY-MM-DD (overrides --weeks)")
    ap.add_argument("--end", help="last run date, YYYY-MM-DD (default: latest run)")
    ap.add_argument("--csv", help="optional path to save every scored signal as CSV")
    a = ap.parse_args()

    w = load_signals(a.start, a.end, a.weeks)
    print(f"Signals from {w['date'].min()} to {w['date'].max()}: {len(w)} ratings, "
          f"{(w.watchlist == 'upward').sum()} bottom calls, {(w.watchlist == 'downward').sum()} top calls")
    close, high, low = download_prices(sorted(w["ticker"].unique()), w["d"].min())
    print(f"Prices available through {close.index.max().date()}")
    w = score(w, close, high, low)

    pd.set_option("display.width", 200)
    up, dn = w[w.watchlist == "upward"], w[w.watchlist == "downward"]

    print("\n=== BOTTOM CALLS (Upward watchlist) ===")
    print(summary_table(up, +1).to_string())
    print("Timing:\n" + timing(up, "dist_low"))

    print("\n=== TOP CALLS (Downward watchlist) ===")
    print(summary_table(dn, -1).to_string())
    print("Timing:\n" + timing(dn, "dist_high"))

    print("\n=== FOR COMPARISON: every stock, every day ===")
    print(summary_table(w, +1).to_string())
    print("Timing (as if every stock were a bottom call):\n" + timing(w, "dist_low"))

    print("\n=== BOTTOM CALLS BY SIGNAL DAY ===")
    by_day = up.groupby(up["bar"].dt.date).agg(
        calls=("ticker", "size"), avg_1d=("r1", "mean"), avg_5d=("r5", "mean"),
        vs_mkt_5d=("x5", "mean"), rose_5d=("r5", lambda s: (s.dropna() > 0).mean() if s.notna().any() else np.nan))
    print((by_day * [1, 100, 100, 100, 100]).round(1).rename(columns=lambda c: c + (" %" if c != "calls" else "")).to_string())

    print("\n=== TOP CALLS, ONE BY ONE ===")
    cols = ["date", "ticker", "recommendation", "score", "r1", "r3", "r5", "x5"]
    tbl = dn[cols].copy()
    for c in ["r1", "r3", "r5", "x5"]:
        tbl[c] = (100 * tbl[c]).round(1)
    print(tbl.rename(columns={"r1": "1d %", "r3": "3d %", "r5": "5d %", "x5": "5d vs mkt %"})
          .sort_values("date").to_string(index=False))

    repeats = (up["prev_run_rec"] == "BUY").sum()
    print(f"\nNote: {repeats} of {len(up)} bottom calls were already rated BUY at the previous run "
          f"(repeat signals caused by the 'yesterday' lookup in run_eod.py).")

    if a.csv:
        w.drop(columns=["content"]).to_csv(a.csv, index=False)
        print(f"Saved all scored signals to {a.csv}")


if __name__ == "__main__":
    main()
