"""Check that data/techsignal_log.parquet agrees with the daily files it was built from.

The combined log is assembled by run_eod.py (daily) and
scripts/backfill_techsignal_log.py (history). This script cross-checks it against:

  1. itself                    - no ticker appears twice on the same date
  2. data/features/date=*.parquet - same tickers, recommendation and score each day
  3. per-ticker tickets        - data/chains/ticker=*/tickets/<date>_<T>_techsignal.md
                                 exist in the log with identical text
  4. watchlist folders         - every Upward/Downward-Watchlist file is flagged in the
                                 log, and every flagged log row has a file

Usage (from the repo root):
    python scripts/check_techsignal_log.py                    # last 4 weeks
    python scripts/check_techsignal_log.py --since 2026-06-04 # full history
Exit code is 0 when every check passes, 1 otherwise.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
TICKET_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})_([A-Z0-9.\-]+)_techsignal\.md$")
MAX_SHOW = 10  # how many example problems to print per check


def report(name: str, problems: list[str], checked: int) -> bool:
    ok = not problems
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {checked} checked, {len(problems)} problems")
    for p in problems[:MAX_SHOW]:
        print(f"        - {p}")
    if len(problems) > MAX_SHOW:
        print(f"        ... and {len(problems) - MAX_SHOW} more")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--since", help="first date to check, YYYY-MM-DD (default: 4 weeks before latest)")
    a = ap.parse_args()

    log = pd.read_parquet(DATA / "techsignal_log.parquet")
    since = a.since or (pd.Timestamp(log["date"].max()) - pd.Timedelta(weeks=4)).date().isoformat()
    log = log[log["date"] >= since]
    dates = sorted(log["date"].unique())
    print(f"Checking {len(log)} log rows over {len(dates)} dates ({dates[0]} to {dates[-1]})\n")
    results = []

    # 1. Duplicates ---------------------------------------------------------
    dup = log[log.duplicated(["date", "ticker"], keep=False)]
    results.append(report("No duplicate (date, ticker) rows",
                          [f"{d} {t}" for d, t in dup[["date", "ticker"]].drop_duplicates().values],
                          len(log)))

    # 2. Features parquet ---------------------------------------------------
    probs, n = [], 0
    for d in dates:
        fp = DATA / "features" / f"date={d}.parquet"
        day = log[log["date"] == d].set_index("ticker")
        if not fp.exists():
            probs.append(f"{d}: log has rows but features file is missing")
            continue
        f = pd.read_parquet(fp, columns=["ticker", "tech_recommendation", "tech_score"]).set_index("ticker")
        only_log, only_feat = set(day.index) - set(f.index), set(f.index) - set(day.index)
        if only_log:
            probs.append(f"{d}: in log but not features: {sorted(only_log)[:5]}")
        if only_feat:
            probs.append(f"{d}: in features but not log: {sorted(only_feat)[:5]}")
        both = day.join(f, how="inner")
        n += len(both)
        bad_rec = both[both["recommendation"] != both["tech_recommendation"].fillna("HOLD")]
        for t, r in bad_rec.iterrows():
            probs.append(f"{d} {t}: log says {r['recommendation']}, features say {r['tech_recommendation']}")
        s1, s2 = both["score"].to_numpy(float), both["tech_score"].to_numpy(float)
        bad_sc = ~(np.isclose(s1, s2, atol=1e-6) | (np.isnan(s1) & np.isnan(s2)))
        for t, x, y in zip(both.index[bad_sc], s1[bad_sc], s2[bad_sc]):
            probs.append(f"{d} {t}: log score {x:.4f}, features score {y:.4f}")
    results.append(report("Log matches features files (tickers, rating, score)", probs, n))

    # 3. Per-ticker ticket files -------------------------------------------
    probs, n = [], 0
    content = {(d, t): c for d, t, c in log[["date", "ticker", "content"]].itertuples(index=False)}
    for p in (DATA / "chains").glob("ticker=*/tickets/*_techsignal.md"):
        m = TICKET_RE.match(p.name)
        if not m or m.group(1) < since:
            continue
        n += 1
        key = (m.group(1), m.group(2))
        if key not in content:
            probs.append(f"{p.name}: ticket file has no row in log")
        elif content[key].strip() != p.read_text().strip():
            probs.append(f"{p.name}: log text differs from ticket file")
    results.append(report("Every ticket file is in the log with identical text", probs, n))

    # 4. Watchlist folders --------------------------------------------------
    probs, n = [], 0
    files = set()
    for direction in ("upward", "downward"):
        folder = DATA / f"{direction.capitalize()}-Watchlist"
        for p in folder.glob("*/*_techsignal.md"):
            m = TICKET_RE.match(p.name)
            if m and m.group(1) >= since:
                files.add((m.group(1), m.group(2), direction))
    flagged = {(d, t, w) for d, t, w in log[["date", "ticker", "watchlist"]].itertuples(index=False)
               if isinstance(w, str)}
    n = len(files | flagged)
    for d, t, w in sorted(files - flagged):
        probs.append(f"{d} {t}: file in {w} folder but log row not flagged '{w}'")
    for d, t, w in sorted(flagged - files):
        probs.append(f"{d} {t}: log flagged '{w}' but no file in that folder")
    results.append(report("Watchlist folders match log 'watchlist' column", probs, n))

    print(f"\n{sum(results)} of {len(results)} checks passed.")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
