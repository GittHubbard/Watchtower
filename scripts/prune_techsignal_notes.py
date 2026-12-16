"""Delete old per-ticker tech-signal notes, without losing any of them.

Every EOD run writes one note per ticker to
``data/chains/ticker=<T>/tickets/<date>_<T>_techsignal.md`` (522 files a day) and
also saves the same text as a row in ``data/techsignal_log.parquet``. The log is
the long-term record, so the loose note files only need to cover recent days.

This script keeps the notes from the last ``--keep-days`` run dates (10 by
default: the 10 most recent dates that have any note, i.e. the last 10 days the
pipeline ran) and deletes older ones, in this order:

1. Any old note that has no row in the log is copied into the log first
   (recommendation and score from the note's header, watchlist direction from
   the watchlist folders, exactly as ``backfill_techsignal_log.py`` does).
   Existing log rows are never changed or removed.
2. The log is written atomically and read back from disk.
3. A note is deleted only if the log read back from disk has a row for the same
   date and ticker with exactly the same text. Anything else is kept and listed
   as a warning.

Nothing else is touched: the watchlist folders, trade tickets, market data and
other rows of the log stay as they are.

Usage:
    python scripts/prune_techsignal_notes.py              # keep last 10 run dates
    python scripts/prune_techsignal_notes.py --keep-days 20
    python scripts/prune_techsignal_notes.py --dry-run    # report only
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from dataclasses import dataclass, field
from datetime import date as date_cls
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gamma_workflow import storage  # noqa: E402
from scripts.backfill_techsignal_log import (  # noqa: E402
    _FILENAME_RE,
    _watchlist_for,
)

logger = logging.getLogger("prune_techsignal_notes")

DEFAULT_KEEP_DAYS = 10

# **Recommendation**: HOLD  |  **Score**: +0.5   (score can be "+nan" when a
# ticker had too little history that day)
_HEADER_RE = re.compile(
    r"\*\*Recommendation\*\*:\s*([A-Z_]+)\s*\|\s*\*\*Score\*\*:\s*([+-]?(?:[\d.]+|nan|inf))"
)


@dataclass
class Note:
    path: Path
    date: str
    ticker: str


@dataclass
class PruneSummary:
    notes_before: int = 0
    notes_after: int = 0
    kept_dates: list[str] = field(default_factory=list)
    old_notes: int = 0
    added_to_log: int = 0
    deleted: int = 0
    skipped: list[str] = field(default_factory=list)
    log_rows_before: int = 0
    log_rows_after: int = 0
    dry_run: bool = False


def find_notes(chains_dir: Path) -> list[Note]:
    notes = []
    for path in chains_dir.glob("ticker=*/tickets/*_techsignal.md"):
        m = _FILENAME_RE.match(path.name)
        if m:
            notes.append(Note(path, m.group(1), m.group(2)))
    return sorted(notes, key=lambda n: (n.date, n.ticker))


def _row_for(note: Note, content: str) -> dict | None:
    """Log row for a note, or None if its header can't be read (note is kept)."""
    header = _HEADER_RE.search(content)
    if not header:
        return None
    return {
        "date": note.date,
        "ticker": note.ticker,
        "recommendation": header.group(1),
        "score": float(header.group(2)),
        "watchlist": _watchlist_for(note.ticker, date_cls.fromisoformat(note.date)),
        "content": content,
    }


def _contents_by_key(log: pd.DataFrame) -> dict[tuple[str, str], set[str]]:
    """(date, ticker) -> every note text the log holds for it (a ticker listed
    twice in the watchlist can have two rows for one day)."""
    out: dict[tuple[str, str], set[str]] = {}
    for d, t, c in zip(log["date"].astype(str), log["ticker"].astype(str), log["content"]):
        out.setdefault((d, t), set()).add(c)
    return out


def _write_log(log: pd.DataFrame) -> None:
    path = storage.techsignal_log_path()
    tmp = path.with_suffix(".parquet.tmp")
    log.to_parquet(tmp, index=False)
    tmp.replace(path)  # atomic on the same filesystem


def prune(keep_days: int = DEFAULT_KEEP_DAYS, *, dry_run: bool = False) -> PruneSummary:
    if keep_days < 1:
        raise ValueError("keep_days must be at least 1")
    s = PruneSummary(dry_run=dry_run)
    notes = find_notes(storage.CHAINS_DIR)
    s.notes_before = s.notes_after = len(notes)
    dates = sorted({n.date for n in notes})
    s.kept_dates = dates[-keep_days:]
    if len(dates) <= keep_days:
        return s
    cutoff = s.kept_dates[0]
    old = [n for n in notes if n.date < cutoff]
    s.old_notes = len(old)

    log = storage.read_techsignal_log()
    s.log_rows_before = s.log_rows_after = len(log)
    have = _contents_by_key(log)

    # 1. Copy notes the log doesn't have yet. Existing rows are left untouched.
    texts: dict[Path, str] = {}
    missing_rows = []
    for n in old:
        text = n.path.read_text(encoding="utf-8")
        texts[n.path] = text
        if (n.date, n.ticker) not in have:
            row = _row_for(n, text)
            if row is not None:
                missing_rows.append(row)
    s.added_to_log = len(missing_rows)

    if dry_run:
        for n in old:
            if (n.date, n.ticker) in have and texts[n.path] not in have[(n.date, n.ticker)]:
                s.skipped.append(f"{n.path.name}: log has a different text for this day")
        s.deleted = s.old_notes - len(s.skipped)
        s.notes_after = s.notes_before - s.deleted
        return s

    if missing_rows:
        new = pd.DataFrame(missing_rows, columns=storage.TECHSIGNAL_LOG_COLUMNS)
        combined = pd.concat([log, new], ignore_index=True) if len(log) else new
        # Stable sort keeps the order of rows within a date as they were.
        combined = combined.sort_values("date", kind="stable", ignore_index=True)
        _write_log(combined)

    # 2. Read the log back from disk and check every old note against it.
    on_disk = storage.read_techsignal_log()
    s.log_rows_after = len(on_disk)
    if s.log_rows_after < s.log_rows_before + s.added_to_log:
        raise RuntimeError(
            f"Log has {s.log_rows_after} rows after writing, expected "
            f"{s.log_rows_before + s.added_to_log}; no notes deleted."
        )
    saved = _contents_by_key(on_disk)

    # 3. Delete only notes whose exact text is in the log.
    for n in old:
        if texts[n.path] in saved.get((n.date, n.ticker), set()):
            n.path.unlink()
            s.deleted += 1
        else:
            s.skipped.append(f"{n.path.name}: not in the log with the same text")
    s.notes_after = s.notes_before - s.deleted
    return s


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--keep-days", type=int, default=DEFAULT_KEEP_DAYS,
                   help=f"Number of most recent run dates to keep (default {DEFAULT_KEEP_DAYS}).")
    p.add_argument("--dry-run", action="store_true", help="Report what would happen; change nothing.")
    a = p.parse_args(argv)
    s = prune(a.keep_days, dry_run=a.dry_run)
    verb = "Would delete" if s.dry_run else "Deleted"
    kept = f"{s.kept_dates[0]} to {s.kept_dates[-1]}" if s.kept_dates else "none"
    print(f"Signal notes: {s.notes_before} before, {s.notes_after} after. Keeping dates {kept}.")
    print(f"{verb} {s.deleted} of {s.old_notes} older notes. "
          f"{'Would add' if s.dry_run else 'Added'} {s.added_to_log} missing notes to the log "
          f"({s.log_rows_before} -> {s.log_rows_before + s.added_to_log if s.dry_run else s.log_rows_after} rows).")
    for msg in s.skipped:
        print(f"::warning::Kept {msg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
