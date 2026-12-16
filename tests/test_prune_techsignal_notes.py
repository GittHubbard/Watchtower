"""Tests for deleting old per-ticker tech-signal notes without losing them."""
from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import pytest

from gamma_workflow import storage
from scripts import prune_techsignal_notes as prune_mod


@pytest.fixture
def data(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DATA_DIR", tmp_path)
    monkeypatch.setattr(storage, "CHAINS_DIR", tmp_path / "chains")
    monkeypatch.setattr(storage, "MARKET_DIR", tmp_path / "market")
    monkeypatch.setattr(storage, "UPWARD_WATCHLIST_DIR", tmp_path / "Upward-Watchlist")
    monkeypatch.setattr(storage, "DOWNWARD_WATCHLIST_DIR", tmp_path / "Downward-Watchlist")
    return tmp_path


def _body(t, d, rec="HOLD", score=0.5, extra=""):
    return (f"# Technical Signal: {t}  {d}\n\n"
            f"**Recommendation**: {rec}  |  **Score**: {score:+.1f}\n\nbody {extra}\n")


def _write(t, d, body):
    p = storage.CHAINS_DIR / f"ticker={t}" / "tickets" / f"{d}_{t}_techsignal.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(body)
    return p


def _days(n):
    start = date(2026, 11, 2)
    return [(start + timedelta(days=i)).isoformat() for i in range(n)]


def _make(days, tickers=("AAA", "BBB"), log_days=None):
    """Write notes for every day; put the ones for log_days in the log too."""
    rows = []
    for d in days:
        for t in tickers:
            b = _body(t, d)
            _write(t, d, b)
            if log_days is None or d in log_days:
                rows.append({"date": d, "ticker": t, "recommendation": "HOLD",
                             "score": 0.5, "watchlist": None, "content": b})
    if rows:
        df = pd.DataFrame(rows, columns=storage.TECHSIGNAL_LOG_COLUMNS)
        df["watchlist"] = df["watchlist"].astype("str")  # as in the real log
        df.to_parquet(storage.techsignal_log_path(), index=False)


def _note_dates():
    return sorted({p.name[:10] for p in storage.CHAINS_DIR.glob("ticker=*/tickets/*.md")})


def test_keeps_last_10_dates_and_deletes_older(data):
    days = _days(15)
    _make(days)
    s = prune_mod.prune(10)
    assert _note_dates() == days[-10:]
    assert s.deleted == 10 and s.notes_before == 30 and s.notes_after == 20
    assert s.added_to_log == 0 and not s.skipped
    assert len(storage.read_techsignal_log()) == 30  # log untouched


def test_missing_notes_are_copied_into_log_before_delete(data):
    days = _days(14)
    _make(days, log_days=set(days[2:]))     # first two days missing from the log
    up = storage.UPWARD_WATCHLIST_DIR / days[0]
    up.mkdir(parents=True)
    (up / f"{days[0]}_AAA_techsignal.md").write_text("x")
    before = storage.read_techsignal_log()
    s = prune_mod.prune(10)
    assert s.added_to_log == 4 and s.deleted == 8 and not s.skipped
    log = storage.read_techsignal_log()
    assert len(log) == len(before) + 4
    # Existing rows are unchanged and still in the same order.
    pd.testing.assert_frame_equal(
        log[log["date"] >= days[2]].reset_index(drop=True), before.reset_index(drop=True))
    added = log[log["date"] == days[0]].set_index("ticker")
    assert added.loc["AAA", "content"] == _body("AAA", days[0])
    assert added.loc["AAA", "watchlist"] == "upward"
    assert pd.isna(added.loc["BBB", "watchlist"])
    assert list(log["date"]) == sorted(log["date"])


def test_note_with_different_text_in_log_is_kept(data):
    days = _days(12)
    _make(days)
    p = _write("AAA", days[0], _body("AAA", days[0], extra="edited later"))
    s = prune_mod.prune(10)
    assert p.exists()
    assert s.deleted == 3 and len(s.skipped) == 1


def test_duplicate_log_rows_are_left_alone_and_match_either(data):
    days = _days(11)
    _make(days)
    log = storage.read_techsignal_log()
    dup = log.iloc[[0]].copy()
    dup["content"] = "first pass text"
    pd.concat([dup, log], ignore_index=True).to_parquet(storage.techsignal_log_path(), index=False)
    s = prune_mod.prune(10)
    assert s.deleted == 2 and not s.skipped
    assert len(storage.read_techsignal_log()) == len(log) + 1


def test_dry_run_changes_nothing(data):
    days = _days(13)
    _make(days, log_days=set(days[1:]))
    log_bytes = storage.techsignal_log_path().read_bytes()
    s = prune_mod.prune(10, dry_run=True)
    assert s.deleted == 6 and s.added_to_log == 2
    assert len(_note_dates()) == 13
    assert storage.techsignal_log_path().read_bytes() == log_bytes


def test_nothing_to_do_with_few_dates(data):
    _make(_days(10))
    s = prune_mod.prune(10)
    assert s.deleted == 0 and len(_note_dates()) == 10


def test_no_delete_if_log_write_fails(data, monkeypatch):
    days = _days(12)
    _make(days, log_days=set(days[1:]))

    def boom(log):
        raise OSError("disk full")

    monkeypatch.setattr(prune_mod, "_write_log", boom)
    with pytest.raises(OSError):
        prune_mod.prune(10)
    assert len(_note_dates()) == 12


def test_nan_score_note_is_logged_and_unreadable_header_is_kept(data):
    days = _days(12)
    _make(days, log_days=set(days[1:]))
    nan_note = _write("AAA", days[0], f"# Technical Signal: AAA  {days[0]}\n\n"
                      "**Recommendation**: HOLD  |  **Score**: +nan\n\n(no commentary)")
    odd = _write("BBB", days[0], "no header here")
    s = prune_mod.prune(10)
    assert not nan_note.exists() and odd.exists()
    assert s.added_to_log == 1 and len(s.skipped) == 1
    row = storage.read_techsignal_log().query("date == @days[0]")
    assert list(row["ticker"]) == ["AAA"] and pd.isna(row["score"].iloc[0])
