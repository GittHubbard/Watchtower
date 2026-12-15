"""The daily run compares each ticker's rating with its rating in the previous run.

Runs are dated Tuesday to Saturday (each covers the prior trading day). The old
code looked for a file dated exactly one calendar day earlier, so a Tuesday run
looked for a Monday file that never exists, treated every ticker as HOLD, and
re-listed stocks that were already BUY on the Saturday as new Upward-watchlist
calls. These tests pin the fix: the previous run is the newest earlier run.
"""
from __future__ import annotations
from datetime import date

import numpy as np
import pandas as pd
import pytest

from gamma_workflow import run_eod, storage, stage4_flow, stage5_confirm

SAT = date(2026, 12, 12)   # Saturday run (Friday's data)
TUE = date(2026, 12, 15)   # Tuesday run (Monday's data)


@pytest.fixture(autouse=True)
def _isolate_storage(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DATA_DIR", tmp_path)
    monkeypatch.setattr(storage, "FEATURES_DIR", tmp_path / "features")
    monkeypatch.setattr(storage, "SIGNALS_DIR", tmp_path / "signals")
    monkeypatch.setattr(storage, "TICKETS_DIR", tmp_path / "tickets")
    monkeypatch.setattr(storage, "RATES_DIR", tmp_path / "rates")
    monkeypatch.setattr(storage, "CHAINS_DIR", tmp_path / "chains")
    monkeypatch.setattr(storage, "POSITIONS_PATH", tmp_path / "positions.json")
    monkeypatch.setattr(storage, "UPWARD_WATCHLIST_DIR", tmp_path / "Upward-Watchlist")
    monkeypatch.setattr(storage, "DOWNWARD_WATCHLIST_DIR", tmp_path / "Downward-Watchlist")
    yield


def _write_run(d: date, recs: dict[str, object]) -> None:
    storage.write_features(
        pd.DataFrame({"ticker": list(recs), "tech_recommendation": list(recs.values())}), d)


# ---- storage.read_previous_tech_recs ----------------------------------------

def test_tuesday_run_finds_the_saturday_run():
    _write_run(SAT, {"AAA": "BUY", "BBB": "SELL"})
    recs, prev_date = storage.read_previous_tech_recs(TUE)
    assert prev_date == SAT
    assert recs == {"AAA": "BUY", "BBB": "SELL"}


def test_run_after_a_holiday_gap_finds_the_last_run():
    # Wednesday 11-25 run, then nothing until the Saturday 11-28 run.
    _write_run(date(2026, 11, 25), {"AAA": "STRONG_BUY"})
    recs, prev_date = storage.read_previous_tech_recs(date(2026, 11, 28))
    assert prev_date == date(2026, 11, 25)
    assert recs == {"AAA": "STRONG_BUY"}


def test_newest_run_wins_and_missing_ticker_keeps_older_rating():
    _write_run(date(2026, 12, 11), {"AAA": "HOLD", "BBB": "BUY"})
    _write_run(SAT, {"AAA": "BUY"})            # BBB's fetch failed on Saturday
    recs, prev_date = storage.read_previous_tech_recs(TUE)
    assert prev_date == SAT
    assert recs == {"AAA": "BUY", "BBB": "BUY"}


def test_same_day_file_is_not_its_own_previous_run():
    _write_run(TUE, {"AAA": "BUY"})            # e.g. a same-day re-run
    _write_run(SAT, {"AAA": "HOLD"})
    recs, _ = storage.read_previous_tech_recs(TUE)
    assert recs == {"AAA": "HOLD"}


def test_blank_or_missing_ratings_are_skipped():
    _write_run(date(2026, 12, 11), {"AAA": "SELL"})
    _write_run(SAT, {"AAA": None, "BBB": ""})
    recs, _ = storage.read_previous_tech_recs(TUE)
    assert recs == {"AAA": "SELL"}


def test_nothing_within_the_lookback_window():
    _write_run(date(2026, 12, 1), {"AAA": "BUY"})   # 14 days before
    recs, prev_date = storage.read_previous_tech_recs(TUE)
    assert recs == {} and prev_date is None


# ---- run_eod end to end -----------------------------------------------------

def _mock_pipeline(monkeypatch, forced: dict):
    """Mock acquisition and force each run's rating (forced["rec"]), recording the
    previous rating that run_eod hands to assemble_feature_row."""
    prices = np.linspace(440.0, 560.0, 200)
    gex = -4e9 * np.exp(-((prices - 500.5) / 2.0) ** 2) + 5e9 * np.exp(-((prices - 520) / 2.0) ** 2)

    class _FakeEngine:
        @staticmethod
        def black_scholes_metrics_vectorized(S, K, T, r, sigma, is_call):
            K = np.asarray(K, dtype=float)
            call_delta = np.clip(0.5 + (S - K) / S, 0.0, 1.0)
            delta = np.where(np.asarray(is_call, dtype=bool), call_delta, call_delta - 1.0)
            return np.zeros_like(K), delta, np.zeros_like(K)
    monkeypatch.setattr(stage4_flow, "_engine", lambda: _FakeEngine)

    def _mock_hist(symbol, end_date, days=260):
        n = 60
        idx = pd.bdate_range(end=pd.Timestamp(end_date), periods=n)
        close = np.linspace(15, 22, n) if symbol == "^VIX" else np.linspace(520, 500, n)
        return pd.DataFrame({"Open": close, "High": close + 1, "Low": close - 1,
                             "Close": close, "Volume": [2_000_000] * n}, index=idx)
    monkeypatch.setattr(stage5_confirm, "fetch_underlying_history", _mock_hist)

    chain = pd.DataFrame(
        [{"strike": k, "oi": 1000, "volume": 1500, "iv": 0.30, "is_call": True,
          "T": 30 / 365.0, "expiry_str": "2027-01-15"} for k in (490, 495, 500, 505, 510)]
        + [{"strike": k, "oi": 1500, "volume": 3000, "iv": 0.40, "is_call": False,
            "T": 30 / 365.0, "expiry_str": "2027-01-15"} for k in (490, 495, 500, 505, 510)]
    )

    def _mock_acquire(symbol, asof_, r):
        return {"spot": 500.0, "prices": prices, "gex_array": gex, "flip_level": 505.0,
                "chain": chain, "prev_chain": None, "ticker_obj": None,
                "underlying_history": _mock_hist(symbol, asof_)}
    monkeypatch.setattr(run_eod, "acquire_market_data", _mock_acquire)
    monkeypatch.setattr(run_eod, "get_rate", lambda d: 0.045)
    monkeypatch.setattr(run_eod.time, "sleep", lambda s: None)

    seen_prev: dict[str, object] = {}
    real_assemble = run_eod.assemble_feature_row

    def _assemble(symbol, asof, market, tcfg, r, thresholds, prev_tech_rec=None):
        seen_prev[symbol] = prev_tech_rec
        row = real_assemble(symbol, asof, market, tcfg, r, thresholds, prev_tech_rec)
        row["tech_recommendation"] = forced["rec"]
        return row
    monkeypatch.setattr(run_eod, "assemble_feature_row", _assemble)
    return seen_prev


def _saturday_then_tuesday(monkeypatch, sat_rec: str, tue_rec: str):
    """Run the real pipeline for Saturday, then for Tuesday (no Sunday/Monday
    runs), forcing each day's rating. Returns (prev ratings seen, Tuesday log)."""
    forced = {"rec": sat_rec}
    seen_prev = _mock_pipeline(monkeypatch, forced)
    run_eod.run_eod(asof=SAT, symbols=["SPY"])
    for kind in ("upward", "downward"):           # only Tuesday's calls matter
        for f in _watchlist_paths(kind):
            f.unlink()
    forced["rec"] = tue_rec
    summary = run_eod.run_eod(asof=TUE, symbols=["SPY"])
    log = storage.read_techsignal_log()
    log = log[log["date"] == TUE.isoformat()]
    # Guard against a vacuous pass: the ticker must have gone all the way through.
    assert summary["techsignals_logged"] == 1 and len(log) == 1
    return seen_prev, log


def _watchlist_paths(kind: str) -> list:
    d = storage.UPWARD_WATCHLIST_DIR if kind == "upward" else storage.DOWNWARD_WATCHLIST_DIR
    return sorted(d.rglob("*.md")) if d.exists() else []


def _watchlist_files(kind: str) -> list[str]:
    return [p.name for p in _watchlist_paths(kind)]


def test_tuesday_run_does_not_repeat_saturday_buy(monkeypatch):
    seen_prev, log = _saturday_then_tuesday(monkeypatch, "BUY", "BUY")

    assert seen_prev["SPY"] == "BUY"           # hysteresis sees Saturday's rating
    assert _watchlist_files("upward") == []    # BUY -> BUY is not a new call
    assert log["watchlist"].isna().all()


def test_tuesday_run_still_flags_a_fresh_buy(monkeypatch):
    seen_prev, log = _saturday_then_tuesday(monkeypatch, "HOLD", "BUY")

    assert seen_prev["SPY"] == "HOLD"
    assert log["watchlist"].iloc[0] == "upward"
    assert len(_watchlist_files("upward")) == 1


def test_tuesday_run_flags_a_buy_to_sell_flip(monkeypatch):
    # With the old lookup the Saturday BUY was invisible, so this flip was missed.
    _, log = _saturday_then_tuesday(monkeypatch, "BUY", "SELL")

    assert log["watchlist"].iloc[0] == "downward"
    assert len(_watchlist_files("downward")) == 1
