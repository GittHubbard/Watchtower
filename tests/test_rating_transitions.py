"""Two rating rules in the daily run.

1. Missing score. When a ticker's setup score can't be computed (no commentary,
   too little history, a failed fetch), the score is NaN. Every comparison with
   NaN is false, so the old hysteresis fell through to the last branch: a BUY
   became STRONG_SELL and a SELL became STRONG_BUY. A STRONG_BUY -> STRONG_SELL
   jump was then logged as a sell call. A missing score is no new evidence, so
   the rating now stays where it was (HOLD when there is no earlier rating).

2. Sell calls. Buy calls include HOLD -> BUY, but sell calls left out the mirror
   move HOLD -> SELL (and HOLD -> STRONG_SELL, BUY -> STRONG_SELL). A sell call
   is now any move into SELL or STRONG_SELL from a less bearish rating.
"""
from __future__ import annotations

import math

import pytest

from gamma_workflow import run_eod
from gamma_workflow.stage5_5_context import _apply_hysteresis

# Reuse the end-to-end harness from the previous-run tests (storage isolation
# fixture included).
from test_previous_run_lookup import (  # noqa: F401
    _isolate_storage, _saturday_then_tuesday, _watchlist_files,
)

RATINGS = ["STRONG_BUY", "BUY", "HOLD", "SELL", "STRONG_SELL"]


# ---- 1. missing score -------------------------------------------------------

@pytest.mark.parametrize("prev", RATINGS)
@pytest.mark.parametrize("score", [float("nan"), None, math.inf, -math.inf])
def test_missing_score_keeps_previous_rating(prev, score):
    assert _apply_hysteresis(score, prev) == prev


@pytest.mark.parametrize("score", [float("nan"), None])
def test_missing_score_with_no_previous_rating_is_hold(score):
    assert _apply_hysteresis(score, None) == "HOLD"


@pytest.mark.parametrize("score, prev, expected", [
    # Real scores behave exactly as before.
    (6.0, "HOLD", "STRONG_BUY"), (3.0, "HOLD", "BUY"), (0.0, "HOLD", "HOLD"),
    (-3.0, "HOLD", "SELL"), (-6.0, "HOLD", "STRONG_SELL"),
    (2.0, "BUY", "BUY"), (1.0, "BUY", "HOLD"), (-3.0, "BUY", "SELL"),
    (-2.0, "SELL", "SELL"), (-1.0, "SELL", "HOLD"), (3.0, "SELL", "BUY"),
    (5.0, "STRONG_BUY", "STRONG_BUY"), (-5.0, "STRONG_SELL", "STRONG_SELL"),
    (-10.0, "BUY", "STRONG_SELL"), (10.0, "SELL", "STRONG_BUY"),
])
def test_real_scores_unchanged(score, prev, expected):
    assert _apply_hysteresis(score, prev) == expected


# ---- 2. which moves are buy and sell calls ----------------------------------

@pytest.mark.parametrize("prev, cur, expected", [
    # Sell calls: any move into a sell rating from a less bearish one.
    ("HOLD", "SELL", "downward"),
    ("HOLD", "STRONG_SELL", "downward"),
    ("BUY", "SELL", "downward"),
    ("BUY", "STRONG_SELL", "downward"),
    ("STRONG_BUY", "SELL", "downward"),
    ("STRONG_BUY", "STRONG_SELL", "downward"),
    ("SELL", "STRONG_SELL", "downward"),
    # Buy calls are unchanged.
    ("HOLD", "BUY", "upward"),
    ("HOLD", "STRONG_BUY", "upward"),
    ("BUY", "STRONG_BUY", "upward"),
    # No call: same rating, easing off, or a sell rating getting milder.
    ("SELL", "SELL", None), ("STRONG_SELL", "SELL", None),
    ("SELL", "HOLD", None), ("BUY", "HOLD", None), ("HOLD", "HOLD", None),
    ("BUY", "BUY", None), ("STRONG_BUY", "BUY", None),
])
def test_watchlist_for_transition(prev, cur, expected):
    assert run_eod.watchlist_for_transition(prev, cur) == expected


def test_no_previous_rating_counts_as_hold():
    assert run_eod.watchlist_for_transition(None, "SELL") == "downward"
    assert run_eod.watchlist_for_transition(None, "BUY") == "upward"


def test_tuesday_run_flags_a_hold_to_sell_move(monkeypatch):
    _, log = _saturday_then_tuesday(monkeypatch, "HOLD", "SELL")

    assert log["watchlist"].iloc[0] == "downward"
    assert len(_watchlist_files("downward")) == 1
    assert _watchlist_files("upward") == []
