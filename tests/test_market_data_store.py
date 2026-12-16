"""Per-ticker market-data store: storage round-trips, legacy migration, and the
release packing helpers. No network — the GitHub client is faked."""
from __future__ import annotations

import importlib.util
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gamma_workflow import run_eod, storage

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


migrate = _load_script("migrate_chains_to_ticker_parquet")
release = _load_script("market_data_release")


@pytest.fixture(autouse=True)
def _isolate_storage(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "DATA_DIR", tmp_path)
    monkeypatch.setattr(storage, "FEATURES_DIR", tmp_path / "features")
    monkeypatch.setattr(storage, "CHAINS_DIR", tmp_path / "chains")
    monkeypatch.setattr(storage, "MARKET_DIR", tmp_path / "market")
    yield


def _chain(oi=100, n=4, int_oi=False):
    rows = []
    for i in range(n):
        rows.append({
            "contractSymbol": f"XYZ261218C00{100 + i}000",
            "lastTradeDate": pd.Timestamp("2026-12-01 15:00", tz="UTC"),
            "strike": 100.0 + i, "lastPrice": 1.0, "bid": 0.9, "ask": 1.1,
            "change": 0.0, "percentChange": 0.0, "volume": 10.0,
            "oi": (oi + i) if int_oi else float(oi + i),
            "iv": 0.3, "inTheMoney": False, "contractSize": "REGULAR",
            "currency": "USD", "is_call": i % 2 == 0, "expiry_str": "2026-12-18",
            "T": 0.05,
        })
    return pd.DataFrame(rows)


# ---- storage ------------------------------------------------------------------

def test_write_then_read_previous_snapshot():
    d1, d2 = date(2026, 12, 10), date(2026, 12, 11)
    storage.write_chain_snapshot("XYZ", d1, _chain(oi=100), underlying={"underlying_spot": 101.5})
    storage.write_chain_snapshot("XYZ", d2, _chain(oi=200))

    # One file for the ticker, holding both days.
    files = list((storage.MARKET_DIR).glob("*.parquet"))
    assert [f.name for f in files] == ["XYZ.parquet"]
    full = storage.read_market_data("XYZ")
    assert sorted(set(full["date"])) == [d1, d2]
    assert full.loc[full["date"] == d1, "underlying_spot"].iloc[0] == pytest.approx(101.5)

    # The day after d2 sees d2's chain, without the store-only columns.
    prev = storage.read_chain_snapshot("XYZ", d2 + timedelta(days=1))
    assert list(prev["oi"]) == [200.0, 201.0, 202.0, 203.0]
    assert "date" not in prev.columns and "underlying_spot" not in prev.columns
    assert prev["is_call"].dtype == bool
    # Strictly before asof: on d2 itself we get d1.
    assert list(storage.read_chain_snapshot("XYZ", d2)["oi"]) == [100.0, 101.0, 102.0, 103.0]


def test_same_day_rewrite_replaces_rows():
    d = date(2026, 12, 10)
    storage.write_chain_snapshot("XYZ", d, _chain(oi=1))
    storage.write_chain_snapshot("XYZ", d, _chain(oi=5, n=2))
    full = storage.read_market_data("XYZ")
    assert len(full) == 2
    assert list(full["oi"]) == [5.0, 6.0]


def test_mixed_dtypes_across_days_are_unified():
    storage.write_chain_snapshot("XYZ", date(2026, 12, 9), _chain(int_oi=True))
    storage.write_chain_snapshot("XYZ", date(2026, 12, 10), _chain())
    full = storage.read_market_data("XYZ")
    assert full["oi"].dtype == np.float64
    assert len(full) == 8


def test_lookback_window_and_missing():
    storage.write_chain_snapshot("XYZ", date(2026, 12, 1), _chain())
    # 10 days later: outside the 7-day lookback.
    assert storage.read_chain_snapshot("XYZ", date(2026, 12, 11)) is None
    assert storage.read_chain_snapshot("NOPE", date(2026, 12, 11)) is None


def test_legacy_files_still_read_as_fallback():
    p = storage._chain_path("OLD", date(2026, 12, 10))
    p.parent.mkdir(parents=True)
    _chain(oi=7).to_parquet(p, index=False)
    prev = storage.read_chain_snapshot("OLD", date(2026, 12, 11))
    assert prev is not None and prev["oi"].iloc[0] == 7


def test_underlying_snapshot_uses_latest_bar_on_or_before_asof():
    hist = pd.DataFrame(
        {"Open": [1.0, 2.0], "High": [1.5, 2.5], "Low": [0.5, 1.5], "Close": [1.2, 2.2], "Volume": [10, 20]},
        index=pd.to_datetime(["2026-12-10", "2026-12-11"]),   # Thu, Fri
    )
    expect = {"underlying_spot": 2.21, "underlying_bar_date": date(2026, 12, 11),
              "underlying_open": 2.0, "underlying_high": 2.5, "underlying_low": 1.5,
              "underlying_close": 2.2, "underlying_volume": 20}
    # Run on Friday itself, and the usual delayed Saturday-morning cron run.
    assert run_eod._underlying_snapshot(2.21, hist, date(2026, 12, 11)) == expect
    assert run_eod._underlying_snapshot(2.21, hist, date(2026, 12, 12)) == expect
    # A bar from after asof is never used; a bar over 5 days old counts as missing.
    thu = run_eod._underlying_snapshot(2.21, hist, date(2026, 12, 10))
    assert thu["underlying_bar_date"] == date(2026, 12, 10) and thu["underlying_close"] == 1.2
    assert run_eod._underlying_snapshot(2.21, hist, date(2026, 12, 20)) == {"underlying_spot": 2.21}
    assert run_eod._underlying_snapshot(2.21, pd.DataFrame(), date(2026, 12, 12)) == {"underlying_spot": 2.21}


def test_bar_date_round_trips_through_store():
    sat = date(2026, 12, 12)
    storage.write_chain_snapshot("XYZ", sat, _chain(), underlying={
        "underlying_spot": 10.0, "underlying_close": 9.9, "underlying_bar_date": date(2026, 12, 11)})
    storage.write_chain_snapshot("XYZ", date(2026, 12, 14), _chain(), underlying={"underlying_spot": 11.0})
    full = storage.read_market_data("XYZ")
    by_day = full.groupby("date").first()
    assert by_day.loc[sat, "underlying_bar_date"] == date(2026, 12, 11)
    assert by_day.loc[sat, "underlying_close"] == 9.9
    assert pd.isna(by_day.loc[date(2026, 12, 14), "underlying_bar_date"])
    assert "underlying_bar_date" not in storage.read_chain_snapshot("XYZ", date(2026, 12, 15)).columns


# ---- migration ----------------------------------------------------------------

def _legacy(symbol, d, chain):
    p = storage._chain_path(symbol, d)
    p.parent.mkdir(parents=True, exist_ok=True)
    chain.to_parquet(p, index=False)


def test_migration_stacks_legacy_days_and_fills_spot(tmp_path):
    d1, d2 = date(2026, 12, 9), date(2026, 12, 10)
    _legacy("XYZ", d1, _chain(oi=1, int_oi=True))
    _legacy("XYZ", d2, _chain(oi=2))
    tickets = storage.CHAINS_DIR / "ticker=XYZ" / "tickets"
    tickets.mkdir()
    (tickets / "2026-12-10_XYZ_techsignal.md").write_text("t")
    storage.FEATURES_DIR.mkdir()
    pd.DataFrame({"ticker": ["XYZ"], "spot": [55.0]}).to_parquet(
        storage.FEATURES_DIR / "date=2026-12-10.parquet", index=False)

    assert migrate.main(["--workers", "1"]) == 0

    full = storage.read_market_data("XYZ")
    assert sorted(set(full["date"])) == [d1, d2]
    spots = full.groupby("date")["underlying_spot"].first()
    assert np.isnan(spots[d1]) and spots[d2] == 55.0
    # Exactly the legacy rows, value for value.
    legacy_d2 = pd.read_parquet(storage._chain_path("XYZ", d2))
    got_d2 = storage._strip_market_columns(full[full["date"] == d2])
    assert list(got_d2.columns) == list(legacy_d2.columns)
    assert list(got_d2["oi"]) == list(legacy_d2["oi"].astype(float))
    # Legacy files and tickets untouched.
    assert storage._chain_path("XYZ", d1).exists()
    assert (tickets / "2026-12-10_XYZ_techsignal.md").exists()


def test_migration_fetch_prices_matches_saturday_snapshot_to_friday_bar(monkeypatch):
    fri, sat = date(2026, 12, 11), date(2026, 12, 12)
    _legacy("XYZ", sat, _chain())
    bars = pd.DataFrame({"Open": [1.0], "High": [2.0], "Low": [0.5], "Close": [1.5], "Volume": [100.0]},
                        index=[fri])
    monkeypatch.setattr(migrate, "fetch_daily_bars", lambda s, a, b: bars)
    monkeypatch.setattr(migrate.time, "sleep", lambda s: None)
    assert migrate.main(["--fetch-prices"]) == 0
    row = storage.read_market_data("XYZ").iloc[0]
    assert row["underlying_bar_date"] == fri and row["underlying_close"] == 1.5


def test_migration_rerun_keeps_newer_store_rows():
    d1, d2 = date(2026, 12, 9), date(2026, 12, 10)
    _legacy("XYZ", d1, _chain(oi=1))
    storage.write_chain_snapshot("XYZ", d1, _chain(oi=99))   # already in the new store
    _legacy("XYZ", d2, _chain(oi=2))

    assert migrate.main(["--workers", "1"]) == 0
    assert migrate.main(["--workers", "1"]) == 0   # idempotent

    full = storage.read_market_data("XYZ")
    assert full.groupby("date")["oi"].first().to_dict() == {d1: 99.0, d2: 2.0}
    assert len(full) == 8


# ---- release packing ----------------------------------------------------------

def test_shard_labels_cover_alphabet():
    assert release.shard_label("AAPL") == "A"
    assert release.shard_label("CSCO") == "B-C"
    assert release.shard_label("msft") == "M-N"
    assert release.shard_label("ZBRA") == "T-Z"
    assert release.shard_label("^VIX") == "other"
    names = {release.asset_name(release.shard_label(chr(c))) for c in range(ord("A"), ord("Z") + 1)}
    assert names <= set(release.all_asset_names())


def test_zip_roundtrip_is_deterministic(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    for t in ("AAPL", "AMD"):
        (src / f"{t}.parquet").write_bytes(t.encode() * 100)
    groups = release.group_by_asset(release.local_files(src))
    assert list(groups) == ["market-data_A.zip"]
    z1 = release.pack_zip(groups["market-data_A.zip"], tmp_path / "1.zip")
    z2 = release.pack_zip(groups["market-data_A.zip"], tmp_path / "2.zip")
    assert release.sha256_file(z1) == release.sha256_file(z2)
    out = tmp_path / "out"
    assert sorted(release.unpack_zip(z1, out)) == ["AAPL.parquet", "AMD.parquet"]
    assert (out / "AMD.parquet").read_bytes() == b"AMD" * 100


def test_unpack_ignores_unsafe_entries(tmp_path):
    import zipfile
    z = tmp_path / "evil.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("../escape.parquet", b"x")
        zf.writestr("sub/dir.parquet", b"x")
        zf.writestr("OK.parquet", b"x")
    assert release.unpack_zip(z, tmp_path / "out") == ["OK.parquet"]
    assert not (tmp_path / "escape.parquet").exists()


def test_changed_assets_only_flags_modified_groups(tmp_path):
    src = tmp_path / "m"
    src.mkdir()
    for t in ("AAPL", "MSFT"):
        (src / f"{t}.parquet").write_bytes(t.encode())
    groups = release.group_by_asset(release.local_files(src))
    changed, hashes = release.changed_assets(groups, {})
    assert changed == ["market-data_A.zip", "market-data_M-N.zip"]
    (src / "MSFT.parquet").write_bytes(b"new day")
    groups = release.group_by_asset(release.local_files(src))
    changed, _ = release.changed_assets(groups, hashes)
    assert changed == ["market-data_M-N.zip"]


def test_pick_assets_prefers_completed_temp_copy():
    assets = [
        {"id": 1, "name": "market-data_A.zip", "state": "uploaded"},
        {"id": 2, "name": "market-data_A.zip.new", "state": "uploaded"},
        {"id": 3, "name": "market-data_S.zip", "state": "uploaded"},
        {"id": 4, "name": "market-data_S.zip.new", "state": "starter"},   # half-uploaded
        {"id": 5, "name": "unrelated.txt", "state": "uploaded"},
    ]
    chosen = release.pick_assets(assets)
    assert {k: v["id"] for k, v in chosen.items()} == {"market-data_A.zip": 2, "market-data_S.zip": 3}


class FakeGitHub:
    """In-memory stand-in for GitHubReleases."""

    def __init__(self):
        self.release = None
        self.assets: dict[int, dict] = {}
        self.blobs: dict[int, bytes] = {}
        self.next_id = 1
        self.calls: list[str] = []

    def get_release(self, tag):
        return self.release

    def create_release(self, tag):
        self.calls.append("create")
        self.release = {"id": 99, "tag_name": tag}
        return self.release

    def list_assets(self, rid):
        return [dict(a) for a in self.assets.values()]

    def download_asset(self, aid, out):
        Path(out).write_bytes(self.blobs[aid])

    def upload_asset(self, rid, name, path):
        assert name not in {a["name"] for a in self.assets.values()}, "name clash"
        aid = self.next_id
        self.next_id += 1
        self.assets[aid] = {"id": aid, "name": name, "state": "uploaded"}
        self.blobs[aid] = Path(path).read_bytes()
        self.calls.append(f"upload {name}")
        return self.assets[aid]

    def delete_asset(self, aid):
        self.calls.append(f"delete {self.assets[aid]['name']}")
        del self.assets[aid]

    def rename_asset(self, aid, name):
        self.assets[aid]["name"] = name


def test_upload_download_cycle(tmp_path):
    gh = FakeGitHub()
    work = tmp_path / "work"
    assert release.download(gh, "market-data", work) == 3   # no release yet

    work.mkdir(exist_ok=True)
    for t in ("AAPL", "MSFT", "SPY"):
        (work / f"{t}.parquet").write_bytes(t.encode())
    assert release.upload(gh, "market-data", work) == 0
    assert gh.calls[0] == "create"
    assert sorted(a["name"] for a in gh.assets.values()) == [
        "market-data_A.zip", "market-data_M-N.zip", "market-data_S.zip"]

    # Fresh runner: download everything back.
    run2 = tmp_path / "run2"
    assert release.download(gh, "market-data", run2) == 0
    assert (run2 / "MSFT.parquet").read_bytes() == b"MSFT"

    # Only the changed zip is replaced (upload as temp, delete old, rename).
    gh.calls.clear()
    (run2 / "SPY.parquet").write_bytes(b"SPY day 2")
    assert release.upload(gh, "market-data", run2) == 0
    assert gh.calls == ["upload market-data_S.zip.new", "delete market-data_S.zip"]
    assert sorted(a["name"] for a in gh.assets.values()) == [
        "market-data_A.zip", "market-data_M-N.zip", "market-data_S.zip"]

    # Nothing changed -> nothing uploaded.
    gh.calls.clear()
    assert release.upload(gh, "market-data", run2) == 0
    assert gh.calls == []


def test_upload_after_crash_never_leaves_zip_missing(tmp_path):
    """A run died after deleting market-data_A.zip but before renaming the new
    copy. The next upload must keep a complete A zip on the release at every step."""
    gh = FakeGitHub()
    work = tmp_path / "w"
    work.mkdir()
    (work / "AAPL.parquet").write_bytes(b"day1")
    assert release.upload(gh, "market-data", work) == 0
    # Simulate the crash state: only the temp copy is left.
    (aid,) = [a for a in gh.assets if gh.assets[a]["name"] == "market-data_A.zip"]
    gh.assets[aid]["name"] = "market-data_A.zip.new"

    seen_missing = []
    real_upload = gh.upload_asset

    def checking_upload(rid, name, path):
        names = {a["name"] for a in gh.assets.values()}
        if not ({"market-data_A.zip", "market-data_A.zip.new"} & names):
            seen_missing.append(name)
        return real_upload(rid, name, path)

    gh.upload_asset = checking_upload
    (work / "AAPL.parquet").write_bytes(b"day2")
    assert release.upload(gh, "market-data", work) == 0
    assert seen_missing == []
    assert sorted(a["name"] for a in gh.assets.values()) == ["market-data_A.zip"]
    run2 = tmp_path / "r2"
    assert release.download(gh, "market-data", run2) == 0
    assert (run2 / "AAPL.parquet").read_bytes() == b"day2"


def test_requests_are_retried_after_dropped_connection(monkeypatch):
    import requests

    class Flaky:
        headers = {}
        calls = 0

        def request(self, method, url, **kw):
            Flaky.calls += 1
            if Flaky.calls < 3:
                raise requests.ConnectionError("reset by peer")
            r = requests.Response()
            r.status_code = 200
            r._content = b"{}"
            return r

    monkeypatch.setattr(release.time, "sleep", lambda s: None)
    gh = release.GitHubReleases("o/r", "t", session=Flaky())
    assert gh._req("GET", "https://api.github.com/x").status_code == 200
    assert Flaky.calls == 3


def test_upload_refuses_when_most_files_vanished(tmp_path):
    gh = FakeGitHub()
    work = tmp_path / "w"
    work.mkdir()
    for i in range(20):
        (work / f"T{i}.parquet").write_bytes(b"x")
    assert release.upload(gh, "market-data", work) == 0
    for i in range(5, 20):
        (work / f"T{i}.parquet").unlink()
    assert release.upload(gh, "market-data", work) == 1
