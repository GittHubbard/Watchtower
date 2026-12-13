"""Keep the per-ticker market-data parquets in a GitHub release instead of git.

The EOD pipeline reads and writes ``data/market/<TICKER>.parquet`` (one file per
ticker with every day's option chain + the underlying's price). Those files are
not committed. Instead they live as assets on one GitHub release (tag
``market-data`` by default):

    download   before the run: fetch the assets and unpack the parquets
    upload     after the run:  pack the parquets and replace the assets

Why the parquets are bundled into a few zip assets rather than uploaded one by
one: every ticker changes every day, and GitHub limits how many uploads a
workflow may make (about 80 a minute / 500 an hour for "content-creating"
requests, and 1,000 API calls an hour for the workflow token). Replacing ~520
single-ticker assets each day would hit those limits. Instead the tickers are
grouped by first letter into a handful of zip files (``market-data_A.zip``,
``market-data_B-C.zip``, ...). Each zip simply holds the ``<TICKER>.parquet``
files, so anyone can download one from the Releases page and open a ticker.
The zips are "stored" (not re-compressed): parquet is already compressed.

Replacing an asset is done safely: the new zip is uploaded under a temporary
name first, and only after that succeeds is the old one deleted and the new one
renamed into place. If a run dies in between, the next download picks up the
temporary copy.

Exit codes: 0 ok, 1 error, 3 (download only) the release does not exist yet or
holds no market-data assets — the EOD workflow uses that to run the one-time
migration from the old ``data/chains`` files.

Needs a token with ``contents: write`` in GITHUB_TOKEN (or GH_TOKEN) and the
repository in GITHUB_REPOSITORY (both are set automatically inside GitHub
Actions) or ``--repo owner/name``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import sys
import tempfile
import time
import zipfile
from pathlib import Path

logger = logging.getLogger("market_data_release")

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DIR = REPO_ROOT / "data" / "market"
DEFAULT_TAG = "market-data"
ASSET_PREFIX = "market-data_"
TEMP_SUFFIX = ".new"
MANIFEST_NAME = ".release_manifest.json"
API = "https://api.github.com"
UPLOADS = "https://uploads.github.com"

# First-letter groups, sized so each zip is roughly the same (~55 MB at the end
# of 2026). Anything that doesn't start with A-Z goes to "other".
SHARDS: list[tuple[str, str]] = [
    ("A", "A"), ("B", "C"), ("D", "G"), ("H", "L"),
    ("M", "N"), ("O", "R"), ("S", "S"), ("T", "Z"),
]
OTHER_SHARD = "other"

# A ticker file name we are willing to write to disk when unpacking a zip.
_SAFE_MEMBER = re.compile(r"^[A-Za-z0-9.\-_^=]+\.parquet$")


# ---- Pure helpers (unit-tested) ----------------------------------------------

def shard_label(symbol: str) -> str:
    """Which zip a ticker belongs to, e.g. 'AAPL' -> 'A', 'MSFT' -> 'M-N'."""
    first = symbol[:1].upper()
    for lo, hi in SHARDS:
        if lo <= first <= hi:
            return lo if lo == hi else f"{lo}-{hi}"
    return OTHER_SHARD


def asset_name(label: str) -> str:
    return f"{ASSET_PREFIX}{label}.zip"


def all_asset_names() -> list[str]:
    labels = [lo if lo == hi else f"{lo}-{hi}" for lo, hi in SHARDS] + [OTHER_SHARD]
    return [asset_name(lbl) for lbl in labels]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def local_files(src: Path) -> dict[str, Path]:
    """name -> path for every ticker parquet in ``src``."""
    return {p.name: p for p in sorted(src.glob("*.parquet")) if p.is_file()}


def group_by_asset(files: dict[str, Path]) -> dict[str, dict[str, Path]]:
    groups: dict[str, dict[str, Path]] = {}
    for name, path in files.items():
        groups.setdefault(asset_name(shard_label(name[: -len(".parquet")])), {})[name] = path
    return groups


def pack_zip(members: dict[str, Path], out: Path) -> Path:
    """Write ``members`` into a stored (uncompressed) zip, deterministically."""
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        for name in sorted(members):
            info = zipfile.ZipInfo(name, date_time=(2020, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_STORED
            info.external_attr = 0o644 << 16
            with open(members[name], "rb") as src, zf.open(info, "w", force_zip64=True) as dst:
                for chunk in iter(lambda: src.read(1 << 20), b""):
                    dst.write(chunk)
    return out


def unpack_zip(zip_path: Path, dest: Path) -> list[str]:
    """Extract the ticker parquets from ``zip_path`` into ``dest``.

    Raises if the zip is corrupt. Entries that aren't plain ``<name>.parquet``
    files (no folders, no ``..``) are ignored."""
    dest.mkdir(parents=True, exist_ok=True)
    names = []
    with zipfile.ZipFile(zip_path) as zf:
        bad = zf.testzip()
        if bad is not None:
            raise zipfile.BadZipFile(f"{zip_path.name}: corrupt member {bad}")
        for info in zf.infolist():
            name = info.filename
            if info.is_dir() or not _SAFE_MEMBER.match(name):
                logger.warning("Ignoring unexpected zip entry %r in %s", name, zip_path.name)
                continue
            tmp = dest / (name + ".tmp")
            with zf.open(info) as src, open(tmp, "wb") as dst:
                for chunk in iter(lambda: src.read(1 << 20), b""):
                    dst.write(chunk)
            tmp.replace(dest / name)
            names.append(name)
    return names


def read_manifest(src: Path) -> dict[str, str]:
    p = src / MANIFEST_NAME
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text()).get("files", {})
    except Exception:
        return {}


def write_manifest(src: Path, files: dict[str, str]) -> None:
    (src / MANIFEST_NAME).write_text(json.dumps({"files": files}, indent=1, sort_keys=True))


def changed_assets(
    groups: dict[str, dict[str, Path]],
    manifest: dict[str, str],
) -> tuple[list[str], dict[str, str]]:
    """Assets whose ticker files differ from what was downloaded, plus the new
    name->sha map for every local file."""
    hashes = {name: sha256_file(p) for g in groups.values() for name, p in g.items()}
    changed = []
    for aname, members in sorted(groups.items()):
        before = {n: h for n, h in manifest.items() if group_key(n) == aname}
        now = {n: hashes[n] for n in members}
        if before != now:
            changed.append(aname)
    return changed, hashes


def group_key(file_name: str) -> str:
    return asset_name(shard_label(file_name[: -len(".parquet")]))


def pick_assets(assets: list[dict]) -> dict[str, dict]:
    """Choose which release asset to download for each zip name.

    The normal asset wins. If only the temporary ``.new`` copy exists (a run
    died between deleting the old asset and renaming the new one) it is used.
    If both exist, the fully-uploaded ``.new`` is the newer data, so it wins."""
    by_name = {a["name"]: a for a in assets if a.get("state", "uploaded") == "uploaded"}
    chosen = {}
    for name in all_asset_names():
        tmp = by_name.get(name + TEMP_SUFFIX)
        base = by_name.get(name)
        if tmp is not None:
            chosen[name] = tmp
        elif base is not None:
            chosen[name] = base
    return chosen


# ---- GitHub API client --------------------------------------------------------

class GitHubReleases:
    """The handful of release endpoints we need, with simple retries."""

    def __init__(self, repo: str, token: str, session=None):
        import requests
        self.repo = repo
        self.s = session or requests.Session()
        self.s.headers.update({
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "watchtower-market-data",
        })

    def _req(self, method: str, url: str, ok=(200, 201, 204), **kw):
        """Send a request, retrying server errors, rate limits and dropped
        connections (up to 4 tries with a growing pause)."""
        import requests
        last = None
        for attempt in range(4):
            if attempt:
                time.sleep(5 * attempt)
                if "data" in kw and hasattr(kw["data"], "seek"):
                    kw["data"].seek(0)
            try:
                r = self.s.request(method, url, timeout=600, **kw)
            except requests.RequestException as e:  # connection reset, timeout, ...
                last = e
                continue
            if r.status_code in ok or r.status_code == 404:
                return r
            last = r
            if r.status_code < 500 and r.status_code not in (403, 429):
                break
        if isinstance(last, Exception):
            raise RuntimeError(f"{method} {url} failed: {last}")
        raise RuntimeError(f"{method} {url} -> {last.status_code}: {last.text[:300]}")

    def get_release(self, tag: str) -> dict | None:
        r = self._req("GET", f"{API}/repos/{self.repo}/releases/tags/{tag}")
        return None if r.status_code == 404 else r.json()

    def create_release(self, tag: str) -> dict:
        body = (
            "Per-ticker market data for the EOD pipeline (option chains + underlying "
            "price, one parquet per ticker), bundled into zips by first letter. "
            "Updated automatically by the EOD workflow — do not edit by hand."
        )
        r = self._req("POST", f"{API}/repos/{self.repo}/releases", json={
            "tag_name": tag, "name": "Market data (per-ticker parquet)", "body": body,
            "prerelease": True, "make_latest": "false",
        })
        if r.status_code == 404:
            raise RuntimeError("Could not create the release (404) — does the token have contents: write?")
        return r.json()

    def list_assets(self, release_id: int) -> list[dict]:
        out, page = [], 1
        while True:
            r = self._req("GET", f"{API}/repos/{self.repo}/releases/{release_id}/assets",
                          params={"per_page": 100, "page": page})
            batch = r.json() if r.status_code == 200 else []
            out.extend(batch)
            if len(batch) < 100:
                return out
            page += 1

    def download_asset(self, asset_id: int, out: Path) -> None:
        r = self._req("GET", f"{API}/repos/{self.repo}/releases/assets/{asset_id}",
                      headers={"Accept": "application/octet-stream"}, stream=True)
        if r.status_code != 200:
            raise RuntimeError(f"download of asset {asset_id} failed: {r.status_code}")
        with open(out, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)

    def upload_asset(self, release_id: int, name: str, path: Path) -> dict:
        with open(path, "rb") as f:
            r = self._req(
                "POST", f"{UPLOADS}/repos/{self.repo}/releases/{release_id}/assets",
                params={"name": name},
                headers={"Content-Type": "application/zip",
                         "Content-Length": str(path.stat().st_size)},
                data=f,
            )
        if r.status_code not in (200, 201):
            raise RuntimeError(f"upload of {name} failed: {r.status_code}")
        return r.json()

    def delete_asset(self, asset_id: int) -> None:
        self._req("DELETE", f"{API}/repos/{self.repo}/releases/assets/{asset_id}")

    def rename_asset(self, asset_id: int, name: str) -> None:
        r = self._req("PATCH", f"{API}/repos/{self.repo}/releases/assets/{asset_id}",
                      json={"name": name})
        if r.status_code != 200:
            raise RuntimeError(f"rename of asset {asset_id} to {name} failed: {r.status_code}")


# ---- Commands -------------------------------------------------------------------

def download(gh: GitHubReleases, tag: str, dest: Path) -> int:
    release = gh.get_release(tag)
    if release is None:
        logger.warning("Release %r does not exist yet.", tag)
        return 3
    chosen = pick_assets(gh.list_assets(release["id"]))
    if not chosen:
        logger.warning("Release %r has no market-data assets yet.", tag)
        return 3

    dest.mkdir(parents=True, exist_ok=True)
    total = 0
    with tempfile.TemporaryDirectory() as td:
        for name, asset in sorted(chosen.items()):
            zpath = Path(td) / name
            gh.download_asset(asset["id"], zpath)
            got = unpack_zip(zpath, dest)
            total += len(got)
            logger.info("Downloaded %s (%.1f MB, %d tickers)", asset["name"],
                        zpath.stat().st_size / 1e6, len(got))
            zpath.unlink()
    write_manifest(dest, {n: sha256_file(p) for n, p in local_files(dest).items()})
    logger.info("Market data ready: %d ticker files in %s", total, dest)
    return 0


def upload(gh: GitHubReleases, tag: str, src: Path, force: bool = False) -> int:
    files = local_files(src)
    manifest = read_manifest(src)
    if not files:
        logger.error("No ticker parquets in %s — nothing to upload.", src)
        return 1
    # Guard against wiping history: a run that somehow lost most of the files it
    # downloaded must not overwrite the release with the remains.
    if manifest and len(files) < 0.9 * len(manifest) and not force:
        logger.error("Only %d ticker files locally vs %d downloaded — refusing to upload "
                     "(use --force if this is intended).", len(files), len(manifest))
        return 1
    missing = sorted(set(manifest) - set(files))
    if missing and not force:
        logger.warning("%d downloaded ticker files are gone locally (e.g. %s); their "
                       "zips will be rebuilt without them.", len(missing), missing[:5])

    groups = group_by_asset(files)
    changed, hashes = changed_assets(groups, manifest)
    if not changed:
        logger.info("No market-data changes to upload.")
        return 0

    release = gh.get_release(tag)
    if release is None:
        logger.info("Creating release %r.", tag)
        release = gh.create_release(tag)
    rid = release["id"]
    existing = {a["name"]: a for a in gh.list_assets(rid)}

    with tempfile.TemporaryDirectory() as td:
        for i, name in enumerate(changed):
            if i:
                time.sleep(1.0)  # stay well clear of GitHub's per-minute limits
            zpath = pack_zip(groups[name], Path(td) / name)
            old = existing.get(name)
            # A complete temp copy left by a crashed run blocks the upload name.
            # It holds the newest data (download preferred it), so promote it to
            # the real name rather than deleting it: the release must never be
            # left without a complete copy of this zip, even for a moment.
            stale_tmp = existing.get(name + TEMP_SUFFIX)
            if stale_tmp is not None:
                if old is not None:
                    gh.delete_asset(old["id"])
                gh.rename_asset(stale_tmp["id"], name)
                old = stale_tmp
            new = gh.upload_asset(rid, name + TEMP_SUFFIX, zpath)
            if old is not None:
                gh.delete_asset(old["id"])
            gh.rename_asset(new["id"], name)
            logger.info("Uploaded %s (%.1f MB, %d tickers)", name,
                        zpath.stat().st_size / 1e6, len(groups[name]))
            zpath.unlink()

    write_manifest(src, hashes)
    logger.info("Market data uploaded: %d of %d zips changed.", len(changed), len(groups))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["download", "upload"])
    ap.add_argument("--dir", type=Path, default=DEFAULT_DIR, help="local market-data folder")
    ap.add_argument("--tag", default=os.environ.get("MARKET_DATA_RELEASE_TAG", DEFAULT_TAG))
    ap.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY"))
    ap.add_argument("--force", action="store_true", help="upload even if many files are missing")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if not token or not args.repo:
        logger.error("Set GITHUB_TOKEN (or GH_TOKEN) and GITHUB_REPOSITORY (or --repo).")
        return 1
    gh = GitHubReleases(args.repo, token)
    if args.command == "download":
        return download(gh, args.tag, args.dir)
    return upload(gh, args.tag, args.dir, force=args.force)


if __name__ == "__main__":
    sys.exit(main())
