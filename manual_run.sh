#!/usr/bin/env bash
# Mirrors .github/workflows/eod.yml for manual runs from a Codespace.
set -euo pipefail

BRANCH=main

REPO_ROOT=$(git rev-parse --show-toplevel)
cd "$REPO_ROOT"

if [ -n "$(git status --porcelain)" ]; then
    echo "Working tree is dirty. Commit or stash changes before running." >&2
    git status --short >&2
    exit 1
fi

git fetch origin
git pull --rebase origin "$BRANCH"

if [ ! -x .venv/bin/python ]; then
    echo "No usable venv interpreter — rebuilding."
    rm -rf .venv
    python3 -m venv .venv
fi

if .venv/bin/python -c 'import numpy, pandas, scipy, pyarrow, matplotlib, yfinance, cloudscraper, bs4, yaml, requests' 2>/dev/null; then
    echo "Cached venv is usable — skipping install."
else
    echo "Dependency import check failed — installing."
    .venv/bin/python -m pip install --upgrade pip
    .venv/bin/python -m pip install -r requirements.txt
    .venv/bin/python -m pip install -e .
fi

# Per-ticker market data (data/market/, git-ignored) lives in the repo's
# "market-data" release. Needs a token that can write releases: GITHUB_TOKEN /
# GH_TOKEN, or a logged-in `gh` CLI.
if [ -z "${GITHUB_TOKEN:-}" ] && [ -z "${GH_TOKEN:-}" ] && command -v gh >/dev/null; then
    GITHUB_TOKEN=$(gh auth token)
    export GITHUB_TOKEN
fi
REPO_SLUG=$(git remote get-url origin | sed -E 's#(\.git)?$##; s#^.*github\.com[:/]##')

set +e
.venv/bin/python scripts/market_data_release.py download --repo "$REPO_SLUG"
rc=$?
set -e
if [ "$rc" -eq 3 ]; then
    echo "No market-data release yet — migrating the old data/chains snapshots (one-time)."
    .venv/bin/python scripts/migrate_chains_to_ticker_parquet.py --fetch-prices
elif [ "$rc" -ne 0 ]; then
    exit "$rc"
fi

.venv/bin/python -m gamma_workflow.run_eod

.venv/bin/python scripts/market_data_release.py upload --repo "$REPO_SLUG"

# Keep the last 10 run dates of per-ticker signal notes; older ones are checked
# against (and if needed copied into) data/techsignal_log.parquet before deletion.
.venv/bin/python scripts/prune_techsignal_notes.py --keep-days 10

git add data/

if git diff --cached --quiet; then
    echo "No changes to commit."
    exit 0
fi

DATE=$(date -u +%Y-%m-%d)
MESSAGE_SUFFIX="${1:-EOD pipeline}"
git commit -m "Manual run ${DATE}: ${MESSAGE_SUFFIX}"

git pull --rebase origin "$BRANCH"
git push
