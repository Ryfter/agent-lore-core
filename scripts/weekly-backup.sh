#!/bin/bash
# Weekly backup (macOS): copy new agent chats into the raw tree, write this week's archive,
# then send archives to the archive host, which checks each checksum.
# Runs from launchd (com.agent-lore.weekly-backup). The copy is append-only, so a rerun is safe.
set -euo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"
echo "== $(date '+%Y-%m-%d %H:%M %Z')"
uv run --quiet agent-lore collect
uv run --quiet agent-lore archive
uv run --quiet agent-lore push
# Accepted fixes that were merged since last week go live for the outcome check on the archive host.
# Not part of the backup: a failure here must not fail the run.
uv run --quiet agent-lore review sync || echo "review sync failed (ignored)"
