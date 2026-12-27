#!/bin/bash
# Nightly send (macOS): copy new agent chats into the raw tree, write this week's archive and send it, so the
# archive host's night run has today's work. Runs from launchd (com.agent-lore.nightly).
# No ingest or diary here, on purpose: those run on the archive host (nightly.ps1).
set -euo pipefail
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
export PYTHONUTF8=1
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"
echo "== $(date '+%Y-%m-%d %H:%M %Z')"
# One Mac run at a time: after sleep, launchd can start this and the weekly job together, and they write the same
# temp files. The lock holds its owner's process id, so a run that died frees it at once. A lock with no id is
# freed after 2 hours, and any lock after a day (a reboot can hand the id to another program).
# Keep the same block in weekly-backup.sh.
LOCK="$HOME/.cache/agent-lore.lock"
mkdir -p "$HOME/.cache"
until mkdir "$LOCK" 2>/dev/null; do
    owner=$(cat "$LOCK/pid" 2>/dev/null || true)
    age=$(($(date +%s) - $(stat -c %Y "$LOCK" 2>/dev/null || stat -f %m "$LOCK" 2>/dev/null || date +%s)))
    stale=7200
    [ -n "$owner" ] && stale=86400
    if { [ -n "$owner" ] && ! kill -0 "$owner" 2>/dev/null; } || [ "$age" -gt "$stale" ]; then
        rm -f "$LOCK/pid"
        rmdir "$LOCK" 2>/dev/null && continue
    fi
    sleep 60
done
echo $$ > "$LOCK/pid"
trap 'rm -f "$LOCK/pid"; rmdir "$LOCK" 2>/dev/null || true' EXIT
uv run --quiet agent-lore collect
uv run --quiet agent-lore archive
uv run --quiet agent-lore push
uv run --quiet agent-lore usage >/dev/null  # model call counts; LM Studio's logs may not last
