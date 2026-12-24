#!/bin/bash
# Weekly nudge to keep labeling the human gold set (macOS).
# Shows progress; "Label now" opens Terminal on `agent-lore gold`, which resumes where you stopped.
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO"

status="$(uv run --quiet agent-lore gold --status)"
read -r labeled real remaining <<<"$(python3 -c 'import json,sys; s=json.loads(sys.argv[1]); print(s["labeled"], s["real"], s["remaining"])' "$status")"

if [ "$remaining" -eq 0 ]; then
  exit 0
fi

msg="Gold set: ${labeled} labeled (${real} real problems), ${remaining} to go. You can quit any time; it resumes."
choice="$(osascript -e "button returned of (display dialog \"${msg}\" with title \"agent-lore\" buttons {\"Later\", \"Label now\"} default button \"Label now\" giving up after 3600)" || true)"

if [ "$choice" = "Label now" ]; then
  osascript -e "tell application \"Terminal\" to do script \"cd '${REPO}' && uv run agent-lore gold\"" -e 'tell application "Terminal" to activate' >/dev/null
fi
