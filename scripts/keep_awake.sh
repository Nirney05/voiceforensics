#!/usr/bin/env bash
# Run a command with shutdown, sleep, idle suspend and lid-close suspend blocked until it ends (Linux with systemd).
# Usage: scripts/keep_awake.sh vf -c configs/data/asvspoof2019_la.yaml real-run --stage pilot
# Also holds the performance power profile while the command runs; the old profile returns afterwards.
# It cannot help if the power runs out: refuse to start on battery.
set -euo pipefail
[ $# -gt 0 ] || { echo "usage: $0 command [args...]" >&2; exit 2; }
for s in /sys/class/power_supply/*; do
  if [ "$(cat "$s/type" 2>/dev/null)" = Battery ] && [ "$(cat "$s/status" 2>/dev/null)" = Discharging ]; then
    echo "Plug in the charger first: this laptop is running on battery." >&2
    exit 1
  fi
done
fast=()
if command -v powerprofilesctl >/dev/null && powerprofilesctl list | grep -q 'performance:'; then
  fast=(powerprofilesctl launch --profile performance --reason "Training in progress")
fi
exec systemd-inhibit --what=shutdown:sleep:idle:handle-lid-switch --mode=block \
  --who=VoiceForensics --why="Training in progress" "${fast[@]}" "$@"
