#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
LAUNCH_AGENTS_DIR="$HOME/Library/LaunchAgents"
LABEL="com.codex.stock-surprise-monthly"
PLIST_PATH="$LAUNCH_AGENTS_DIR/${LABEL}.plist"
GUI_UID="$(id -u)"
LOG_DIR="$REPO_DIR/value_strategy/output/monitor"

mkdir -p "$LAUNCH_AGENTS_DIR" "$LOG_DIR"

cat > "$PLIST_PATH" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
  <dict>
    <key>Label</key>
    <string>${LABEL}</string>
    <key>ProgramArguments</key>
    <array>
      <string>/bin/bash</string>
      <string>${REPO_DIR}/scripts/refresh_stock_surprise_monthly.command</string>
    </array>
    <key>WorkingDirectory</key>
    <string>${REPO_DIR}</string>
    <key>EnvironmentVariables</key>
    <dict>
      <key>MPLCONFIGDIR</key>
      <string>${REPO_DIR}/.mplconfig</string>
    </dict>
    <key>RunAtLoad</key>
    <false/>
    <key>StartCalendarInterval</key>
    <array>
      <dict><key>Day</key><integer>1</integer><key>Hour</key><integer>15</integer><key>Minute</key><integer>20</integer></dict>
      <dict><key>Day</key><integer>2</integer><key>Hour</key><integer>15</integer><key>Minute</key><integer>20</integer></dict>
      <dict><key>Day</key><integer>3</integer><key>Hour</key><integer>15</integer><key>Minute</key><integer>20</integer></dict>
      <dict><key>Day</key><integer>4</integer><key>Hour</key><integer>15</integer><key>Minute</key><integer>20</integer></dict>
      <dict><key>Day</key><integer>5</integer><key>Hour</key><integer>15</integer><key>Minute</key><integer>20</integer></dict>
      <dict><key>Day</key><integer>6</integer><key>Hour</key><integer>15</integer><key>Minute</key><integer>20</integer></dict>
      <dict><key>Day</key><integer>7</integer><key>Hour</key><integer>15</integer><key>Minute</key><integer>20</integer></dict>
      <dict><key>Day</key><integer>8</integer><key>Hour</key><integer>15</integer><key>Minute</key><integer>20</integer></dict>
      <dict><key>Day</key><integer>9</integer><key>Hour</key><integer>15</integer><key>Minute</key><integer>20</integer></dict>
      <dict><key>Day</key><integer>10</integer><key>Hour</key><integer>15</integer><key>Minute</key><integer>20</integer></dict>
    </array>
    <key>StandardOutPath</key>
    <string>${LOG_DIR}/stock_surprise_monthly.stdout.log</string>
    <key>StandardErrorPath</key>
    <string>${LOG_DIR}/stock_surprise_monthly.stderr.log</string>
  </dict>
</plist>
PLIST

launchctl bootout "gui/${GUI_UID}/${LABEL}" >/dev/null 2>&1 || true
launchctl bootstrap "gui/${GUI_UID}" "$PLIST_PATH"
launchctl print "gui/${GUI_UID}/${LABEL}" | sed -n '1,25p'
printf 'Installed and loaded %s -> %s\n' "$LABEL" "$PLIST_PATH"
