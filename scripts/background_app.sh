#!/bin/sh
# Keep the app running on this Mac: starts at login and restarts if it stops.
set -eu
label=com.matchday.predictor
port=8501
project_dir=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
plist="$HOME/Library/LaunchAgents/$label.plist"
log="$HOME/Library/Logs/matchday-predictor.log"
domain="gui/$(id -u)"

case "${1:-}" in
install)
    launchctl bootout "$domain/$label" 2>/dev/null || true
    sleep 1
    if lsof -nP -iTCP:$port -sTCP:LISTEN >/dev/null 2>&1; then
        echo "Port $port is in use. Stop the app that is already running, then try again." >&2
        exit 1
    fi
    mkdir -p "$HOME/Library/LaunchAgents" "$HOME/Library/Logs"
    cat > "$plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>$label</string>
  <key>ProgramArguments</key><array>
    <string>/bin/sh</string><string>$project_dir/run_app.sh</string>
    <string>--server.headless=true</string><string>--server.address=127.0.0.1</string>
    <string>--server.port=$port</string>
  </array>
  <key>WorkingDirectory</key><string>$project_dir</string>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>ThrottleInterval</key><integer>30</integer>
  <key>StandardOutPath</key><string>$log</string>
  <key>StandardErrorPath</key><string>$log</string>
</dict></plist>
PLIST
    plutil -lint "$plist" >/dev/null
    launchctl bootstrap "$domain" "$plist"
    echo "Running at http://localhost:$port. Log: $log"
    ;;
uninstall)
    launchctl bootout "$domain/$label" 2>/dev/null || true
    rm -f "$plist"
    echo "Background app removed."
    ;;
status)
    launchctl print "$domain/$label" 2>/dev/null | grep -E "state =|pid =" || echo "Not installed."
    ;;
*)
    echo "Usage: $0 install|uninstall|status" >&2
    exit 2
    ;;
esac
