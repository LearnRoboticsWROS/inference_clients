#!/usr/bin/env bash
# Open the BIG400 console in the browser. Started by the desktop at login (deploy/install_user.sh puts
# deploy/big400-console-browser.desktop in ~/.config/autostart), so the operator finds the page already open.
# Waits until the console answers: no error page while the services are still starting.
URL="${1:-http://localhost:8080}"
for _ in $(seq 1 90); do curl -s -m 2 -o /dev/null "$URL" && break; sleep 2; done
BROWSER="$(command -v firefox || echo /opt/firefox/firefox)"
exec "$BROWSER" "$URL"
