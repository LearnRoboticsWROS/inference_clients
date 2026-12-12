#!/usr/bin/env bash
# Start the v2 services at power-on and restart them on failure, WITHOUT sudo:
# systemd user units of the account that runs the machine.
#   deploy/install_user.sh            install + enable + start (a stack started by hand is stopped first)
#   deploy/install_user.sh remove     stop + disable + remove (back to scripts/v2.sh by hand)
# Afterwards scripts/v2.sh start|stop|restart|status|console drives these units.
# Start at power-on: this account logs in by itself on the Jetson (gdm AutomaticLogin) and the units
# start with it; "linger" makes them start even without that login (the script tries to switch it on).
# At login the desktop also opens the browser on the console (~/.config/autostart, scripts/open_console.sh).
set -euo pipefail
[ "$(id -u)" != 0 ] || { echo "run as the machine user, without sudo"; exit 1; }
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")"; pwd)"
UDIR="$HOME/.config/systemd/user"
UNITS="big400-vision big400-orchestrator big400-console"
if [ "${1:-install}" = remove ]; then
  systemctl --user disable --now $UNITS 2>/dev/null || true
  for u in $UNITS; do rm -f "$UDIR/$u.service"; done
  rm -f "$HOME/.config/autostart/big400-console-browser.desktop"
  systemctl --user daemon-reload; echo "removed: start by hand with scripts/v2.sh start"; exit 0
fi
for u in $UNITS; do
  if [ "$(systemctl is-enabled "$u" 2>/dev/null || true)" = enabled ]; then
    echo "$u is enabled as a system unit: run 'sudo deploy/install_systemd.sh remove' first"; exit 1
  fi
done
"$HERE/../scripts/v2.sh" stop
mkdir -p "$UDIR"
for u in $UNITS; do
  sed -e '/^User=/d' -e '/^After=network.target/d' -e 's/^WantedBy=.*/WantedBy=default.target/' "$HERE/$u.service" > "$UDIR/$u.service"
done
systemctl --user daemon-reload
systemctl --user enable $UNITS
systemctl --user start $UNITS
# the desktop opens the browser on the console at login: the operator finds the page already there
mkdir -p "$HOME/.config/autostart"
install -m 644 "$HERE/big400-console-browser.desktop" "$HOME/.config/autostart/"
if loginctl enable-linger "$USER" 2>/dev/null; then echo "linger on: the services start at boot even without a login"
else echo "linger not switched on (needs: sudo loginctl enable-linger $USER); the services start with the automatic login"; fi
"$HERE/../scripts/v2.sh" status
