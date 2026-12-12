#!/usr/bin/env bash
# Install the v2 services as SYSTEM units (needs sudo). The usual way on this machine is deploy/install_user.sh,
# which needs no sudo; use one or the other, never both.
# Install the v2 services so that they start at boot and restart on failure.
#   sudo deploy/install_systemd.sh          install + enable + start
#   sudo deploy/install_systemd.sh remove   stop + disable + remove
# The old v1 units (big400-lip-client, big400-body-client, big400-bodycl-client) are left
# disabled; the old big400-orchestrator.service file is replaced (a copy is kept as .v1.bak).
set -euo pipefail
[ "$(id -u)" = 0 ] || { echo "run with sudo"; exit 1; }
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")"; pwd)"
if [ "${1:-install}" = remove ]; then
  systemctl disable --now big400-vision big400-orchestrator big400-console || true
  rm -f /etc/systemd/system/big400-vision.service /etc/systemd/system/big400-orchestrator.service /etc/systemd/system/big400-console.service
  [ -f /etc/systemd/system/big400-orchestrator.service.v1.bak ] && mv /etc/systemd/system/big400-orchestrator.service.v1.bak /etc/systemd/system/big400-orchestrator.service
  systemctl daemon-reload; echo "removed"; exit 0
fi
[ -f /etc/systemd/system/big400-orchestrator.service ] && [ ! -f /etc/systemd/system/big400-orchestrator.service.v1.bak ] && \
  cp /etc/systemd/system/big400-orchestrator.service /etc/systemd/system/big400-orchestrator.service.v1.bak
[ -f "$(getent passwd "${SUDO_USER:-nvidia}" | cut -d: -f6)/.config/systemd/user/big400-vision.service" ] && \
  { echo "the services are installed as user units: run deploy/install_user.sh remove first"; exit 1; }
install -m 644 "$HERE/big400-vision.service" "$HERE/big400-orchestrator.service" "$HERE/big400-console.service" /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now big400-vision big400-orchestrator big400-console
systemctl --no-pager --lines=0 status big400-vision big400-orchestrator big400-console || true
echo "logs: journalctl -u big400-vision -u big400-orchestrator -u big400-console -f"
