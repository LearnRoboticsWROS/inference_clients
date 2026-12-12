#!/usr/bin/env bash
# BIG400 v2 stack (big400.vision + big400.orchestrator + big400.console).
#   scripts/v2.sh start | stop | restart | status | logs | console
# When the services are installed with deploy/install_user.sh (start at power-on, restart on failure)
# these commands drive the systemd user units; otherwise the three programs are started by hand here.
set -u
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.."; pwd)"
RUN=/tmp/big400; LOGS="$HOME/big400_logs"
PY="$REPO/.venv-edge/bin/python"
mkdir -p "$RUN" "$LOGS"; cd "$REPO"

env_setup() {
  set -a; [ -f config/secrets.env ] && . config/secrets.env; set +a
  export MVCAM_COMMON_RUNENV=/opt/MVS/lib
  export LD_LIBRARY_PATH="/opt/MVS/lib/aarch64:/opt/MVS/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
  export PYTHONPATH="$REPO"          # do not inherit ROS / user site-packages
  export PYTHONNOUSERSITE=1
}
UNITS="big400-vision big400-orchestrator big400-console"
managed() { [ -f "$HOME/.config/systemd/user/big400-vision.service" ]; }
alive() {
  if managed; then systemctl --user is-active --quiet "big400-$1"; return; fi
  [ -f "$RUN/$1.pid" ] && kill -0 "$(cat "$RUN/$1.pid")" 2>/dev/null
}

start() {
  if managed; then
    systemctl --user start $UNITS && echo "services started (systemd user units)"; return
  fi
  if pgrep -f "lip_client|body_client|body_cl_client|orchestrator_modbus" >/dev/null; then
    echo "the v1 stack is running (tmux session big400?). Stop it first: tmux kill-session -t big400"; exit 1
  fi
  env_setup
  for svc in vision orchestrator console; do
    if alive $svc; then echo "$svc already running (pid $(cat $RUN/$svc.pid))"; continue; fi
    setsid nohup "$PY" -u -m big400.$svc "$@" >> "$LOGS/$svc.out" 2>&1 < /dev/null &
    echo $! > "$RUN/$svc.pid"; echo "$svc started (pid $!)"
  done
}
stop() {
  if managed; then
    systemctl --user stop big400-console big400-orchestrator big400-vision && echo "services stopped (systemd user units)"; return
  fi
  for svc in console orchestrator vision; do
    if alive $svc; then
      pid=$(cat "$RUN/$svc.pid"); kill "$pid" 2>/dev/null
      for _ in $(seq 1 50); do kill -0 "$pid" 2>/dev/null || break; sleep 0.1; done
      kill -9 "$pid" 2>/dev/null; echo "$svc stopped"
    fi
    rm -f "$RUN/$svc.pid"
  done
}
status() {
  for svc in vision orchestrator console; do
    if managed; then echo "$svc: $(systemctl --user is-active "big400-$svc") (systemd, pid $(systemctl --user show -p MainPID --value "big400-$svc"))"
    else alive $svc && echo "$svc: running (pid $(cat $RUN/$svc.pid))" || echo "$svc: stopped"; fi
  done
  echo "--- last vision log lines"; tail -n 6 "$LOGS/vision.log" 2>/dev/null
  echo "--- last cycles"; tail -n 5 "$LOGS/orchestrator.log" 2>/dev/null | grep cycle
}
case "${1:-status}" in
  start) shift; start "$@";;
  stop) stop;;
  restart) stop; shift; start "$@";;
  status) status;;
  console)   # restart only the web console; the inspection keeps running
    if managed; then systemctl --user restart big400-console && echo "console restarted (systemd user unit)"; exit 0; fi
    if alive console; then kill "$(cat "$RUN/console.pid")" 2>/dev/null; sleep 0.5; fi
    env_setup
    setsid nohup "$PY" -u -m big400.console >> "$LOGS/console.out" 2>&1 < /dev/null &
    echo $! > "$RUN/console.pid"; echo "console restarted (pid $!)";;
  logs) tail -F "$LOGS/vision.log" "$LOGS/orchestrator.log";;
  *) echo "usage: $0 start|stop|restart|status|logs|console"; exit 2;;
esac
