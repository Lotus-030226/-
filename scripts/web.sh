#!/usr/bin/env bash
# Start, stop or show the local web app (research prototype).
# Usage: scripts/web.sh start|stop|status
# The app listens on 127.0.0.1 only. Pid file and log go to outputs/web/ (git ignored).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HOST="127.0.0.1"
PORT="${CMR_WEB_PORT:-8786}"
DIR="$ROOT/outputs/web"
PID_FILE="$DIR/web.pid"
LOG_FILE="$DIR/web.log"

running_pid() {
  if [[ -f "$PID_FILE" ]]; then
    local pid
    pid="$(cat "$PID_FILE")"
    if [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null; then
      echo "$pid"
      return 0
    fi
  fi
  return 1
}

health() {
  curl -fsS --max-time 2 "http://$HOST:$PORT/healthz" >/dev/null 2>&1
}

start() {
  if pid="$(running_pid)"; then
    echo "already running: pid $pid, http://$HOST:$PORT"
    return 0
  fi
  if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
    echo "port $PORT is in use by another process:" >&2
    lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >&2 || true
    return 1
  fi
  mkdir -p "$DIR"
  chmod 700 "$DIR"
  cd "$ROOT"
  # A new session (nohup + own process group) keeps the server alive after this shell ends.
  nohup uv run cmr web --host "$HOST" --port "$PORT" >>"$LOG_FILE" 2>&1 &
  echo $! >"$PID_FILE"
  for _ in $(seq 1 60); do
    if health; then
      echo "started: pid $(cat "$PID_FILE"), http://$HOST:$PORT (log: outputs/web/web.log)"
      return 0
    fi
    if ! running_pid >/dev/null; then
      echo "the server stopped during start; see outputs/web/web.log" >&2
      rm -f "$PID_FILE"
      return 1
    fi
    sleep 1
  done
  echo "no answer from http://$HOST:$PORT/healthz after 60 s; see outputs/web/web.log" >&2
  return 1
}

stop() {
  local pid
  if ! pid="$(running_pid)"; then
    rm -f "$PID_FILE"
    echo "not running"
    return 0
  fi
  # Stops the uv process and its child (the Python server process).
  pkill -TERM -P "$pid" 2>/dev/null || true
  kill -TERM "$pid" 2>/dev/null || true
  for _ in $(seq 1 20); do
    if ! kill -0 "$pid" 2>/dev/null && ! lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
      rm -f "$PID_FILE"
      echo "stopped"
      return 0
    fi
    sleep 0.5
  done
  pkill -KILL -P "$pid" 2>/dev/null || true
  kill -KILL "$pid" 2>/dev/null || true
  rm -f "$PID_FILE"
  echo "stopped (forced)"
}

status() {
  local pid
  if pid="$(running_pid)"; then
    if health; then
      echo "running: pid $pid, http://$HOST:$PORT"
    else
      echo "process $pid runs, but http://$HOST:$PORT/healthz does not answer"
    fi
    return 0
  fi
  echo "not running"
  return 3
}

case "${1:-}" in
  start) start ;;
  stop) stop ;;
  status) status ;;
  *) echo "usage: scripts/web.sh start|stop|status" >&2; exit 2 ;;
esac
