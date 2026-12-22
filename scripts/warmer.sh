#!/usr/bin/env bash
# CPU warmer: one SCHED_IDLE spinner per logical CPU (below nice 19), kept running until stopped.
# It freezes them all (SIGSTOP) while anything else uses more than PAUSE_CORES cores, since SMT
# siblings share a core even at idle priority, and resumes after QUIET_S seconds under RESUME_CORES.
#
#   warmer.sh [start]   start, detached from the terminal
#   warmer.sh status    warming, paused, or not running
#   warmer.sh stop      stop it
#   warmer.sh run       the warmer itself, in the foreground (what start detaches)
#
# State and log in ~/warmer/. From another machine, scripts/launch_warmer.sh copies this file over and runs it.
set -uo pipefail
PAUSE_CORES=${PAUSE_CORES:-1.0}; RESUME_CORES=${RESUME_CORES:-0.5}; QUIET_S=${QUIET_S:-30}; EVERY=2
DIR=$HOME/warmer; PIDF=$DIR/warmer.pid; LOG=$DIR/warmer.log
self=$(readlink -f "$0")
running() { [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; }
others() { ps -eo user:32=,pid=,args= | awk -v me="$(id -un)" '$1 != me && $0 ~ /warmer(\.sh)? run$/ {print $1, $2}'; }
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }

run() {
  mkdir -p "$DIR"; echo $$ > "$PIDF"
  local n tck pids=() state=run quiet=0 b0 m0 b1 m1 other
  n=$(nproc); tck=$(getconf CLK_TCK)
  for _ in $(seq "$n"); do chrt --idle 0 nice -n 19 sh -c 'while :; do :; done' & pids+=($!); done
  trap 'kill -CONT "${pids[@]}" 2>/dev/null; kill "${pids[@]}" 2>/dev/null; log stopped; rm -f "$PIDF"; exit 0' TERM INT HUP
  busy() { awk '/^cpu /{print $2+$3+$4+$7+$8+$9}' /proc/stat; }
  mine() { local s=0 p f; for p in "${pids[@]}"; do read -r -a f < "/proc/$p/stat" 2>/dev/null && s=$((s + f[13] + f[14])); done; echo $s; }
  log "started $n spinners (SCHED_IDLE, nice 19), pause > $PAUSE_CORES cores of other load, resume after ${QUIET_S}s < $RESUME_CORES"
  b0=$(busy); m0=$(mine)
  while :; do
    sleep $EVERY & wait $!
    b1=$(busy); m1=$(mine)
    other=$(awk -v d=$(( (b1 - b0) - (m1 - m0) )) -v t="$tck" -v e=$EVERY 'BEGIN{printf "%.2f", d/t/e}')
    b0=$b1; m0=$m1
    if [ $state = run ] && awk -v o="$other" -v p="$PAUSE_CORES" 'BEGIN{exit !(o > p)}'; then
      kill -STOP "${pids[@]}"; state=paused; quiet=0; log "paused: other load $other cores"
    elif [ $state = paused ]; then
      if awk -v o="$other" -v r="$RESUME_CORES" 'BEGIN{exit !(o < r)}'; then quiet=$((quiet + EVERY)); else quiet=0; fi
      if [ $quiet -ge "$QUIET_S" ]; then kill -CONT "${pids[@]}"; state=run; log "resumed: other load $other cores for ${QUIET_S}s"; fi
    fi
  done
}

case ${1:-start} in
  start)
    if running; then echo "warmer already running"; exit 0; fi
    o=$(others); if [ -n "$o" ]; then echo "another user's warmer is running ($o): two would keep pausing each other"; exit 1; fi
    mkdir -p "$DIR"
    setsid nohup "$self" run > "$DIR/stderr.log" 2>&1 < /dev/null &
    sleep 2
    if running; then echo "warmer started"; else echo "warmer failed to start:"; cat "$DIR/stderr.log"; exit 1; fi ;;
  stop)
    if running; then kill "$(cat "$PIDF")"; echo "warmer stopped"; else echo "warmer not running"; fi ;;
  status)
    if running; then
      if ps -o stat= --ppid "$(cat "$PIDF")" | grep -q '^T'; then echo "paused (other work running)"; else echo "warming"; fi
      tail -3 "$LOG"
    else
      echo "warmer not running"; o=$(others); if [ -n "$o" ]; then echo "another user's warmer is running: $o"; fi
    fi ;;
  run) run ;;
  *) echo "usage: $0 [start|stop|status|run]" >&2; exit 2 ;;
esac
