#!/usr/bin/env bash
# Warm up a remote host with scripts/warmer.sh: an idle-priority CPU load that freezes while real work runs.
#
#   scripts/launch_warmer.sh                start on bighome
#   scripts/launch_warmer.sh stop|status    stop it, or show warming / paused / waiting / not running
#   scripts/launch_warmer.sh start HOST     another SSH host
#
# Thresholds pass through to the host, e.g. PAUSE_CORES=2 scripts/launch_warmer.sh (defaults in warmer.sh).
# On the host itself, warmer.sh takes the same commands.
set -euo pipefail
cmd=${1:-start}
host=${2:-bighome}
here=$(cd "$(dirname "$0")" && pwd)
on_host() { timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=10 "$host" "$@"; }

case $cmd in
  start)
    # Copy, then rename: a running warmer keeps reading the old file, which overwriting in place would corrupt.
    on_host 'mkdir -p ~/warmer && cat > ~/warmer/.warmer.sh.new && chmod +x ~/warmer/.warmer.sh.new && mv ~/warmer/.warmer.sh.new ~/warmer/warmer.sh' < "$here/warmer.sh"
    on_host "PAUSE_CORES=${PAUSE_CORES:-1.0} RESUME_CORES=${RESUME_CORES:-0.5} QUIET_S=${QUIET_S:-30} TARGET_C=${TARGET_C:-25} HDD_TARGET_C=${HDD_TARGET_C:-12} HYST_C=${HYST_C:-2} HEAT_CHECK_S=${HEAT_CHECK_S:-10} WARM_WAIT_S=${WARM_WAIT_S:-60} GPU_AFTER_S=${GPU_AFTER_S:-300} GPU_MAX_C=${GPU_MAX_C:-75} ~/warmer/warmer.sh start" ;;
  stop|status) on_host "~/warmer/warmer.sh $cmd" ;;
  *) echo "usage: $0 [start|stop|status] [ssh_host]" >&2; exit 2 ;;
esac
