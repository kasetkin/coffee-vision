#!/usr/bin/env bash
# Launch a command on a remote host, detached from the SSH session
# (setsid + nohup + disown), so it survives a dropped connection and keeps
# running unattended for a multi-hour sweep. Pairs with remote_watch.sh
# (tails the log) and remote_wait.sh (blocks on the status file this writes).
#
# The payload is base64-encoded before being sent: `ssh host arg1 arg2 ...`
# does NOT preserve local argument-quoting boundaries -- it flattens multiple
# arguments into one string that the remote shell re-parses, so a payload
# containing spaces or `&&` gets split apart on the wire and part of it runs
# as a separate top-level command on the SSH session itself instead of inside
# the detached job. Base64 has no shell-special characters, so it survives
# that flattening intact regardless.
#
# The payload runs verbatim in a subshell of the detached wrapper, so chain steps
# yourself with && -- a failing step stops the chain (a driver such as fit_frozen_head
# exits non-zero on failure) and reports as SWEEP_DONE_EXIT=<its exit code>. The
# subshell means an `exit` in the payload ends only the payload: the wrapper still
# writes the status line remote_wait.sh blocks on (OPS-39).
#
# Usage: scripts/remote_launch.sh <payload> <ssh_host> [remote_workdir] [remote_venv] [remote_log] [remote_status]
# Example:
#   scripts/remote_launch.sh \
#     'python -m coffeecv.fit_frozen_head --seeds 42 123 7 --start-exp 273'
set -uo pipefail

PAYLOAD="${1:?usage: remote_launch.sh <payload> <ssh_host> [remote_workdir] [remote_venv] [remote_log] [remote_status]}"
HOST="${2:?usage: remote_launch.sh <payload> <ssh_host> ...: no default host since the VM (powervpsssh) was retired}"
WORKDIR="${3:-~/coffee-vision}"
VENV="${4:-~/coffee-vision-venv}"
LOG="${5:-~/sweep.log}"
STATUS="${6:-~/sweep_status.log}"

PAYLOAD_B64="$(printf '%s' "$PAYLOAD" | base64 -w0)"

ssh "$HOST" bash -s -- "$WORKDIR" "$VENV" "$LOG" "$STATUS" "$PAYLOAD_B64" <<'REMOTE'
WORKDIR="$1"; VENV="$2"; LOG="$3"; STATUS="$4"
PAYLOAD="$(printf '%s' "$5" | base64 -d)"
rm -f "$LOG" "$STATUS"
setsid bash -c "
  source $VENV/bin/activate
  cd $WORKDIR
  echo \"=== launch \$(date) ===\"
  (
$PAYLOAD
  )
  ec=\$?
  echo \"=== exit=\$ec \$(date) ===\"
  echo \"SWEEP_DONE_EXIT=\$ec\" >> $STATUS
" > "$LOG" 2>&1 < /dev/null &
disown
sleep 2
echo LAUNCHED
REMOTE
