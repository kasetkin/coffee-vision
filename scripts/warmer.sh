#!/usr/bin/env bash
# CPU warmer: one SCHED_IDLE spinner per logical CPU (below nice 19), kept running until stopped.
# It freezes them all (SIGSTOP) while anything else uses more than PAUSE_CORES cores, since SMT
# siblings share a core even at idle priority, and resumes after QUIET_S seconds under RESUME_CORES.
# It heats like a thermostat: starts when a temperature sensor reads below TARGET_C - HYST_C, stops when all
# read TARGET_C or more. It checks every HEAT_CHECK_S seconds while heating, every WARM_WAIT_S while waiting.
# With no readable sensor it does not heat.
# The GPU is the second stage: after GPU_AFTER_S seconds of CPU heating with a sensor still below TARGET_C, and
# only if 99% of the card's memory is free, it also computes on the card, through the NVIDIA driver alone (no
# CUDA toolkit or torch) in about 24 MB of its memory. It exits within about 0.1 s of another program opening the
# card, and when the CPU heating stops or pauses or the warmer dies; it rests from GPU_MAX_C until 5 C below.
#
# Not done: warming a hard disk. CPU load barely reaches the disks (no change in 90 s on bighome), so a disk
# below TARGET_C could keep the CPU load on for a very long time. Small random direct reads at idle I/O priority
# would heat the disk itself (untested; expected a few degrees in 20-60 min), pausing for other disk work.
# Never writes: wear and risk to the data. Raw reads need root or the disk group, which can also write to
# every disk, so a small root service would be the way. Not needed on 2026-12-22: the disks idle at 31-34 C.
#
# Every reading of the sensors is kept, heating or not, as one JSON line in ~/warmer/temps-YYYY-MM.jsonl: the time,
# the state (warm: waiting; run: CPU; run+gpu; paused) and each sensor's temperature in C. While paused it reads
# them every WARM_WAIT_S, for the log only. The files are never deleted. To read one:
#   pandas.json_normalize(pandas.read_json("temps-2026-12.jsonl", lines=True).to_dict("records"))
#
#   warmer.sh [start]   start, detached from the terminal
#   warmer.sh status    warming, paused, waiting (warm enough), or not running
#   warmer.sh stop      stop it
#   warmer.sh run       the warmer itself, in the foreground (what start detaches)
#
# State and log in ~/warmer/. From another machine, scripts/launch_warmer.sh copies this file over and runs it.
set -uo pipefail
PAUSE_CORES=${PAUSE_CORES:-1.0}; RESUME_CORES=${RESUME_CORES:-0.5}; QUIET_S=${QUIET_S:-30}; EVERY=2
TARGET_C=${TARGET_C:-25}; HYST_C=${HYST_C:-2}; HEAT_CHECK_S=${HEAT_CHECK_S:-10}; WARM_WAIT_S=${WARM_WAIT_S:-60}
GPU_AFTER_S=${GPU_AFTER_S:-300}; GPU_MAX_C=${GPU_MAX_C:-75}
HWMON=${HWMON:-/sys/class/hwmon}  # a fake tree here tests the rule
DIR=$HOME/warmer; PIDF=$DIR/warmer.pid; LOG=$DIR/warmer.log; STATEF=$DIR/warmer.state; GPULOG=$DIR/gpu.log
self=$(readlink -f "$0")
running() { [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; }
others() { ps -eo user:32=,pid=,args= | awk -v me="$(id -un)" '$1 != me && $0 ~ /warmer(\.sh)? run$/ {print $1, $2}'; }
log() { echo "$(date '+%F %T') $*" >> "$LOG"; }

# Every temperature as "MILLIDEGREES NAME", without the headers that have no probe (-40 C or below, 200 C or above).
# Devices that come in pairs carry their address, or an NVMe drive its model, since hwmon numbers change at boot.
sensors() {
  local h f name label v dev
  {
    for h in "$HWMON"/hwmon*; do
      read -r name 2>/dev/null < "$h/name" || continue
      dev=
      case $name in
        nvme) read -r dev 2>/dev/null < "$h/device/model" ;;
        jc42|drivetemp) dev=$(basename "$(readlink -f "$h/device")") ;;
      esac
      for f in "$h"/temp*_input; do
        read -r v 2>/dev/null < "$f" || continue
        read -r label 2>/dev/null < "${f%_input}_label" || label=$(basename "${f%_input}")
        echo "$v $name${dev:+@${dev// /_}} $label"
      done
    done
    timeout 5 nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>/dev/null |
      awk '/^ *[0-9]+ *$/{print $1 * 1000, "GPU"}'
  } | awk '$1 > -40000 && $1 < 200000'
}

# One reading as a JSON line: json_line STATE < the output of sensors
json_line() {
  awk -v time="$(date -Iseconds)" -v state="$1" '
    {v = $1; sub(/^[^ ]+ /, ""); gsub(/["\\]/, "_"); all = all sprintf("%s\"%s\": %.1f", n++ ? ", " : "", $0, v / 1000)}
    END{printf "{\"time\": \"%s\", \"state\": \"%s\", \"temps\": {%s}}\n", time, state, all}'
}

# The coldest sensor as "CELSIUS NAME", from the output of sensors; nothing if there is none. asusec is logged but
# not used: its VRM is stuck at 20 C on bighome, and its other readings repeat asus_wmi_sensors' with false -1 C ones.
coldest() {
  awk '$2 != "asusec" && (!n++ || $1 < min) {min = $1; $1 = ""; who = $0} END{if (n) printf "%.1f%s\n", min / 1000, who}'
}

gpu_free() {  # at least 99% of the card's memory is free
  timeout 5 nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null |
    awk -F, 'NR == 1 && $2 > 0 && $1 <= $2 * 0.01 {ok = 1} END{exit !ok}'
}

# The GPU heater; its last line of output says why it ended. Each round is one kernel of about 50 ms, all in
# registers (x = r x (1 - x), chaotic, so the bits keep changing), then a look at the card's used memory: any other
# CUDA program adds tens of MB as soon as it opens the card, before it can load anything.
gpu_heater() {
  exec nice -n 19 python3 -I -c '
import ctypes as C, os, sys, time
parent, limit = int(sys.argv[1]), float(sys.argv[2])
cuda, nvml = C.CDLL("libcuda.so.1"), C.CDLL("libnvidia-ml.so.1")
def call(lib, name, *args):
    err = getattr(lib, name)(*args)
    if err:
        sys.exit(f"{name} failed with error {err}")
class Memory(C.Structure):
    _fields_ = [(k, C.c_ulonglong) for k in ("total", "free", "used")]
card, ctx, module, burn = C.c_void_p(), C.c_void_p(), C.c_void_p(), C.c_void_p()
out, memory, degrees = C.c_ulonglong(), Memory(), C.c_uint()
def used():
    call(nvml, "nvmlDeviceGetMemoryInfo", card, C.byref(memory))
    return memory.used / 2**20
def temp():
    call(nvml, "nvmlDeviceGetTemperature", card, 0, C.byref(degrees))
    return degrees.value

X = range(8)
step = "".join(f"mul.f32 %y{i}, %x{i}, %r;\n" for i in X)
step += "".join(f"neg.f32 %n{i}, %y{i};\nfma.rn.f32 %x{i}, %n{i}, %x{i}, %y{i};\n" for i in X)
start = "".join(f"add.f32 %x{i}, %t, 0.0{i + 1};\n" for i in X)
total = "".join(f"add.f32 %t, %t, %x{i};\n" for i in X)
ptx = f""".version 6.5
.target sm_30
.address_size 64
.visible .entry burn(.param .u64 out, .param .u32 n) {{
.reg .f32 %x<8>; .reg .f32 %y<8>; .reg .f32 %n<8>; .reg .f32 %r; .reg .f32 %t;
.reg .u32 %i; .reg .u32 %k; .reg .u64 %p; .reg .u64 %o; .reg .pred %q;
ld.param.u64 %p, [out]; ld.param.u32 %i, [n]; mov.f32 %r, 3.9999;
mov.u32 %k, %tid.x; cvt.rn.f32.u32 %t, %k; add.f32 %t, %t, 1.0; mul.f32 %t, %t, 0.003;
{start}L:
{step * 16}sub.u32 %i, %i, 1; setp.ne.u32 %q, %i, 0; @%q bra L;
{total}mul.wide.u32 %o, %k, 4; add.u64 %p, %p, %o; st.global.f32 [%p], %t; ret; }}
"""
def work(n):
    n = C.c_uint(n)
    params = (C.c_void_p * 2)(C.cast(C.byref(out), C.c_void_p), C.cast(C.byref(n), C.c_void_p))
    t = time.perf_counter()
    call(cuda, "cuLaunchKernel", burn, 128, 1, 1, 256, 1, 1, 0, None, params, None)
    call(cuda, "cuCtxSynchronize")
    return time.perf_counter() - t

call(nvml, "nvmlInit_v2")
call(nvml, "nvmlDeviceGetHandleByIndex_v2", 0, C.byref(card))
call(cuda, "cuInit", 0)
call(cuda, "cuCtxCreate_v2", C.byref(ctx), 4, 0)  # 4: sleep, not spin, while the card works
for unused in (0, 1, 2):  # stack, printf buffer, malloc heap: 16 MB less
    call(cuda, "cuCtxSetLimit", unused, C.c_size_t(0))
call(cuda, "cuModuleLoadData", C.byref(module), ptx.encode())
call(cuda, "cuModuleGetFunction", C.byref(burn), module, b"burn")
call(cuda, "cuMemAlloc_v2", C.byref(out), C.c_size_t(1024))
work(10)
rounds = min(100000, max(1, int(1000 * 0.05 / work(1000))))
own, resting = used(), False
if own > 40:
    sys.exit(f"another program uses the card ({own:.0f} MB used at the start)")
print(f"heating, {own:.0f} MB of card memory", flush=True)
while True:
    if os.getppid() != parent:
        sys.exit("the warmer is gone")
    if used() > own + 5:
        sys.exit(f"another program uses the card ({memory.used / 2**20 - own:.0f} MB)")
    now = temp()
    resting = now >= limit or (resting and now > limit - 5)
    if resting:
        time.sleep(0.05)
    else:
        work(rounds)
' "$1" "$GPU_MAX_C"
}

run() {
  mkdir -p "$DIR"; echo $$ > "$PIDF"
  local n tck pids=() state=warm quiet=0 heated=0 b0 m0 b1 m1 other cold start_c gpu= gpu_from=0 unread=0
  start_c=$(awk -v t="$TARGET_C" -v h="$HYST_C" 'BEGIN{print t - h}')
  n=$(nproc); tck=$(getconf CLK_TCK)
  for _ in $(seq "$n"); do chrt --idle 0 nice -n 19 sh -c 'while :; do :; done' & pids+=($!); done
  kill -STOP "${pids[@]}"
  trap 'kill -CONT "${pids[@]}" 2>/dev/null; kill "${pids[@]}" $gpu $! 2>/dev/null; log stopped; rm -f "$PIDF" "$STATEF"; exit 0' TERM INT HUP
  busy() { awk '/^cpu /{print $2+$3+$4+$7+$8+$9}' /proc/stat; }
  mine() { local s=0 p f; for p in "${pids[@]}" $gpu; do read -r -a f 2>/dev/null < "/proc/$p/stat" && s=$((s + f[13] + f[14])); done; echo $s; }
  enter() { state=$1; echo "$1" > "$STATEF"; log "$2"; }
  sense() { local all; all=$(sensors); json_line "$state" <<< "$all" >> "$DIR/temps-$(date +%Y-%m).jsonl"; cold=$(coldest <<< "$all"); }
  below() { sense; [ -n "$cold" ] && awk -v c="${cold%% *}" -v m="$1" 'BEGIN{exit !(c < m)}'; }
  # Its CPU time leaves mine() with it, so the load count starts afresh whenever it starts or ends.
  gpu_start() { gpu_heater $$ > "$GPULOG" 2>&1 & gpu=$!; b0=$(busy); m0=$(mine); enter run+gpu "GPU heating too: coldest is $cold after ${GPU_AFTER_S}s of CPU heating"; }
  gpu_stop() { [ -n "$gpu" ] || return 0; kill "$gpu" 2>/dev/null; wait "$gpu" 2>/dev/null; gpu=; b0=$(busy); m0=$(mine); }
  heat() { heated=0; gpu_from=$((SECONDS + GPU_AFTER_S)); b0=$(busy); m0=$(mine); kill -CONT "${pids[@]}"; enter run "heating: coldest is $cold, heating to $TARGET_C C"; }
  rest() { gpu_stop; kill -STOP "${pids[@]}"; enter warm "waiting: $([ -n "$cold" ] && echo "coldest is $cold, heating starts below $start_c C" || echo "no readable sensor")"; }
  log "started $n spinners (SCHED_IDLE, nice 19), heat below $start_c C up to $TARGET_C C, pause > $PAUSE_CORES cores of other load, resume after ${QUIET_S}s < $RESUME_CORES"
  if below "$start_c"; then heat; else rest; fi
  while :; do
    if [ $state = warm ]; then
      sleep "$WARM_WAIT_S" & wait $!
      if below "$start_c"; then heat; fi
      continue
    fi
    sleep $EVERY & wait $!
    b1=$(busy); m1=$(mine)
    other=$(awk -v d=$(( (b1 - b0) - (m1 - m0) )) -v t="$tck" -v e=$EVERY 'BEGIN{printf "%.2f", d/t/e}')
    b0=$b1; m0=$m1
    if [ $state = run+gpu ] && ! kill -0 "$gpu" 2>/dev/null; then
      gpu_stop; gpu_from=$((SECONDS + GPU_AFTER_S)); enter run "GPU heating ended: $(tail -n 1 "$GPULOG")"
      continue
    fi
    if [ $state != paused ]; then
      heated=$((heated + EVERY))
      if awk -v o="$other" -v p="$PAUSE_CORES" 'BEGIN{exit !(o > p)}'; then
        gpu_stop; kill -STOP "${pids[@]}"; quiet=0; unread=0; enter paused "paused: other load $other cores"
      elif [ $heated -ge "$HEAT_CHECK_S" ]; then
        heated=0
        if ! below "$TARGET_C"; then rest
        elif [ $state = run ] && [ $SECONDS -ge $gpu_from ] && gpu_free; then gpu_start; fi
      fi
    else
      unread=$((unread + EVERY))
      if [ $unread -ge "$WARM_WAIT_S" ]; then sense; unread=0; fi
      if awk -v o="$other" -v r="$RESUME_CORES" 'BEGIN{exit !(o < r)}'; then quiet=$((quiet + EVERY)); else quiet=0; fi
      if [ $quiet -ge "$QUIET_S" ]; then if below "$TARGET_C"; then heat; else rest; fi; fi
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
      case $(cat "$STATEF" 2>/dev/null) in
        run) echo "warming" ;;
        run+gpu) echo "warming (CPU and GPU)" ;;
        paused) echo "paused (other work running)" ;;
        *) echo "waiting (warm enough)" ;;
      esac
      tail -3 "$LOG"
    else
      echo "warmer not running"; o=$(others); if [ -n "$o" ]; then echo "another user's warmer is running: $o"; fi
    fi ;;
  run) run ;;
  *) echo "usage: $0 [start|stop|status|run]" >&2; exit 2 ;;
esac
