#!/usr/bin/env bash
# Warmer for the CPU, the GPU and the hard disks. The CPU: one SCHED_IDLE spinner per logical CPU (below nice 19), kept running until stopped.
# It freezes them all (SIGSTOP) while anything else uses more than PAUSE_CORES cores, since SMT
# siblings share a core even at idle priority, and resumes after QUIET_S seconds under RESUME_CORES.
# It heats like a thermostat: starts when a temperature sensor reads below TARGET_C - HYST_C, stops when all
# read TARGET_C or more. It checks every HEAT_CHECK_S seconds while heating, every WARM_WAIT_S while waiting.
# With no readable sensor it does not heat.
# The GPU is the second stage: after GPU_AFTER_S seconds of CPU heating with a sensor still below TARGET_C, and
# only if 99% of the card's memory is free, it also computes on the card, through the NVIDIA driver alone (no
# CUDA toolkit or torch) in about 24 MB of its memory. It exits within about 0.1 s of another program opening the
# card, and when heating stops or the warmer dies; it rests from GPU_MAX_C until 5 C below.
# While other work has the CPU and a sensor is still below TARGET_C, the GPU heats alone, at once, on the same
# condition of 99% free memory; with the card taken as well, the warmer is paused and tries the card again every
# WARM_WAIT_S (GPU_AFTER_S after another program took it). CPU heating is back when the other work ends.
#
# Hard disks have their own warmer and threshold, whatever the CPU and GPU do, and do not count for theirs: CPU heat
# takes about an hour to reach a disk. Below HDD_TARGET_C - HYST_C a disk is read until it is at HDD_TARGET_C: 4 KB at
# random places, one at a time, past the page cache, at idle I/O priority, so its heads keep moving. The reading
# pauses while anything else uses the disk, until QUIET_S seconds without. The disk is opened read-only, never written.
# A disk that gives a read error is left alone until the warmer restarts. A SMART self-test cannot be seen from here
# without root; it warms the disk itself, so the two seldom meet. It needs read access to the disk, which
# scripts/warmer.service gives to the service alone; without it (warmer.sh start) that disk is only logged.
#
# Every reading of the sensors is kept, heating or not, as one JSON line in ~/warmer/temps-YYYY-MM.jsonl: the time,
# the state (warm: waiting; run: CPU; run+gpu; gpu: the GPU alone; paused), each sensor's temperature in C,
# what each hard disk's warmer did (hdd: warm, run, or paused), and the thresholds in force (limits: heating starts
# below start and stops at target; hdd_start and hdd_target for the disks).
# While paused it reads them every WARM_WAIT_S. The files are never deleted. To read one:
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
TARGET_C=${TARGET_C:-25}; HDD_TARGET_C=${HDD_TARGET_C:-12}; HYST_C=${HYST_C:-2}
HEAT_CHECK_S=${HEAT_CHECK_S:-10}; WARM_WAIT_S=${WARM_WAIT_S:-60}
GPU_AFTER_S=${GPU_AFTER_S:-300}; GPU_MAX_C=${GPU_MAX_C:-75}
HWMON=${HWMON:-/sys/class/hwmon}  # a fake tree here, and fake disks in DEV, test the rules
DEV=${DEV:-/dev}
DIR=$HOME/warmer; PIDF=$DIR/warmer.pid; LOG=$DIR/warmer.log; STATEF=$DIR/warmer.state; HDDF=$DIR/hdd.state; GPULOG=$DIR/gpu.log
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

# Each hard disk that reports its temperature, as "SENSOR BLOCK_DEVICE STAT_FILE". An SSD is not one.
hard_disks() {
  local h name b spins
  for h in "$HWMON"/hwmon*; do
    read -r name 2>/dev/null < "$h/name" && [ "$name" = drivetemp ] || continue
    for b in "$h"/device/block/*; do
      read -r spins 2>/dev/null < "$b/queue/rotational" && [ "$spins" = 1 ] &&
        echo "drivetemp@$(basename "$(readlink -f "$h/device")") $(basename "$b") $b/stat"
    done
  done
}

# One reading as a JSON line: json_line STATE "DISK STATE lines" "START TARGET HDD_START HDD_TARGET" < the output of sensors
json_line() {
  awk -v time="$(date -Iseconds)" -v state="$1" -v hdd="$2" -v limits="$3" '
    {v = $1; sub(/^[^ ]+ /, ""); gsub(/["\\]/, "_"); all = all sprintf("%s\"%s\": %.1f", n++ ? ", " : "", $0, v / 1000)}
    END{
      m = split(hdd, f, /[ \n]+/)
      for (i = 1; i < m; i += 2) disks = disks sprintf("%s\"%s\": \"%s\"", i > 1 ? ", " : "", f[i], f[i + 1])
      printf "{\"time\": \"%s\", \"state\": \"%s\", \"temps\": {%s}, \"hdd\": {%s}, ", time, state, all, disks
      split(limits, c, " ")
      printf "\"limits\": {\"start\": %g, \"target\": %g, \"hdd_start\": %g, \"hdd_target\": %g}}\n", c[1], c[2], c[3], c[4]}'
}

# The coldest sensor but the hard disks (coldest "output of hard_disks" < output of sensors) as "CELSIUS NAME"; nothing
# if there is none. asusec is logged but not used: its VRM is stuck at 20 C on bighome, and its other readings repeat
# asus_wmi_sensors' with false -1 C ones.
coldest() {
  awk -v disks="$1" 'BEGIN{m = split(disks, line, "\n"); for (i = 1; i <= m; i++) {split(line[i], f, " "); hdd[f[1]]}}
    $2 != "asusec" && !($2 in hdd) && (!n++ || $1 < min) {min = $1; $1 = ""; who = $0}
    END{if (n) printf "%.1f%s\n", min / 1000, who}'
}

less() { awk -v a="$1" -v b="$2" 'BEGIN{exit !(a < b)}'; }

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

# The disk heater: hdd_heater WARMER_PID DEVICE STAT_FILE. Its last line of output is what it is doing or why it ended.
# Reads and writes in the disk's stat file beyond its own are other work.
hdd_heater() {
  exec ionice -c 3 nice -n 19 python3 -I -c '
import mmap, os, random, sys, time
parent, device, stat, quiet = int(sys.argv[1]), sys.argv[2], sys.argv[3], float(sys.argv[4])
BLOCK = 4096
def requests():
    with open(stat) as f:
        n = f.read().split()
    return int(n[0]) + int(n[4])
try:
    disk = os.open(device, os.O_RDONLY | os.O_DIRECT)
    blocks = os.lseek(disk, 0, os.SEEK_END) // BLOCK
    buffer = mmap.mmap(-1, BLOCK)  # page-aligned, as O_DIRECT wants
    base, own = requests(), 0
    print("run", flush=True)
    while os.getppid() == parent:
        if requests() - own > base:
            print("paused", flush=True)
            seen, since = requests(), time.monotonic()
            while time.monotonic() - since < quiet and os.getppid() == parent:
                time.sleep(0.5)
                now = requests()
                if now != seen:
                    seen, since = now, time.monotonic()
            base, own = seen, 0
            print("run", flush=True)
            continue
        os.preadv(disk, [buffer], random.randrange(blocks) * BLOCK)
        own += 1
except (OSError, ValueError) as e:
    sys.exit(f"error: {e}")
' "$1" "$2" "$3" "$QUIET_S"
}

run() {
  mkdir -p "$DIR"; echo $$ > "$PIDF"
  local n tck pids=() start_c hdd_start_c all= disks= cold= was= now
  local want=0 taken=0 quiet=0 other=0 b0=0 m0=0 read_at=0  # want: a sensor is cold; taken: other work has the CPU
  local cpu= gpu= gpu_try=0 gpu_ok=0
  local -A hdd=() hdd_off=()  # by sensor: the heater's PID; a disk to leave alone
  start_c=$(awk -v t="$TARGET_C" -v h="$HYST_C" 'BEGIN{print t - h}')
  hdd_start_c=$(awk -v t="$HDD_TARGET_C" -v h="$HYST_C" 'BEGIN{print t - h}')
  n=$(nproc); tck=$(getconf CLK_TCK)
  for _ in $(seq "$n"); do chrt --idle 0 nice -n 19 sh -c 'while :; do :; done' & pids+=($!); done
  kill -STOP "${pids[@]}"
  trap 'kill -CONT "${pids[@]}" 2>/dev/null; kill "${pids[@]}" $gpu "${hdd[@]}" $! 2>/dev/null; log stopped; rm -f "$PIDF" "$STATEF" "$HDDF"; exit 0' TERM INT HUP
  busy() { awk '/^cpu /{print $2+$3+$4+$7+$8+$9}' /proc/stat; }
  mine() { local s=0 p f; for p in "${pids[@]}" $gpu "${hdd[@]}"; do read -r -a f 2>/dev/null < "/proc/$p/stat" && s=$((s + f[13] + f[14])); done; echo $s; }
  state() {
    if [ $want = 0 ]; then echo warm; elif [ -n "$cpu" ]; then echo "run${gpu:++gpu}"
    elif [ -n "$gpu" ]; then echo gpu; else echo paused; fi
  }
  hdd_log() { echo "$DIR/hdd-${1#*@}.log"; }
  hdd_states() {
    local key s
    while read -r key _; do
      [ -n "$key" ] || continue
      s=warm
      if [ -n "${hdd[$key]:-}" ]; then s=run; [ "$(tail -n 1 "$(hdd_log "$key")")" = paused ] && s=paused; fi
      echo "$key $s"
    done <<< "$disks"
  }

  # Every sensor into the log, with what the warmers did until now; then whether the CPU and GPU should heat.
  read_sensors() {
    local h limit=$start_c
    all=$(sensors); disks=$(hard_disks); cold=$(coldest "$disks" <<< "$all"); h=$(hdd_states)
    json_line "$(state)" "$h" "$start_c $TARGET_C $hdd_start_c $HDD_TARGET_C" <<< "$all" >> "$DIR/temps-$(date +%Y-%m).jsonl"
    [ $want = 1 ] && limit=$TARGET_C
    if [ -n "$cold" ] && less "${cold%% *}" "$limit"; then
      if [ $want = 0 ]; then want=1; taken=0; quiet=0; fi
    else
      if [ $want = 1 ] || [ -z "$was" ]; then log "waiting: $([ -n "$cold" ] && echo "coldest is $cold, heating starts below $start_c C" || echo "no readable sensor")"; fi
      want=0
    fi
  }

  # What other work uses, over the last EVERY seconds.
  read_load() {
    other=$(awk -v d=$(( ($(busy) - b0) - ($(mine) - m0) )) -v t="$tck" -v e=$EVERY 'BEGIN{printf "%.2f", d/t/e}')
    if [ $taken = 0 ]; then
      if less "$PAUSE_CORES" "$other"; then taken=1; quiet=0; fi
    elif less "$other" "$RESUME_CORES"; then
      quiet=$((quiet + EVERY))
      if [ $quiet -ge "$QUIET_S" ]; then taken=0; read_at=0; fi
    else quiet=0; fi
  }

  cpu_warmer() {
    if [ $want = 1 ] && [ $taken = 0 ]; then
      [ -z "$cpu" ] || return 0
      gpu_stop; cpu=1; gpu_try=$((SECONDS + GPU_AFTER_S)); kill -CONT "${pids[@]}"
      log "heating: coldest is $cold, heating to $TARGET_C C"
    elif [ -n "$cpu" ]; then
      cpu=; gpu_try=0; kill -STOP "${pids[@]}"
      if [ $want = 1 ]; then log "CPU heating paused: other load $other cores"; fi
    fi
  }

  gpu_stop() { [ -n "$gpu" ] || return 0; kill "$gpu" 2>/dev/null; wait "$gpu" 2>/dev/null; gpu=; }
  gpu_warmer() {
    if [ $want = 0 ]; then gpu_stop; return; fi
    if [ -n "$gpu" ] || [ $SECONDS -lt $gpu_try ] || [ $SECONDS -lt $gpu_ok ]; then return; fi
    if [ -n "$cpu" ]; then gpu_try=$((SECONDS + HEAT_CHECK_S)); else gpu_try=$((SECONDS + WARM_WAIT_S)); fi
    gpu_free || return 0
    gpu_heater $$ > "$GPULOG" 2>&1 < /dev/null & gpu=$!
    log "GPU heating $([ -n "$cpu" ] && echo too || echo "only, other load $other cores"): coldest is $cold"
  }

  hdd_warmer() {  # SENSOR BLOCK_DEVICE STAT_FILE, a line of hard_disks
    local key=$1 name=$2 c
    c=$(awk -v k="$key" '$2 == k {print $1 / 1000; exit}' <<< "$all")
    if [ -n "${hdd[$key]:-}" ]; then
      if [ -n "$c" ] && less "$c" "$HDD_TARGET_C"; then return; fi
      kill "${hdd[$key]}" 2>/dev/null; wait "${hdd[$key]}" 2>/dev/null; unset "hdd[$key]"
      log "disk $name: heating ended, $([ -n "$c" ] && echo "at $c C" || echo "no reading")"
    elif [ -n "$c" ] && [ -z "${hdd_off[$key]:-}" ] && less "$c" "$hdd_start_c"; then
      if [ ! -r "$DEV/$name" ]; then hdd_off[$key]=1; log "disk $name: at $c C, but no read access to heat it"; return; fi
      hdd_heater $$ "$DEV/$name" "$3" > "$(hdd_log "$key")" 2>&1 < /dev/null & hdd[$key]=$!
      log "disk $name: heating from $c C to $HDD_TARGET_C C"
    fi
  }

  # A heater that ended by itself; true if one did.
  reap() {
    local key ended=1
    if [ -n "$gpu" ] && ! kill -0 "$gpu" 2>/dev/null; then
      gpu_stop; gpu_ok=$((SECONDS + GPU_AFTER_S)); ended=0; log "GPU heating ended: $(tail -n 1 "$GPULOG")"
    fi
    for key in "${!hdd[@]}"; do
      if kill -0 "${hdd[$key]}" 2>/dev/null; then continue; fi
      unset "hdd[$key]"; hdd_off[$key]=1; ended=0
      log "disk at ${key#*@}: heating ended, not tried again until a restart: $(tail -n 1 "$(hdd_log "$key")")"
    done
    return $ended
  }

  log "started $n spinners (SCHED_IDLE, nice 19), heat below $start_c C up to $TARGET_C C, disks below $hdd_start_c C up to $HDD_TARGET_C C, pause > $PAUSE_CORES cores of other load, resume after ${QUIET_S}s < $RESUME_CORES"
  while :; do
    if [ $SECONDS -ge $read_at ]; then
      read_sensors
      while read -r now; do [ -n "$now" ] && hdd_warmer $now; done <<< "$disks"
      hdd_states > "$HDDF"
      read_at=0
    fi
    cpu_warmer
    gpu_warmer
    now=$(state)
    if [ $read_at = 0 ]; then
      case $now in warm|paused) read_at=$((SECONDS + WARM_WAIT_S)) ;; *) read_at=$((SECONDS + HEAT_CHECK_S)) ;; esac
    fi
    if [ "$now" != "$was" ]; then
      echo "$now" > "$STATEF"
      if [ "$now" = paused ]; then log "paused: other load $other cores, and the card is not free"; fi
      was=$now
    fi
    b0=$(busy); m0=$(mine)
    sleep "$([ $want = 1 ] && echo $EVERY || echo "$WARM_WAIT_S")" & wait $!
    # An ended heater's CPU time leaves mine() with it, so that count is skipped.
    if ! reap && [ $want = 1 ]; then read_load; fi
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
        gpu) echo "warming (GPU only, other work has the CPU)" ;;
        paused) echo "paused (other work running)" ;;
        *) echo "waiting (warm enough)" ;;
      esac
      sed -n 's/^.*@\(.*\) run$/disk at \1: warming/p; s/^.*@\(.*\) paused$/disk at \1: paused (other work uses it)/p' "$HDDF" 2>/dev/null
      tail -3 "$LOG"
    else
      echo "warmer not running"; o=$(others); if [ -n "$o" ]; then echo "another user's warmer is running: $o"; fi
    fi ;;
  run) run ;;
  *) echo "usage: $0 [start|stop|status|run]" >&2; exit 2 ;;
esac
