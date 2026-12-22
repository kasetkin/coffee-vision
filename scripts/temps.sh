#!/bin/sh
# Print every temperature sensor on this machine as one table: each hwmon sensor the kernel exposes
# (CPU, board, DIMMs, NVMe, SATA disks with drivetemp loaded) and an NVIDIA GPU if nvidia-smi is there.
# No root needed. Run it on the machine itself:
#
#   temps            after: sudo install -m 755 temps.sh /usr/local/bin/temps
#   sh temps.sh
#
# Limits are the sensor's own, shown only when they are plausible (some report 0 C or 65,000 C).
# A reading at -40 C or below, or 200 C or above, is a header with no probe in it, not a temperature.

rows=$(
  for h in /sys/class/hwmon/hwmon*; do
    [ -r "$h/name" ] || continue
    name=$(cat "$h/name")
    dev=$(basename "$(readlink -f "$h/device")")
    model=$(cat "$h/device/model" 2>/dev/null | sed 's/[[:space:]]*$//')
    case $name in
      k10temp|coretemp)  rank=1; comp="CPU" ;;
      asus_wmi_sensors)  rank=2; comp="Board (WMI)" ;;
      asusec)            rank=2; comp="Board (EC)" ;;
      jc42)              rank=3; comp="RAM $dev" ;;
      nvme)              rank=4; comp="NVMe $model" ;;
      drivetemp)         rank=5; comp="HDD $(ls "$h/device/block" 2>/dev/null) $model" ;;
      *)                 rank=6; comp="$name" ;;
    esac
    for f in "$h"/temp*_input; do
      [ -r "$f" ] || continue
      t=${f%_input}
      raw=$(cat "$f" 2>/dev/null) || continue
      label=$(cat "${t}_label" 2>/dev/null || basename "$t")
      max=$(cat "${t}_max" 2>/dev/null); crit=$(cat "${t}_crit" 2>/dev/null); peak=$(cat "${t}_highest" 2>/dev/null)
      note=""
      [ "$label" = Tctl ] && note="Tdie + fixed offset (10 C on a 2700X)"
      [ -n "$peak" ] && note="peak since driver load $((peak / 1000)) C"
      echo "$rank|$comp|$label|$raw|$max|$crit|$note"
    done
  done
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,temperature.gpu --format=csv,noheader,nounits 2>/dev/null |
      while IFS=, read -r gname gtemp; do
        gtemp=$(echo "$gtemp" | tr -d ' ')
        case $gtemp in ''|*[!0-9]*) continue ;; esac
        echo "7|GPU$(echo "$gname" | sed 's/^ *NVIDIA//')|nvidia-smi|$((gtemp * 1000))|||"
      done
  fi
)

echo "$(hostname)  $(date '+%F %T')  load $(cut -d' ' -f1-3 /proc/loadavg)"
echo "$rows" | sort -t'|' -k1,1n -s | awk -F'|' '
  function c(v) { return (v == "" || v <= 0 || v >= 200000) ? "" : sprintf("%.1f", v / 1000) }
  BEGIN { fmt = "%-36s %-26s %8s %7s %7s  %s\n"
          printf fmt, "COMPONENT", "SENSOR", "TEMP C", "MAX", "CRIT", "NOTE"
          printf fmt, "---------", "------", "------", "---", "----", "----" }
  NF >= 4 {
    temp = sprintf("%.1f", $4 / 1000); note = $7
    if ($4 <= -40000 || $4 >= 200000) note = "no probe: not a temperature"
    printf fmt, $2, $3, temp, c($5), c($6), note
  }'
