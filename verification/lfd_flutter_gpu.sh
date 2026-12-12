#!/usr/bin/env bash
# CRM L1 beam-mode GAFs and flutter on the GPU node (verification/lfd_flutter.py), in the background on one GPU.
# Run from anywhere, with the `pyvista` env active.
#
#   bash verification/lfd_flutter_gpu.sh check     # first: LFD on the GPU against the stored CPU values (foreground)
#   bash verification/lfd_flutter_gpu.sh           # start; same command again after an interruption: continues
#   bash verification/lfd_flutter_gpu.sh status    # GAFs so far, and the flutter points at the end
#   bash verification/lfd_flutter_gpu.sh stop      # stop the run of this script
#
# Settings (environment): GPU=0, OUT, ARGS (more arguments of lfd_flutter.py, e.g. another --case). DRY=1 only prints the command.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src"
GPU="${GPU:-0}"
OUT="${OUT:-$ROOT/runs/crm_lfd}"
ARGS="${ARGS:-}"
mkdir -p "$OUT"

# the process in OUT/pid is the run of this script (the id may have been reused after a reboot)
running() { [[ -f "$OUT/pid" ]] && ps -o args= -p "$(cat "$OUT/pid")" 2>/dev/null | grep -q lfd_flutter.py; }

case "${1:-run}" in
  check)
    CUDA_VISIBLE_DEVICES="$GPU" python -u verification/lfd_naca0012.py --level 7 --mach 0.8 --alpha 1.25 --checks steady \
      --devices cuda:0 --out "$OUT/check" 2>&1 | tee "$OUT/check.log"
    echo "CPU values: verification/README.md (R8, NACA 0012 II.7, k = 0)" ;;
  status)
    python verification/lfd_flutter.py --out "$OUT" --report $ARGS
    if running; then echo "running; last line of $OUT/run.log:"; else echo "not running; last line of $OUT/run.log:"; fi
    tail -n 1 "$OUT/run.log" 2>/dev/null || true ;;
  stop)
    if running; then kill -- "-$(cat "$OUT/pid")" && echo "stopped"; else echo "nothing to stop"; fi
    rm -f "$OUT/pid" ;;
  run)
    if running; then echo "already running; use status or stop"; exit 1; fi
    echo "GPU $GPU: python verification/lfd_flutter.py --devices cuda:0 --out $OUT $ARGS"
    [[ "${DRY:-0}" == "1" ]] && exit 0
    set -m  # own process group, which `stop` ends as a whole
    CUDA_VISIBLE_DEVICES="$GPU" nohup python -u verification/lfd_flutter.py --devices cuda:0 --out "$OUT" $ARGS \
      >> "$OUT/run.log" 2>&1 </dev/null &
    echo $! > "$OUT/pid"
    set +m
    echo "log: $OUT/run.log; progress: bash verification/lfd_flutter_gpu.sh status" ;;
  *) echo "usage: $0 [check | run | status | stop]"; exit 2 ;;
esac
