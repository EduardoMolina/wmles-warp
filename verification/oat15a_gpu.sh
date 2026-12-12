#!/usr/bin/env bash
# OAT15A buffet runs on the GPU node (verification/oat15a.py), one case per GPU at a time; a free GPU
# takes the next case of the list. Run from anywhere, with the `pyvista` env active.
#
#   bash verification/oat15a_gpu.sh check     # first: GPU against CPU and time per step, levels 1 and 3 (foreground)
#   bash verification/oat15a_gpu.sh           # start all CASES in the background
#   bash verification/oat15a_gpu.sh           # same command again after an interruption: continues every case
#   bash verification/oat15a_gpu.sh status    # progress and statistics so far
#   bash verification/oat15a_gpu.sh stop      # stop the runs of this script
#
# Settings (environment): CASES="level:alpha ..." in order of priority, GPUS="0 1 2" (default: all; list an id
# twice to run two cases on it), T_END (c/U), DT, OUT. DRY=1 only prints the settings.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src"
CASES="${CASES:-1:3.5 2:3.5 3:3.5 1:3.9 2:3.9 3:3.9 1:3.25 2:3.25 3:3.25 2:3}"
T_END="${T_END:-250}"
DT="${DT:-0.05}"
OUT="${OUT:-$ROOT/runs/oat15a}"
GPUS="${GPUS:-$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | tr '\n' ' ' || true)}"
mkdir -p "$OUT"

case "${1:-run}" in
  check)
    exec python -u verification/oat15a.py --levels 1,3 --alpha 3.5 --check "${STEPS:-20}" --steady-iterations 300 \
      --dt "$DT" --out "$OUT/check" 2>&1 | tee "$OUT/check.log" ;;
  status)
    for c in $CASES; do
      d="$OUT/L${c%%:*}_a${c##*:}/urans"
      if [[ -f "$d/surface.npz" ]]; then
        python verification/oat15a.py --levels "${c%%:*}" --alpha "${c##*:}" --report --device cpu --out "$OUT" | grep -v "^Module" \
          || echo "L${c%%:*} a${c##*:}: too early to evaluate"
      elif [[ -f "$d/subiterations.dat" ]]; then
        echo "L${c%%:*} a${c##*:}: $(tail -n 1 "$d/subiterations.dat" | awk '{print "step", $1, "t", $2 * 1}')"
      else
        echo "L${c%%:*} a${c##*:}: no unsteady steps yet"
      fi
    done ;;
  stop)
    [[ -f "$OUT/pids" ]] || { echo "nothing to stop"; exit 0; }
    while read -r p; do kill -- "-$p" 2>/dev/null && echo "stopped queue $p" || true; done < "$OUT/pids"
    rm -f "$OUT/pids" ;;
  run)
    [[ -n "${GPUS// /}" ]] || { echo "no GPU found; set GPUS"; exit 1; }
    if [[ -f "$OUT/pids" ]]; then
      while read -r p; do
        if kill -0 -- "-$p" 2>/dev/null; then echo "already running (queue $p); use status or stop"; exit 1; fi
      done < "$OUT/pids"
      rm -f "$OUT/pids"
    fi
    echo "GPUs: $GPUS; cases in order: $CASES"
    [[ "${DRY:-0}" == "1" ]] && exit 0
    rm -rf "$OUT/claims"; mkdir "$OUT/claims"
    for g in $GPUS; do
      # set -m: every GPU's queue gets its own process group, which `stop` ends as a whole
      set -m
      CUDA_VISIBLE_DEVICES="$g" nohup bash -c '
        out=$1; dt=$2; t=$3; shift 3
        for c in "$@"; do
          l=${c%%:*}; a=${c##*:}; name=L${l}_a${a}
          mkdir "$out/claims/$name" 2>/dev/null || continue  # taken by another GPU
          echo "== $name on GPU $CUDA_VISIBLE_DEVICES, $(date)" >> "$out/$name.log"
          python -u verification/oat15a.py --levels "$l" --alpha "$a" --urans --resume --dt "$dt" --t-end "$t" --out "$out" \
            >> "$out/$name.log" 2>&1 || echo "FAILED: $c" >> "$out/$name.log"
        done' queue "$OUT" "$DT" "$T_END" $CASES >/dev/null 2>&1 </dev/null &
      echo $! >> "$OUT/pids"
      set +m
    done
    echo "logs: $OUT/L*_a*.log; progress: bash verification/oat15a_gpu.sh status" ;;
  *) echo "usage: $0 [check | run | status | stop]"; exit 2 ;;
esac
