#!/usr/bin/env bash
set -euo pipefail

IC="${IC:-polynomial}"
N_FREQ="${N_FREQ:-10}"
N_SAMPLES="${N_SAMPLES:-1000}"
N_GRID_REF="${N_GRID_REF:-100}"
GCV_METHOD="${GCV_METHOD:-adaptive}"
WAVE_SPEED="${WAVE_SPEED:-1.0}"
T_FINAL="${T_FINAL:-1.0}"
RANDOM_STATE="${RANDOM_STATE:-42}"
CACHE_DIR="${CACHE_DIR:-cache}"
RESULTS_DIR="${RESULTS_DIR:-results}"
OUTPUT_DIR="${OUTPUT_DIR:-figures}"
FORMAT="${FORMAT:-png}"
N_VIS="${N_VIS:-50}"
N_SNAPSHOTS="${N_SNAPSHOTS:-5}"
N_FRAMES="${N_FRAMES:-50}"
FPS="${FPS:-8}"
SNAPSHOT_MODE="${SNAPSHOT_MODE:-2d}"
ANIMATION_MODE="${ANIMATION_MODE:-2d}"
RUN_BENCHMARK="${RUN_BENCHMARK:-1}"
RUN_SNAPSHOTS="${RUN_SNAPSHOTS:-1}"
RUN_ANIMATION="${RUN_ANIMATION:-0}"
SAVE_SNAPSHOTS="${SAVE_SNAPSHOTS:-1}"
SHOW_SNAPSHOTS="${SHOW_SNAPSHOTS:-0}"
COMBINED="${COMBINED:-0}"
SKIP_EXISTING="${SKIP_EXISTING:-0}"
PARALLEL="${PARALLEL:-0}"
TAYLOR_INIT="${TAYLOR_INIT:-0}"
AZIMUTH="${AZIMUTH:-45.0}"
AZIMUTH_RANGE="${AZIMUTH_RANGE:-0.0}"
ELEVATION="${ELEVATION:-30.0}"
QUIET="${QUIET:-0}"

mkdir -p "$RESULTS_DIR" "$OUTPUT_DIR"

benchmark_cmd=(
  epgpbench-benchmark run
  --ic "$IC"
  --n-freq "$N_FREQ"
  --n-samples "$N_SAMPLES"
  --gcv-method "$GCV_METHOD"
  --random-state "$RANDOM_STATE"
  --n-grid-ref "$N_GRID_REF"
  --wave-speed "$WAVE_SPEED"
  --T "$T_FINAL"
  --cache-dir "$CACHE_DIR"
  --save "$RESULTS_DIR/$IC.json"
)

figures_base_cmd=(
  --ic "$IC"
  --n-freq "$N_FREQ"
  --n-samples "$N_SAMPLES"
  --gcv-method "$GCV_METHOD"
  --random-state "$RANDOM_STATE"
  --n-grid-ref "$N_GRID_REF"
  --n-vis "$N_VIS"
  --wave-speed "$WAVE_SPEED"
  --T "$T_FINAL"
  --cache-dir "$CACHE_DIR"
  --output-dir "$OUTPUT_DIR"
  --elevation "$ELEVATION"
  --azimuth "$AZIMUTH"
)

if [[ "$PARALLEL" == "1" ]]; then
  benchmark_cmd+=(--parallel)
fi

if [[ "$TAYLOR_INIT" == "1" ]]; then
  benchmark_cmd+=(--taylor-init)
  figures_base_cmd+=(--taylor-init)
fi

if [[ "$QUIET" == "1" ]]; then
  benchmark_cmd+=(--quiet)
  figures_base_cmd+=(--quiet)
fi

if [[ "$RUN_BENCHMARK" == "1" ]]; then
  echo "Running benchmark for $IC..."
  "${benchmark_cmd[@]}"
fi

if [[ "$RUN_SNAPSHOTS" == "1" ]]; then
  snapshots_cmd=(
    epgpbench-figures snapshots
    "${figures_base_cmd[@]}"
    --mode "$SNAPSHOT_MODE"
    --n-snapshots "$N_SNAPSHOTS"
    --format "$FORMAT"
  )

  if [[ "$SAVE_SNAPSHOTS" == "1" ]]; then
    snapshots_cmd+=(--save)
  fi
  if [[ "$SHOW_SNAPSHOTS" == "1" ]]; then
    snapshots_cmd+=(--show)
  fi
  if [[ "$COMBINED" == "1" ]]; then
    snapshots_cmd+=(--combined)
  fi
  if [[ "$SKIP_EXISTING" == "1" ]]; then
    snapshots_cmd+=(--skip-existing)
  fi

  echo "Generating snapshots for $IC..."
  "${snapshots_cmd[@]}"
fi

if [[ "$RUN_ANIMATION" == "1" ]]; then
  animation_cmd=(
    epgpbench-figures animate
    "${figures_base_cmd[@]}"
    --mode "$ANIMATION_MODE"
    --n-frames "$N_FRAMES"
    --fps "$FPS"
    --azimuth-range "$AZIMUTH_RANGE"
  )

  echo "Generating animations for $IC..."
  "${animation_cmd[@]}"
fi
