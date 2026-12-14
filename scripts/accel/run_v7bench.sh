#!/usr/bin/env bash
# Official-init + microbenchmark passes (needs the v7bench benchmark changes). Three passes, all single-process:
#   A) official inits: benchmark_three_way --init official on the repo .pyfg
#      files (5 inits each), checked against results.json
#   B) kernel microbenchmark: benchmark_schur --accel, 1000 reps, median + IQR
#   C) setup microbenchmark: benchmark_precompute --accel, 5 reps
#
#   bash 27_run_v7bench.sh 2>&1 | tee v7bench.log
#   PASSES="B C" bash 27_run_v7bench.sh          # skip the solver runs
#   EXTRA_PYFG="/path/rim.pyfg /path/cubicle.pyfg" bash 27_run_v7bench.sh
#       (rim/cubicle have no official inits; they get B and C only, random point)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VP="${VP:-$(cd "$HERE/../.." && pwd)}"
PGO="$VP/examples/data/pgo"
BIN="$VP/build/bin"
PASSES="${PASSES:-A B C}"
RANK="${RANK:-5}"; SEEDS="${SEEDS:-5}"; REPS="${REPS:-1000}"; WARMUP="${WARMUP:-20}"
SOLVERS="${SOLVERS:-tnt,accel}"
# The 4 of our 6 SE(3) sets that ship with official inits, smallest first as a sanity check.
DATASETS="${DATASETS:-smallGrid3D sphere2500 torus3D parking-garage grid3D}"
EXTRA_PYFG="${EXTRA_PYFG:-}"
# i5-13420H is hybrid (P+E cores): pin to one P-core thread so medians are stable.
PIN="${PIN_CPU:-0}"
TS=(); command -v taskset >/dev/null && [ -n "$PIN" ] && TS=(taskset -c "$PIN")

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export ACCEL_VARPRO_GAUGE=0 ACCEL_VARPRO_PTCG_MNORM=0 ACCEL_VARPRO_PTCG_MAX_ITERS=300 \
       ACCEL_VARPRO_PTCG_REL_TOL=0 ACCEL_VARPRO_CHOLMOD_LNZ="${ACCEL_VARPRO_CHOLMOD_LNZ:-0}" \
       ACCEL_VARPRO_GRAD_TOL=1e-6 ACCEL_VARPRO_SADDLE_ESCAPES=2
unset ACCEL_VARPRO_PROFILE ACCEL_VARPRO_TRACE ACCEL_VARPRO_PTCG_LOG ODOM_LIFT_EPS VARPRO_MAX_ITERATIONS \
      VARPRO_REG_CHOLESKY_MAX_COND

[ "${SKIP_BUILD:-0}" = 1 ] || cmake --build "$VP/build" -j"$(nproc)" --target VARPRO benchmark_three_way benchmark_schur benchmark_precompute
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="${OUT:-$VP/results/v7bench_$STAMP}"; mkdir -p "$OUT"
git -C "$VP" rev-parse HEAD > "$OUT/variable-projection.commit" 2>/dev/null || true
git -C "$VP" status --short > "$OUT/variable-projection.status" 2>/dev/null || true
{ env | grep -E '^(ACCEL_VARPRO|OPENBLAS|OMP)' | sort; echo "PIN_CPU=$PIN"; lscpu | grep -E 'Model name|^CPU\(s\)'; } \
  | tee "$OUT/config.env"

for ds in $DATASETS; do
  [ -f "$PGO/$ds/$ds.pyfg" ] || { echo "missing $PGO/$ds/$ds.pyfg"; exit 1; }
done

if [[ " $PASSES " == *" A "* ]]; then
  echo; echo "===== A) official inits vs results.json ====="
  for ds in $DATASETS; do
    FSTAR="$(python3 "$HERE/check_results_json.py" --pgo-root "$PGO" --f-star "$ds")"
    echo "--- $ds  (paper best f = $FSTAR)"
    "${TS[@]}" "$BIN/benchmark_three_way" --dataset "$PGO/$ds/$ds.pyfg" --rank "$RANK" \
        --seeds "$SEEDS" --init official --solvers "$SOLVERS" --accel-no-cert \
        --f-star "$FSTAR" --csv "$OUT/official.csv" 2>&1 | tee -a "$OUT/official.log"
  done
  python3 "$HERE/check_results_json.py" "$OUT/official.csv" --pgo-root "$PGO" \
      --md "$OUT/official_vs_results_json.md"
fi

if [[ " $PASSES " == *" B "* ]]; then
  echo; echo "===== B) kernel microbenchmark ($REPS reps) ====="
  for ds in $DATASETS; do
    "${TS[@]}" "$BIN/benchmark_schur" --dataset "$PGO/$ds/$ds.pyfg" --rank "$RANK" --reps "$REPS" \
        --warmup "$WARMUP" --accel --x-init "$PGO/$ds/inits/rank${RANK}_init1.txt" \
        --csv "$OUT/micro.csv" 2>&1 | tee -a "$OUT/micro.log"
  done
  for f in $EXTRA_PYFG; do
    "${TS[@]}" "$BIN/benchmark_schur" --dataset "$f" --rank "$RANK" --reps "$REPS" \
        --warmup "$WARMUP" --accel --seed 0 --csv "$OUT/micro.csv" 2>&1 | tee -a "$OUT/micro.log"
  done
  python3 "$HERE/summarize_micro.py" "$OUT/micro.csv" --md "$OUT/micro.md"
fi

if [[ " $PASSES " == *" C "* ]]; then
  echo; echo "===== C) setup / precompute (median of 5) ====="
  ARGS=(); for ds in $DATASETS; do ARGS+=("$PGO/$ds/$ds.pyfg"); done
  for f in $EXTRA_PYFG; do ARGS+=("$f"); done
  "${TS[@]}" "$BIN/benchmark_precompute" --accel --reps 5 --rank "$RANK" "${ARGS[@]}" \
      2> "$OUT/precompute.stderr" | grep -v '^Regularized Cholesky' | tee "$OUT/precompute.tsv"
fi
echo; echo "results in $OUT"
