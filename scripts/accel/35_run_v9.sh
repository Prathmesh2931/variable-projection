#!/usr/bin/env bash
# v9 runs: lean TNT, float preconditioner, Accel setup fix.
# Same rules as the v8 sweep: same x0 per seed, gradient 1e-6 + relative decrease 1e-6,
# certificate off, rank 5, f* from the v6 Pass A.
#
#   bash 35_run_v9.sh 2>&1 | tee v9.log                 # 6 datasets, 5 seeds
#   QUICK=1 bash 35_run_v9.sh                           # 1 seed, sphere/torus/grid3D
#   BLOCKS="main" DATASETS="grid3D" bash 35_run_v9.sh   # only some parts
#
# Blocks:
#   main     T0 TNT default            T1 TNT lean (VARPRO_TNT_LEAN=1)
#            T2 TNT lean + chol64      T3 TNT lean + chol32 (float preconditioner)
#            A0 Accel, old setup (ACCEL_VARPRO_SETUP_FAST=0)
#            A1 Accel, new setup       A2 Accel, new setup + float preconditioner
#   parts    1 seed, lean pieces one at a time (pg, hs, obj, hvp, retract, metric)
#   profile  1 seed with kernel timers + setup timers for T0 T1 T3 A0 A1 A2
#   forms    TNT with the Explicit and ExplicitVarPro formulations (for the report table).
#            Off by default, add it with BLOCKS="main profile forms".
#
# Needs 29_apply_ablation.py, 33_apply_lean_tnt.py and 34_patch_accel_setup.py
# applied, and a rebuild.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VP="${VP:-$HOME/variable-projection}"
BIN="${BIN:-$VP/build/bin/benchmark_three_way}"
SEEDS="${SEEDS:-5}"; RANK="${RANK:-5}"; INIT="${INIT:-random}"
DATASETS="${DATASETS:-parking-garage sphere2500 torus3D cubicle grid3D rim}"
BLOCKS="${BLOCKS:-main parts profile}"
SEARCH="${G2O_SEARCH:-$HOME/cora_symforce_foundation $HOME/SESync $HOME/cora}"
if [[ "${QUICK:-0}" == 1 ]]; then SEEDS=1; DATASETS="${QUICK_DATASETS:-sphere2500 torus3D grid3D}"; fi
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"   # same as the v8 sweep
export VARPRO_MAX_COMPUTATION_TIME="${VARPRO_MAX_COMPUTATION_TIME:-120}"
# Accel: frozen v6 configuration
export ACCEL_VARPRO_GAUGE=0 ACCEL_VARPRO_PTCG_MNORM=0 ACCEL_VARPRO_PTCG_MAX_ITERS=300 \
       ACCEL_VARPRO_PTCG_REL_TOL=0 ACCEL_VARPRO_CHOLMOD_LNZ="${ACCEL_VARPRO_CHOLMOD_LNZ:-0}" \
       ACCEL_VARPRO_GRAD_TOL=1e-6 ACCEL_VARPRO_SADDLE_ESCAPES=2 ACCEL_VARPRO_REL_DECREASE_TOL=1e-6
unset ACCEL_VARPRO_PROFILE ACCEL_VARPRO_TRACE ACCEL_VARPRO_PTCG_LOG ACCEL_VARPRO_SETUP_FAST \
      ACCEL_VARPRO_PRECOND_FLOAT VARPRO_PROFILE VARPRO_TNT_LEAN VARPRO_TNT_PRECON VARPRO_TNT_CHOL_MU \
      VARPRO_TNT_DELTA0 VARPRO_TNT_MAX_TPCG VARPRO_TNT_KAPPA VARPRO_TNT_THETA VARPRO_MAX_ITERATIONS

[[ -x "$BIN" ]] || { echo "missing $BIN (apply the patches and rebuild)"; exit 1; }
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="${OUT:-$VP/results/v9_$STAMP}"; mkdir -p "$OUT/logs"
git -C "$VP" rev-parse HEAD > "$OUT/variable-projection.commit" 2>/dev/null || true
{ env | grep -E '^(ACCEL_VARPRO|OPENBLAS|VARPRO_)' | sort; echo "SEEDS=$SEEDS INIT=$INIT DATASETS=$DATASETS"; } > "$OUT/config.env"
{ lscpu | grep -E 'Model name|^CPU\(s\)'; uname -r; } > "$OUT/machine.txt" || true
echo "results -> $OUT"

declare -A FSTAR=([parking-garage]=1.262524 [sphere2500]=1687.005814 [torus3D]=24227.045558
                  [cubicle]=717.125991 [grid3D]=84319.012081 [rim]=5460.782730)

# run <config> <dataset> <g2o> <seeds> <solvers> [extra args]   (env set by the caller)
run() {
  local cfg="$1" ds="$2" g2o="$3" seeds="$4" solvers="$5"; shift 5
  echo "=== [$cfg] $ds solvers=$solvers $*"
  ( "$BIN" --dataset "$g2o" --rank "$RANK" --seeds "$seeds" --init "$INIT" --solvers "$solvers" \
      --accel-no-cert --f-star "${FSTAR[$ds]}" --csv "$OUT/$cfg.csv" "$@" 2>&1 \
      || echo "[FAIL] $cfg $ds: exit $?" ) \
    | { grep -v "Regularized Cholesky preconditioner" || true; } | tee -a "$OUT/logs/$cfg.log"
}
has() { [[ " $BLOCKS " == *" $1 "* ]]; }

for ds in $DATASETS; do
  g2o="$(find $SEARCH -type f -name "$ds.g2o" 2>/dev/null | head -1)"
  [[ -z "$g2o" ]] && { echo "skip $ds: no $ds.g2o under $SEARCH"; continue; }
  echo; echo "################ $ds   f*=${FSTAR[$ds]}   ($g2o)"

  if has main; then
    run T0_tnt "$ds" "$g2o" "$SEEDS" tnt
    VARPRO_TNT_LEAN=1 run T1_tnt_lean "$ds" "$g2o" "$SEEDS" tnt
    VARPRO_TNT_LEAN=1 run T2_tnt_lean_chol64 "$ds" "$g2o" "$SEEDS" tnt --precond chol64
    VARPRO_TNT_LEAN=1 run T3_tnt_lean_chol32 "$ds" "$g2o" "$SEEDS" tnt --precond chol32
    ACCEL_VARPRO_SETUP_FAST=0 run A0_accel_old_setup "$ds" "$g2o" "$SEEDS" accel
    ACCEL_VARPRO_SETUP_FAST=1 run A1_accel_new_setup "$ds" "$g2o" "$SEEDS" accel
    ACCEL_VARPRO_SETUP_FAST=1 ACCEL_VARPRO_PRECOND_FLOAT=1 run A2_accel_float "$ds" "$g2o" "$SEEDS" accel
  fi

  if has forms; then
    run F_explicit "$ds" "$g2o" "$SEEDS" tnt-explicit
    run F_explvarpro "$ds" "$g2o" "$SEEDS" tnt-varpro
  fi

  if has parts; then
    for part in pg hs obj hvp retract metric; do
      VARPRO_TNT_LEAN=$part run "L_$part" "$ds" "$g2o" 1 tnt
    done
  fi

  if has profile; then
    run R_T0 "$ds" "$g2o" 1 tnt --profile
    VARPRO_TNT_LEAN=1 run R_T1 "$ds" "$g2o" 1 tnt --profile
    VARPRO_TNT_LEAN=1 run R_T3 "$ds" "$g2o" 1 tnt --profile --precond chol32
    ACCEL_VARPRO_SETUP_FAST=0 run R_A0 "$ds" "$g2o" 1 accel --profile
    ACCEL_VARPRO_SETUP_FAST=1 run R_A1 "$ds" "$g2o" 1 accel --profile
    ACCEL_VARPRO_SETUP_FAST=1 ACCEL_VARPRO_PRECOND_FLOAT=1 run R_A2 "$ds" "$g2o" 1 accel --profile
  fi
done

echo; echo "======== summary"
python3 "$HERE/36_summarize_v9.py" "$OUT" | tee "$OUT/summary.md"
echo "Results in $OUT"
