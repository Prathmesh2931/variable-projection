#!/usr/bin/env bash
# v8 solver ablation on SE(3) PGO: same x0 per seed, same stopping rule
# (gradient 1e-6, relative decrease 1e-6), certificate off, rank 5.
#
#   SEEDS=5 bash 31_run_ablation.sh 2>&1 | tee ablation.log      # full (~1.5-3 h)
#   QUICK=1 bash 31_run_ablation.sh                              # 1 seed, 3 small sets (~5 min)
#   BLOCKS="ladder profile" bash 31_run_ablation.sh               # only some blocks
#
# Blocks (each config -> its own CSV, named after the config):
#   forms    TNT with each formulation: Explicit, ExplicitVarPro, Implicit (+ Dense on DENSE_DATASETS)
#   precond  TNT Implicit with none / jacobi / block (rotation block only) / regchol (default)
#   ladder   TNT Implicit, Accel's settings added one at a time:
#              K0 default (Delta0 5, tCG cap 80, kappa 0.1, theta 0.8)
#              K1 + Delta0 1     K2 + cap 300     K3 + kappa 0.35, theta 0.5  (= Accel's settings)
#            and Accel: A0 frozen v6 config, A1 Accel with TNT's settings
#              (radius0 5, cap 80, forcing max 0.1, M-norm trust region; theta stays 0.5)
#   sesync   SE-Sync (Simplified, regularized Cholesky, its own tCG settings) from the same x0
#   profile  1 seed, kernel timers on: TNT K0, TNT K3, Accel A0
#
# Needs: 29_apply_ablation.py applied + rebuilt; for 'sesync', 30_build_sesync_bench.sh.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VP="${VP:-$HOME/variable-projection}"
BIN="${BIN:-$VP/build/bin/benchmark_three_way}"
SESYNC_BENCH="${SESYNC_BENCH:-$(find "${SESYNC:-$HOME/SESync}/C++" -type f -name sesync_bench -perm -u+x 2>/dev/null | head -1)}"
SEEDS="${SEEDS:-5}"; RANK="${RANK:-5}"; INITS="${INITS:-random}"
DATASETS="${DATASETS:-parking-garage sphere2500 torus3D cubicle grid3D rim}"
DENSE_DATASETS="${DENSE_DATASETS:-parking-garage sphere2500 torus3D}"   # dense 3N x 3N: rim/grid need >4 GB
BLOCKS="${BLOCKS:-forms precond ladder sesync profile}"
SEARCH="${G2O_SEARCH:-$HOME/cora_symforce_foundation $HOME/SESync $HOME/cora}"
if [[ "${QUICK:-0}" == 1 ]]; then SEEDS=1; DATASETS="${QUICK_DATASETS:-sphere2500 torus3D cubicle}"; fi
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
# A slow configuration (e.g. no preconditioner on parking-garage) stops here; it shows as n.r.
export VARPRO_MAX_COMPUTATION_TIME="${VARPRO_MAX_COMPUTATION_TIME:-120}"
# Accel: frozen v6 configuration (unchanged from 18_final_sweep.sh)
export ACCEL_VARPRO_GAUGE=0 ACCEL_VARPRO_PTCG_MNORM=0 ACCEL_VARPRO_PTCG_MAX_ITERS=300 \
       ACCEL_VARPRO_PTCG_REL_TOL=0 ACCEL_VARPRO_CHOLMOD_LNZ="${ACCEL_VARPRO_CHOLMOD_LNZ:-0}" \
       ACCEL_VARPRO_GRAD_TOL=1e-6 ACCEL_VARPRO_SADDLE_ESCAPES=2 ACCEL_VARPRO_REL_DECREASE_TOL=1e-6
unset ACCEL_VARPRO_PROFILE ACCEL_VARPRO_TRACE ACCEL_VARPRO_PTCG_LOG ODOM_LIFT_EPS VARPRO_MAX_ITERATIONS \
      VARPRO_PROFILE VARPRO_TNT_DELTA0 VARPRO_TNT_MAX_TPCG VARPRO_TNT_KAPPA VARPRO_TNT_THETA \
      VARPRO_TNT_ETA1 VARPRO_TNT_ETA2 VARPRO_TNT_ALPHA1 VARPRO_TNT_ALPHA2 VARPRO_TNT_PRECON

[[ -x "$BIN" ]] || { echo "missing $BIN (apply 29_apply_ablation.py and rebuild)"; exit 1; }
STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="${OUT:-$VP/results/ablation_$STAMP}"; mkdir -p "$OUT/logs" "$OUT/x0"
git -C "$VP" rev-parse HEAD > "$OUT/variable-projection.commit" 2>/dev/null || true
{ env | grep -E '^(ACCEL_VARPRO|OPENBLAS|VARPRO_)' | sort; echo "SEEDS=$SEEDS INITS=$INITS DATASETS=$DATASETS"; } > "$OUT/config.env"
{ lscpu | grep -E 'Model name|^CPU\(s\)'; uname -r; cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null; } > "$OUT/machine.txt" || true
echo "results -> $OUT"

# f* per dataset (.g2o convention): Pass A of the frozen v6 sweep. Override with FSTAR_CSV=<reference_certificate.csv>.
declare -A FSTAR=([parking-garage]=1.262524 [sphere2500]=1687.005814 [torus3D]=24227.045558
                  [cubicle]=717.125991 [grid3D]=84319.012081 [rim]=5460.782730)
if [[ -n "${FSTAR_CSV:-}" ]]; then
  while IFS=, read -r ds fs; do FSTAR[$ds]="$fs"; done < <(python3 - "$FSTAR_CSV" <<'PY'
import csv, sys
best = {}
for r in csv.DictReader(open(sys.argv[1])):
    d = r["dataset"].rsplit(".", 1)[0]
    best[d] = min(best.get(d, float("inf")), float(r["referee_cost"]))
for d, f in best.items(): print(f"{d},{f!r}")
PY
)
fi

# run <config> <dataset> <g2o> <init> <seeds> <solvers> [extra three_way args...]   (env set by caller)
run() {
  local cfg="$1" ds="$2" g2o="$3" init="$4" seeds="$5" solvers="$6"; shift 6
  echo "=== [$cfg] $ds ($init) solvers=$solvers $*"
  # a failing configuration (e.g. out of memory) is logged and the sweep goes on
  ( "$BIN" --dataset "$g2o" --rank "$RANK" --seeds "$seeds" --init "$init" --solvers "$solvers" \
      --accel-no-cert --f-star "${FSTAR[$ds]}" --csv "$OUT/$cfg.csv" "$@" 2>&1 \
      || echo "[FAIL] $cfg $ds $init: exit $?" ) \
    | { grep -v "Regularized Cholesky preconditioner" || true; } | tee -a "$OUT/logs/$cfg.log"
}
has() { [[ " $BLOCKS " == *" $1 "* ]]; }

for ds in $DATASETS; do
  g2o="$(find $SEARCH -type f -name "$ds.g2o" 2>/dev/null | head -1)"
  [[ -z "$g2o" ]] && { echo "skip $ds: no $ds.g2o under $SEARCH"; continue; }
  [[ -z "${FSTAR[$ds]:-}" ]] && { echo "skip $ds: no f* (set FSTAR_CSV)"; continue; }
  echo; echo "################ $ds   f*=${FSTAR[$ds]}   ($g2o)"
  for init in $INITS; do
    if has forms || has ladder || has sesync; then
      # K0 = TNT default (also the regchol row of 'precond'); this run also saves x0 for SE-Sync.
      run K0_tnt_default "$ds" "$g2o" "$init" "$SEEDS" tnt --save-x0 "$OUT/x0"
    fi
    if has forms; then
      run F_explicit "$ds" "$g2o" "$init" "$SEEDS" tnt-explicit
      run F_explvarpro "$ds" "$g2o" "$init" "$SEEDS" tnt-varpro
      [[ " $DENSE_DATASETS " == *" $ds "* ]] && run F_dense "$ds" "$g2o" "$init" "$SEEDS" tnt-dense
    fi
    if has precond; then
      for pc in none jacobi block; do run "P_$pc" "$ds" "$g2o" "$init" "$SEEDS" tnt --precond "$pc"; done
    fi
    if has ladder; then
      VARPRO_TNT_DELTA0=1 run K1_delta0 "$ds" "$g2o" "$init" "$SEEDS" tnt
      VARPRO_TNT_DELTA0=1 VARPRO_TNT_MAX_TPCG=300 run K2_cap300 "$ds" "$g2o" "$init" "$SEEDS" tnt
      VARPRO_TNT_DELTA0=1 VARPRO_TNT_MAX_TPCG=300 VARPRO_TNT_KAPPA=0.35 VARPRO_TNT_THETA=0.5 \
        run K3_accel_settings "$ds" "$g2o" "$init" "$SEEDS" tnt
      run A0_accel "$ds" "$g2o" "$init" "$SEEDS" accel
      ACCEL_VARPRO_INITIAL_RADIUS=5 ACCEL_VARPRO_PTCG_MAX_ITERS=80 ACCEL_VARPRO_FORCING_MAX=0.1 \
        ACCEL_VARPRO_PTCG_MNORM=1 run A1_accel_tnt_settings "$ds" "$g2o" "$init" "$SEEDS" accel
    fi
    if has sesync; then
      if [[ -x "${SESYNC_BENCH:-}" ]]; then
        for ((s = 0; s < SEEDS; s++)); do
          x0="$OUT/x0/${ds}_${init}_seed$s.txt"
          [[ -f "$x0" ]] || { echo "no $x0"; continue; }
          echo "=== [S_sesync] $ds ($init) seed $s"
          ( "$SESYNC_BENCH" --g2o "$g2o" --x0 "$x0" --f-star "${FSTAR[$ds]}" --seed "$s" --init "$init" \
              --rmax "$RANK" --threads "$OPENBLAS_NUM_THREADS" --csv "$OUT/S_sesync.csv" 2>&1 \
              || echo "[FAIL] S_sesync $ds seed $s: exit $?" ) | tee -a "$OUT/logs/S_sesync.log"
        done
      else
        echo "sesync block skipped: build it with 30_build_sesync_bench.sh or set SESYNC_BENCH"
      fi
    fi
    if has profile; then
      run R_K0 "$ds" "$g2o" "$init" 1 tnt --profile
      VARPRO_TNT_DELTA0=1 VARPRO_TNT_MAX_TPCG=300 VARPRO_TNT_KAPPA=0.35 VARPRO_TNT_THETA=0.5 \
        run R_K3 "$ds" "$g2o" "$init" 1 tnt --profile
      run R_A0 "$ds" "$g2o" "$init" 1 accel --profile
    fi
  done
done

echo; echo "======== summary"
python3 "$HERE/32_summarize_ablation.py" "$OUT" | tee "$OUT/summary.md"
echo; echo "Results in $OUT  (tables: $OUT/ablation_tables.tex, report: $OUT/ablation_report.pdf if pdflatex is installed)"
