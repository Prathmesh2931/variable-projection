#!/usr/bin/env bash
# Reproduce the frozen v6 table (branch accelerated-varpro-final):
#   Pass A  reference + certificate, 1 Accel run per dataset -> f* and SO3_OPT/SDP_LB
#   Pass B  TNT(Implicit) vs CpuRTR vs AccelVarPro, same x0 per seed, same stop rule
#           (grad 1e-6, rel. decrease 1e-6), certificate off, gaps vs Pass A's f*
#
#   DATA_DIR=data/se_sync bash scripts/accel/reproduce_v6.sh 2>&1 | tee reproduce_v6.log
# Knobs (env): DATA_DIR, OUT, BIN, DATASETS, INITS ("odom random"), SEEDS (5), RANK (5),
#              OPENBLAS_NUM_THREADS (4, as in the v6 run)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
BIN="${BIN:-$ROOT/build/bin/benchmark_three_way}"
DATA_DIR="${DATA_DIR:-$ROOT/data/se_sync}"
OUT="${OUT:-$ROOT/results/v6_$(date +%Y%m%d_%H%M%S)}"
SEEDS="${SEEDS:-5}"; RANK="${RANK:-5}"; INITS="${INITS:-odom random}"
DATASETS="${DATASETS:-parking-garage sphere2500 torus3D cubicle grid3D rim}"

[[ -x "$BIN" ]] || { echo "missing $BIN (build first, see README)"; exit 1; }
for ds in $DATASETS; do
  [[ -s "$DATA_DIR/$ds.g2o" ]] || { echo "missing $DATA_DIR/$ds.g2o (run scripts/accel/fetch_datasets.sh)"; exit 1; }
done

# Frozen v6 configuration, spelled out so the log records it. All except
# CHOLMOD_LNZ equal the code defaults; LNZ=0 forces CHOLMOD supernodal + METIS.
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export ACCEL_VARPRO_GAUGE=0 ACCEL_VARPRO_PTCG_MNORM=0 ACCEL_VARPRO_PTCG_MAX_ITERS=300 \
       ACCEL_VARPRO_PTCG_REL_TOL=0 ACCEL_VARPRO_CHOLMOD_LNZ=0 ACCEL_VARPRO_GRAD_TOL=1e-6 \
       ACCEL_VARPRO_SADDLE_ESCAPES=2
unset ACCEL_VARPRO_PROFILE ACCEL_VARPRO_TRACE ACCEL_VARPRO_PTCG_LOG ODOM_LIFT_EPS VARPRO_MAX_ITERATIONS

mkdir -p "$OUT"
REF="$OUT/reference_certificate.csv"; TIM="$OUT/timing.csv"
git -C "$ROOT" rev-parse HEAD > "$OUT/commit.txt" 2>/dev/null || echo "no git" > "$OUT/commit.txt"
{ env | grep -E '^(ACCEL_VARPRO|OPENBLAS|OMP)' | sort; lscpu 2>/dev/null | grep -E 'Model name|^CPU\(s\)'; } \
  | tee "$OUT/config.env"

fstar() {  # best referee cost of the Pass A rows for dataset file name $1
  python3 - "$REF" "$1" <<'PY'
import csv, sys
rows = [r for r in csv.DictReader(open(sys.argv[1])) if r["dataset"] == sys.argv[2]]
print(min(float(r["referee_cost"]) for r in rows) if rows else "")
PY
}

for ds in $DATASETS; do
  g2o="$DATA_DIR/$ds.g2o"
  echo "######## $ds"
  echo "--- Pass A: reference + certificate"
  ACCEL_VARPRO_REL_DECREASE_TOL=0 ACCEL_VARPRO_CERTIFY=1 \
    "$BIN" --dataset "$g2o" --rank "$RANK" --seeds 1 --init random --solvers accel \
    --csv "$REF" 2>&1 | grep -v "Regularized Cholesky preconditioner"
  FS="$(fstar "$ds.g2o")"
  [[ -z "$FS" ]] && { echo "no reference cost for $ds; skipping Pass B"; continue; }
  echo "f* = $FS"
  for init in $INITS; do
    echo "--- Pass B: $ds ($init), $SEEDS seeds"
    ACCEL_VARPRO_REL_DECREASE_TOL=1e-6 \
      "$BIN" --dataset "$g2o" --rank "$RANK" --seeds "$SEEDS" --init "$init" \
      --solvers tnt,cpurtr,accel --accel-no-cert --f-star "$FS" --csv "$TIM" 2>&1 \
      | grep -v "Regularized Cholesky preconditioner"
  done
done

echo; echo "======== Pass A: reference + certificate"
python3 - "$REF" <<'PY' | tee "$OUT/certificate_table.txt"
import csv, sys
print(f"{'dataset':22} {'f*(referee)':>18} {'certificate':>12} {'lambda_min':>11} {'cert_ms':>9} {'rtr_ms':>9}")
for r in csv.DictReader(open(sys.argv[1])):
    print(f"{r['dataset']:22} {float(r['referee_cost']):18.9f} {r['accel_certificate']:>12} "
          f"{float(r['accel_lambda_min']):11.3e} {float(r['accel_cert_ms']):9.1f} {float(r['accel_rtr_ms']):9.1f}")
PY
echo; echo "======== Pass B: medians over seeds"
python3 "$HERE/summarize_three_way.py" "$TIM" | tee "$OUT/timing_summary.txt"
echo; echo "Results in $OUT"
