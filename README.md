# SPARSER + AcceleratedVarPro (v9: lean TNT + faster Accel setup)

This fork of [`UMich-RobotExploration/variable-projection`](https://github.com/UMich-RobotExploration/variable-projection) (SPARSER) adds two things:

- **`Formulation::AcceleratedVarPro`** ("Accel"), a CPU RTR/pTCG solver for SE(3) pose-graph optimization.
- **Lean TNT**, an opt-in switch that removes repeated work from SPARSER's own `TNT(Implicit)` solver.

Both are measured with one benchmark against SPARSER's solvers. The original README is kept in `README.upstream.md`.

**Branch:** `lean-tnt-v9`. (`accelerated-varpro-final`, commit `bfa258e`, is the older frozen v6 state. It has no lean TNT, no setup fix and no Nick-report scripts.)

1. [What was changed](#1-what-was-changed)
2. [Build on Ubuntu](#2-build-on-ubuntu)
3. [Get the datasets](#3-get-the-datasets)
4. [Reproduce the report (one command)](#4-reproduce-the-report-one-command)
5. [Read the outputs](#5-read-the-outputs)
6. [Docker](#6-docker)
7. [Runtime switches](#7-runtime-switches)
8. [Timing hygiene](#8-timing-hygiene)
9. [Troubleshooting](#9-troubleshooting)

---

## 1. What was changed

The details, with before/after code and measured savings, are in `docs/accelerated_varpro_changes.pdf`.

**Shared by all solvers**
- `src/PyfgTextParser.cpp`, `fromQuat`: the quaternion is normalized before it becomes a rotation matrix. PyFG stores about 7 digits, so the rotations were slightly non-orthogonal before. This changes the input data for **every** solver, including upstream TNT.

**Accel (prototype RTR/pTCG)**
- It solves the same translation-reduced Schur problem as `TNT(Implicit)` at rank 5, with the same kind of (Q + μI) preconditioner. The differences are:
  - a row-grouped Kronecker-reduced operator;
  - a pTCG cap of 300;
  - no gauge pin;
  - CHOLMOD supernodal solves;
  - μ from a Gershgorin bound with κ_max = 1e8.
- Preconditioner setup (v9): one `cholmod_analyze` with CHOLMOD's own ordering choice (AMD, with METIS only if fill is bad), and no explicit symmetrize (`ACCEL_VARPRO_SETUP_FAST=1`, the default).
- Optional single-precision factor (`ACCEL_VARPRO_PRECOND_FLOAT=1`). This needs CHOLMOD 5; see §2.
- `[setup:precond]`, `[setup:reduced]` and `[setup:bridge]` timers, printed with `--profile`.

**TNT (upstream solver), all opt-in, so the defaults are unchanged**
- `VARPRO_TNT_LEAN=1` turns on six pieces. Any subset can be given as a list, e.g. `VARPRO_TNT_LEAN=pg,hs`.

  | piece | what it does |
  |---|---|
  | `pg` | reuse P(grad) instead of recomputing it |
  | `hs` | reuse H·s from CG, so there is no extra HVP per outer step |
  | `obj` | reuse Q_sY from f in the gradient |
  | `hvp` | row-block HVP |
  | `retract` | polar retraction instead of JacobiSVD |
  | `metric` | elementwise metric instead of trace |

  The iterates stay the same.
- `--precond chol64|chol32`: the preconditioner calls CHOLMOD directly, in double or single precision. chol32 needs CHOLMOD 5.
- `VARPRO_TNT_*` settings knobs and `VARPRO_PROFILE` kernel timers (from the v8 ablation).
- BlockCholesky size fix for a pinned translation (`src/Problem.cpp`).
- **Submodule change:** lean TNT also changes `libs/Optimization` (STPCG returns H·s; TNT uses it). That change ships as `patches/optimization_lean_tnt.patch` and must be applied after the submodule checkout (§2).

## 2. Build on Ubuntu

```bash
sudo apt-get update && sudo apt-get install -y \
  build-essential cmake git pkg-config ca-certificates curl python3 \
  libeigen3-dev libsuitesparse-dev libmetis-dev libopenblas-dev liblapack-dev \
  texlive-latex-base texlive-latex-extra     # texlive only for the report PDF
```

```bash
# The submodule URLs are SSH. Without a GitHub SSH key, use HTTPS:
git config --global url."https://github.com/".insteadOf git@github.com:

git clone https://github.com/Prathmesh2931/variable-projection.git
cd variable-projection
git switch lean-tnt-v9
git submodule update --init --recursive
git -C libs/Optimization apply ../../patches/optimization_lean_tnt.patch   # required, see §1

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS="-include cstdint"
cmake --build build -j"$(nproc)" --target benchmark_three_way
```
- `-include cstdint` works around a missing include in upstream `Symbol.h`, which breaks GCC 13 and later.
- `Release` adds `-O3 -march=native`, so build on the machine you time on.
- To check that the patch went in, run `grep -n Hs_out libs/Optimization/include/Optimization/LinearAlgebra/IterativeSolvers.h`. It should print matches. Without the patch, `Solver.cpp` does not compile.

**Ubuntu 22.04 vs 24.04.** 22.04 ships SuiteSparse 5 (CHOLMOD 3), which has no single-precision factor.
- On 22.04, everything except `--precond chol32` (T3) and `ACCEL_VARPRO_PRECOND_FLOAT=1` (A2) works. Those two runs fail or fall back to double.
- 24.04 (CHOLMOD 5) runs all configurations. Check with `dpkg -l | grep libcholmod`; `libcholmod5` is needed for float.

**Smoke test** (about a second):
```bash
./build/bin/benchmark_three_way --dataset examples/data/pgo/smallGrid3D/smallGrid3D.pyfg \
  --rank 5 --seeds 1 --init random --solvers tnt,accel --accel-no-cert
VARPRO_TNT_LEAN=1 ./build/bin/benchmark_three_way --dataset examples/data/pgo/smallGrid3D/smallGrid3D.pyfg \
  --rank 5 --seeds 1 --init random --solvers tnt --accel-no-cert
```
- The costs should agree to about 1e-6 relative.
- The lean run should print `[lean] pg=1 hs=1 ...` and show the same outer/inner counts as plain TNT.

## 3. Get the datasets

```bash
bash scripts/accel/fetch_datasets.sh data/se_sync   # sphere2500 torus3D grid3D parking-garage cubicle rim (.g2o)
```

> **The costs from SE-Sync `.g2o` files are 2× the costs of the repo's `.pyfg` files** (e.g. sphere2500: 1687.0 vs 843.50). Don't compare across the two conventions. The f* values in the scripts are in the `.g2o` convention.

## 4. Reproduce the report (one command)

```bash
G2O_SEARCH="$PWD/data/se_sync" VP="$PWD" BLOCKS="main profile forms" \
  bash scripts/accel/35_run_v9.sh 2>&1 | tee v9.log
python3 scripts/accel/37_make_nick_report.py --v9 results/v9_<timestamp> --out nick_report
```
- `35_run_v9.sh` runs every dataset with 5 seeds, the same x0 per seed for all solvers, stopping at gradient 1e-6 plus relative decrease 1e-6, with no certificate. f* is fixed from Pass A of v6 (it is inside the script).
- My rough guess for the run time is 30–60 minutes on a laptop, dominated by parking-garage and rim. A first try: `QUICK=1 bash scripts/accel/35_run_v9.sh` (1 seed, sphere/torus/grid3D).
- `37_make_nick_report.py` writes `nick_report.tex` and `.pdf`. `--v8 <folder>` is only needed if Explicit/ExplicitVarPro come from an older ablation run.

| block | configs | what for |
|---|---|---|
| `main` | T0 TNT default, T1 TNT lean, T2 lean+chol64, T3 lean+chol32, A0 Accel old setup, A1 Accel new setup, A2 Accel float | Table 1 |
| `forms` | F_explicit, F_explvarpro (TNT with the other formulations) | Table 1 columns "Explicit" and "Expl+VP" |
| `profile` | R_T0, R_T1, R_T3, R_A0, R_A1, R_A2 (1 seed, `--profile`) | Table 2 (time breakdown) |
| `parts` | L_pg … L_metric (lean pieces one at a time, 1 seed) | optional ablation of lean TNT |

`36_summarize_v9.py` runs at the end and writes `summary.md`.

## 5. Read the outputs

`results/v9_<timestamp>/` contains:
- `config.env`, `machine.txt`, `variable-projection.commit`;
- one CSV per config (`T0_tnt.csv`, `A1_accel_new_setup.csv`, …);
- `logs/<config>.log` (the profile logs feed Table 2);
- `summary.md`.

Key CSV columns:
- `setup_s`, `solve_s`, `total_s`;
- `outer`, `inner`;
- `referee_cost`: the residual-form objective. This is what decides the comparison;
- `t_gap_1e-06`: time to relative gap 1e-6, setup included. `-` means it was not reached.

**Compare `t_gap_1e-06`, not `total_s`.** The solvers stop at different final accuracies, so `total_s` is not a fair comparison.

## 6. Docker

Build the image **from this branch, after the patch step in §2**, on the machine that runs the timings (`-march=native`). An image built from `accelerated-varpro-final` contains neither lean TNT nor the setup fix. The base image must be Ubuntu 24.04 if you want the float runs.

```bash
docker build -t sparser-accel:v9 .
docker run --rm --cpuset-cpus="<P-cores>" --entrypoint bash \
  -v "$PWD/data/se_sync:/data:ro" -v "$PWD/results/docker:/out" \
  -e G2O_SEARCH=/data -e OUT=/out/v9_run1 -e BLOCKS="main profile forms" \
  sparser-accel:v9 scripts/accel/35_run_v9.sh
```
The Dockerfile has not been test-built with the v9 changes yet. If it fails, use the bare-metal steps in §2.

## 7. Runtime switches

Set by `35_run_v9.sh` (Accel uses the frozen v6 values):

| variable | value in runs | code default | meaning |
|---|---|---|---|
| `ACCEL_VARPRO_GAUGE` | 0 | 0 | 1 pins pose 0 (slower) |
| `ACCEL_VARPRO_PTCG_MNORM` | 0 | 0 | Euclidean trust region |
| `ACCEL_VARPRO_PTCG_MAX_ITERS` | 300 | 300 | pTCG cap |
| `ACCEL_VARPRO_PTCG_REL_TOL` | 0 | 0 | floor on the forcing tolerance |
| `ACCEL_VARPRO_GRAD_TOL` | 1e-6 | 1e-6 | gradient stop |
| `ACCEL_VARPRO_REL_DECREASE_TOL` | 1e-6 | 1e-6 | relative-decrease stop |
| `ACCEL_VARPRO_SADDLE_ESCAPES` | 2 | 2 | max saddle escapes |
| `ACCEL_VARPRO_CHOLMOD_LNZ` | **0** | not 0 | 0 forces CHOLMOD supernodal. **Set it explicitly**: the code default uses Eigen simplicial on mid-size problems, which was much slower on rim |
| `ACCEL_VARPRO_SETUP_FAST` | 1 (A1), 0 (A0) | 1 | one CHOLMOD analyze, no symmetrize |
| `ACCEL_VARPRO_PRECOND_FLOAT` | 1 (A2 only) | 0 | single-precision factor (CHOLMOD 5) |
| `ACCEL_VARPRO_MAX_COND` | not set | 1e8 | κ_max for the regularizer μ |
| `VARPRO_TNT_LEAN` | 1 (T1–T3) | off | `1` or a list from `pg,hs,obj,hvp,retract,metric` |
| `VARPRO_TNT_PRECON` | not set | RegChol | `none` / `jacobi` (ablation only) |
| `VARPRO_TNT_CHOL_MU` | not set | LOBPCG μ | override μ for `--precond chol32/chol64` |
| `VARPRO_PROFILE` | via `--profile` | off | kernel timers and call counts |
| `OPENBLAS_NUM_THREADS` | 4 | all cores | BLAS threads |
| `VARPRO_MAX_COMPUTATION_TIME` | 120 | – | per-run time limit (s) |

The script unsets profiling and trace variables for timing runs. If you run by hand, leave `ACCEL_VARPRO_PROFILE`, `ACCEL_VARPRO_TRACE` and `ACCEL_VARPRO_PTCG_LOG` unset.

## 8. Timing hygiene

- **Hybrid Intel CPUs** (12th gen and later, including i9 desktop/laptop parts) mix P-cores and E-cores. Run on P-cores only, e.g. `taskset -c <P-cores> bash scripts/accel/35_run_v9.sh`.
  - `lscpu --extended` shows them: P-cores have the higher MAXMHZ and two threads per core.
  - Pick one thread per P-core. Don't assume the numbering; check it on your machine.
- `OPENBLAS_NUM_THREADS=4` was used for all reported numbers. I expect more cores to change the comparison only a little, because most of the time goes to sparse triangular solves, which are mostly sequential (not yet measured on a 24-core machine).
- Close browsers and indexers, use a new output folder per run, and report medians over 5 seeds.

## 9. Troubleshooting

| symptom | fix |
|---|---|
| `uint64_t` not declared in `Symbol.h` | `-DCMAKE_CXX_FLAGS="-include cstdint"` |
| submodule asks for SSH keys | `git config --global url."https://github.com/".insteadOf git@github.com:` |
| `libs/Optimization does not contain a CMakeLists.txt` | `git submodule update --init --recursive` |
| `Solver.cpp`: no member `reuse_cg_hessian_products`, or STPCG argument count error | the Optimization patch is missing: `git -C libs/Optimization apply ../../patches/optimization_lean_tnt.patch` |
| `git apply` says "patch does not apply" | the submodule is not at the pinned commit `c3e4821`. Run `git submodule update` again, or check `git -C libs/Optimization status` for a patch that is already applied |
| T3 / A2 fail or print a CHOLMOD single-precision error | CHOLMOD < 5 (Ubuntu 22.04). Skip them: `BLOCKS="main profile forms"` still produces the rest; T3/A2 show as `--` |
| a dataset is "skipped: no .g2o" | set `G2O_SEARCH` to the folder from §3 |
| the report shows `--` in a column | that config's CSV or profile log is missing (e.g. `forms` was not run) |
| parking-garage TNT shows `n.r.` | expected: TNT's CG cap is 80 and it does not reach 1e-6 within the time limit (see docs) |
