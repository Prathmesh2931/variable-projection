# SPARSER + AcceleratedVarPro

This fork of [`UMich-RobotExploration/variable-projection`](https://github.com/UMich-RobotExploration/variable-projection) (SPARSER) adds **`Formulation::AcceleratedVarPro`**. It is a CPU solver for certifiable SE(3) pose-graph optimization (PGO), and it comes with a benchmark that compares it against SPARSER's own solvers. The original README is kept in `README.upstream.md`.

**Branch:** `accelerated-varpro-final`. The frozen v6 configuration is commit `bfa258e`.

Contents:

1. [What was added](#1-what-was-added)
2. [Build on Ubuntu](#2-build-on-ubuntu-2204--2404)
3. [Get the datasets](#3-get-the-datasets)
4. [Reproduce the main table (Pass A + Pass B)](#4-reproduce-the-main-table-pass-a--pass-b)
5. [Read the outputs](#5-read-the-outputs)
6. [Optional: paper inits and kernel microbenchmarks](#6-optional-paper-inits-and-kernel-microbenchmarks)
7. [Docker](#7-docker)
8. [Runtime configuration](#8-runtime-configuration-accel_varpro_)
9. [Timing hygiene](#9-timing-hygiene)
10. [Troubleshooting](#10-troubleshooting)

---

## 1. What was added

- **`Formulation::AcceleratedVarPro`**
  - It solves the same translation-reduced (Schur) problem as SPARSER's `TNT(Implicit)`, Q_s V = Q_RR V − B L⁻ᵀ L⁻¹ Bᵀ V, at rank p = 5.
  - It uses the same zero-padded (Q + μI) preconditioner.
  - The difference is the implementation:
    - contiguous row-major 3N × p storage;
    - multi-RHS CHOLMOD supernodal solves with METIS ordering;
    - μ = ‖M̄‖∞ / (0.9 (κ_max − 1)), which bounds cond ≤ κ_max with no eigenvalue estimate.
  - The algorithm itself is SPARSER's, so any speedup is an implementation result.
- **RTR + pTCG changes**
  - No rotation gauge pin (`ACCEL_VARPRO_GAUGE=0`, which is what TNT does).
  - pTCG cap raised from 100 to 300.
  - Forcing term η_k = min(0.35, √‖g_k‖).
  - Cancellation-free model decrease.
  - A precision-floor stop at 100 ε_mach max(1, |f|).
- **Dual certificate and saddle escape**
  - The certificate runs a Y-deflated block LOBPCG on S(Y) = Q_s − Λ(Y) and reports `SO3_OPT` or `SDP_LB`.
  - At rank-deficient saddles, an escape step Ẏ = v wᵀ with Y w = 0.
- **`benchmarks/benchmark_three_way`**
  - It runs `TNT(Implicit)`, `CpuRTR` and `AccelVarPro` from the **same x0** on each seed, with the same stopping rule (gradient 1e-6, relative decrease 1e-6).
  - It scores every solver with one residual-form referee objective and records time-to-accuracy t_ε against a fixed f*.
  - `.g2o` inputs are converted to `.pyfg`, and quaternions are normalized during conversion, because VarPro's `fromQuat()` does not normalize them.

## 2. Build on Ubuntu (22.04 / 24.04)

```bash
sudo apt-get update && sudo apt-get install -y \
  build-essential cmake git pkg-config ca-certificates curl python3 \
  libeigen3-dev libsuitesparse-dev libmetis-dev libopenblas-dev liblapack-dev
```
You need CMake ≥ 3.18, Eigen ≥ 3.3.7 (3.4 tested), SuiteSparse (CHOLMOD, SPQR) and METIS. The build was tested with GCC 13 on Ubuntu 24.04.

```bash
# The submodule URLs in .gitmodules are SSH. Without a GitHub SSH key, use HTTPS:
git config --global url."https://github.com/".insteadOf git@github.com:

git clone https://github.com/Prathmesh2931/variable-projection.git
cd variable-projection
git switch accelerated-varpro-final
git submodule update --init --recursive && git apply --directory=libs/Optimization patches/optimization_lean_tnt.patch

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS="-include cstdint"
cmake --build build -j"$(nproc)" --target benchmark_three_way benchmark_schur benchmark_precompute
```
- The `-include cstdint` flag works around a missing `<cstdint>` include in upstream `Symbol.h`, which breaks the build on GCC 13 and later.
- The `Release` build already adds `-O3 -march=native`. Build on the machine you time on.
- Binaries land in `build/bin/`.

**Smoke test** (one small dataset from the repo, about a second):
```bash
./build/bin/benchmark_three_way --dataset examples/data/pgo/smallGrid3D/smallGrid3D.pyfg \
  --rank 5 --seeds 1 --init random --solvers tnt,cpurtr,accel --accel-no-cert
```
The three solvers' referee costs should agree to within about 1e-6 relative.

## 3. Get the datasets

The main table uses six SE(3) graphs from the SE-Sync repository: sphere2500, torus3D, grid3D, parking-garage, cubicle and rim.
```bash
bash scripts/accel/fetch_datasets.sh data/se_sync     # downloads the 6 .g2o files
```
- `benchmark_three_way --dataset` accepts a `.g2o`, a `.pyfg`, or a directory that contains one.
- A `.g2o` file is converted once to `/tmp/three_way_<name>.pyfg`.

> **The two cost conventions differ by a factor of 2.** Costs computed from the SE-Sync `.g2o` files are exactly **2×** the costs of the repo's own `.pyfg` files (`examples/data/pgo/*`, including the paper's `results.json`). For example, sphere2500 gives f* ≈ 1687.0 from the `.g2o` and 843.50 from the repo `.pyfg`. Never compare numbers across the two.

## 4. Reproduce the main table (Pass A + Pass B)

**One command** runs all 6 datasets, both inits and 5 seeds. It is the longest run here, dominated by parking-garage and rim.
```bash
DATA_DIR=data/se_sync bash scripts/accel/reproduce_v6.sh 2>&1 | tee reproduce_v6.log
```
- Output goes to `results/v6_<timestamp>/`.
- To try a subset first: `DATASETS="sphere2500 torus3D" SEEDS=1 INITS=random bash scripts/accel/reproduce_v6.sh`.

The script does the following for each dataset.

**Pass A: reference and certificate.** This is one Accel run, polished to the gradient tolerance (the relative-decrease stop is off) with the certificate on. Its referee cost is the dataset's f*.
```bash
ACCEL_VARPRO_REL_DECREASE_TOL=0 ACCEL_VARPRO_CERTIFY=1 \
  ./build/bin/benchmark_three_way --dataset data/se_sync/sphere2500.g2o \
  --rank 5 --seeds 1 --init random --solvers accel --csv results/reference_certificate.csv
```
Take f* as the `referee_cost` column of that row.

**Pass B: timing.** This runs all three solvers with the same x0 per seed and the matched stopping rule. The certificate is off, because TNT doesn't compute one. Gaps are measured against **Pass A's f\***.
```bash
ACCEL_VARPRO_REL_DECREASE_TOL=1e-6 \
  ./build/bin/benchmark_three_way --dataset data/se_sync/sphere2500.g2o \
  --rank 5 --seeds 5 --init random --solvers tnt,cpurtr,accel --accel-no-cert \
  --f-star <f* from Pass A> --csv results/timing.csv
# repeat with --init odom
```

Both passes use the same environment: `OPENBLAS_NUM_THREADS=4` plus the frozen settings in [§8](#8-runtime-configuration-accel_varpro_). The script exports them and writes them to `config.env`.

`benchmark_three_way` flags:

| flag | meaning |
|---|---|
| `--dataset P` | `.g2o`, `.pyfg` or a directory |
| `--rank p` | Stiefel rank (default 5) |
| `--seeds K` | seeds 0..K−1. Each seed gives one x0, shared by all solvers |
| `--init random\|odom` | random point on the manifold, or a spanning-tree odometry init lifted to rank p |
| `--solvers a,b` | any of `tnt`, `cpurtr`, `accel`, `tnt-varpro` |
| `--f-star F` | reference optimum for the gap and t_ε columns (Pass B). Without it, the best referee cost of that seed is used |
| `--targets 1e-2,1e-4,1e-6` | relative gaps ε for the `t_gap_ε` columns |
| `--accel-no-cert` | sets `ACCEL_VARPRO_CERTIFY=0` |
| `--cpurtr-max-outer N` | CpuRTR outer-iteration cap (default 500) |
| `--csv F` | append rows to F. The header is written only if F is new, so use a new file per experiment |

## 5. Read the outputs

`results/v6_<timestamp>/` contains:

| file | content |
|---|---|
| `config.env` | the environment and CPU model used |
| `commit.txt` | the git commit that was benchmarked |
| `reference_certificate.csv`, `certificate_table.txt` | Pass A: f*, the certificate label (`SO3_OPT` = globally optimal; `SDP_LB` = valid lower bound), λ_min, certificate time |
| `timing.csv` | Pass B: one row per dataset × init × seed × solver |
| `timing_summary.txt` | Pass B medians over seeds (`python3 scripts/accel/summarize_three_way.py timing.csv`) |

Key `timing.csv` columns:
- `setup_s`, `solve_s`, `total_s`: wall time in seconds.
- `outer`, `inner`: trust-region and CG iterations.
- `referee_cost`: the residual-form objective. This column, not each solver's internal cost, is what decides the comparison.
- `stop`: the stopping reason.
- `t_gap_ε`: the first time the solver's cost was within ε·|f*| of f*. A `-` means it never got there.
- `accel_*`: Accel internals (backend, μ, rejected steps, λ_min, certificate).

**How to compare.** Report **t_ε (e.g. t_gap_1e-06)**, not `total_s`. Accel usually stops at a relative gap of 1e-8 to 1e-7, while TNT stops at 1e-10 to 1e-12. So `total_s` slightly favours Accel.

## 6. Optional: paper inits and kernel microbenchmarks

This section needs the v7bench benchmark changes. Check that `benchmarks/accel_micro_common.hpp` exists. It also uses the repo's own datasets in `examples/data/pgo/`, which ship the paper's initializations (`inits/rank5_init{1..5}.txt`) and results (`results.json`).
```bash
bash scripts/accel/run_v7bench.sh 2>&1 | tee v7bench.log          # passes A, B and C below
PASSES="B C" bash scripts/accel/run_v7bench.sh                     # skip the solver runs
```
Output goes to `results/v7bench_<timestamp>/`. These runs use one thread and are pinned to CPU 0 (`PIN_CPU`).

| pass | what | output |
|---|---|---|
| A | `benchmark_three_way --init official` on smallGrid3D, sphere2500, torus3D, parking-garage and grid3D (5 paper inits each). The results are checked against `results.json` (formulation 2 = Implicit): f(x0) against `costs[0]`, the final cost, and the iteration count | `official.csv`, `official_vs_results_json.md` |
| B | `benchmark_schur --accel`: 1000 reps of each kernel (Schur operator, Riemannian HVP, preconditioner, preconditioner + projection) for VarPro and for Accel. Both get the same Y and V. Reports median [p25, p75] plus operator-consistency checks | `micro.csv`, `micro.csv.checks.csv`, `micro.md` |
| C | `benchmark_precompute --accel`: setup cost of VarPro (implicit precompute vs the rest) and of Accel (extract, reduce, preconditioner), median of 5 runs | `precompute.tsv` |

Notes:
- Only 4 of the 6 main-table datasets have paper inits. cubicle and rim aren't in the repo.
- Times in `results.json` come from the paper's 24-core machine. Compare its costs and iteration counts, not its times.
- In the consistency checks, expect a scale of s = 2 for the Schur operator (VarPro uses Q_s, Accel uses Q_s/2) and s = 1 for the gradient and the HVP, each with a residual near 1e-12. A residual of 1e-6 or more means the two kernels don't compute the same thing, so don't use the timings.

## 7. Docker

Use Docker on a **Linux host**, and build the image **on the machine that runs the timings**, because the code is compiled with `-march=native`. Docker Desktop on macOS or Windows is fine for checking correctness but not for timing.

```bash
# on the host, inside the cloned repo (Section 2), with submodules checked out
docker build -t sparser-accel:latest .
bash scripts/accel/fetch_datasets.sh data/se_sync
mkdir -p results/docker
```
The image builds the three benchmarks into `build/bin`. Its **entrypoint is `benchmark_three_way`**, and the frozen v6 settings (§8, with Pass B's `REL_DECREASE_TOL=1e-6`) are baked in as environment variables. Datasets go in `/data` and results in `/out`. **Use a new output directory per run**, because CSVs are appended to.

```bash
# Smoke test (dataset shipped in the image)
docker run --rm sparser-accel:latest \
  --dataset examples/data/pgo/smallGrid3D/smallGrid3D.pyfg \
  --rank 5 --seeds 1 --init random --solvers tnt,cpurtr,accel --accel-no-cert

# One dataset by hand. Pass A overrides two baked-in settings:
docker run --rm -v "$PWD/data/se_sync:/data:ro" -v "$PWD/results/docker:/out" \
  -e ACCEL_VARPRO_REL_DECREASE_TOL=0 -e ACCEL_VARPRO_CERTIFY=1 sparser-accel:latest \
  --dataset /data/sphere2500.g2o --rank 5 --seeds 1 --init random --solvers accel \
  --csv /out/reference_certificate.csv
# Pass B, with f* = referee_cost from the Pass A row:
docker run --rm --cpuset-cpus="0,2,4,6" -v "$PWD/data/se_sync:/data:ro" -v "$PWD/results/docker:/out" \
  sparser-accel:latest \
  --dataset /data/sphere2500.g2o --rank 5 --seeds 5 --init random \
  --solvers tnt,cpurtr,accel --accel-no-cert --f-star <f*> --csv /out/timing.csv

# Full Pass A + Pass B for all 6 datasets (Section 4): the scripts need --entrypoint bash
docker run --rm --cpuset-cpus="0,2,4,6" --entrypoint bash \
  -v "$PWD/data/se_sync:/data:ro" -v "$PWD/results/docker:/out" -e OUT=/out/v6_run1 \
  sparser-accel:latest scripts/accel/reproduce_v6.sh

# Section 6 (paper inits + microbenchmarks)
docker run --rm --cpuset-cpus="0" --entrypoint bash -v "$PWD/results/docker:/out" \
  -e OUT=/out/v7bench_run1 sparser-accel:latest scripts/accel/run_v7bench.sh
```
`--cpuset-cpus` keeps the run on performance cores; see [§9](#9-timing-hygiene) to choose the CPU numbers.

## 8. Runtime configuration (`ACCEL_VARPRO_*`)

These are the frozen v6 values. `scripts/accel/reproduce_v6.sh` exports all of them.

| variable | v6 value | code default | meaning |
|---|---|---|---|
| `ACCEL_VARPRO_GAUGE` | 0 | 0 | 1 pins pose 0's rotation (slower: it clashes with the unpinned preconditioner) |
| `ACCEL_VARPRO_PTCG_MNORM` | 0 | 0 | trust region in the Euclidean norm (1 = preconditioner M-norm) |
| `ACCEL_VARPRO_PTCG_MAX_ITERS` | 300 | 300 | pTCG iteration cap per outer step |
| `ACCEL_VARPRO_PTCG_REL_TOL` | 0 | 0 | lower floor on the pTCG forcing tolerance |
| `ACCEL_VARPRO_FORCING_MAX` | 0.35 | 0.35 | η_k = min(FORCING_MAX, √‖g_k‖) |
| `ACCEL_VARPRO_PRECISION_FLOOR` | 100 | 100 | stop when the model decrease is below this × ε_mach·max(1, \|f\|) |
| `ACCEL_VARPRO_GRAD_TOL` | 1e-6 | 1e-6 | gradient-norm stop (same as TNT) |
| `ACCEL_VARPRO_REL_DECREASE_TOL` | 1e-6 (Pass B), 0 (Pass A) | 1e-6 | relative-decrease stop (same as TNT) |
| `ACCEL_VARPRO_SADDLE_ESCAPES` | 2 | 2 | maximum saddle escapes |
| `ACCEL_VARPRO_CERTIFY` | 1 (Pass A), 0 (Pass B) | 1 | run the dual certificate |
| `ACCEL_VARPRO_CHOLMOD_LNZ` | **0** | not 0 | factor-size threshold for CHOLMOD supernodal + METIS. 0 forces it. **Set this explicitly**: with the code default, mid-size problems use Eigen's simplicial Cholesky, which was much slower on rim |
| `OPENBLAS_NUM_THREADS` | 4 | all cores | BLAS threads used for the v6 table |

Unset `ACCEL_VARPRO_PROFILE`, `ACCEL_VARPRO_TRACE`, `ACCEL_VARPRO_PTCG_LOG` and `VARPRO_MAX_ITERATIONS` for timing runs. Profiling adds overhead.

## 9. Timing hygiene

- **Hybrid Intel CPUs** (12th gen and later, e.g. the i5-13420H used for v6) mix P-cores and E-cores. Run on P-cores only: use `taskset -c 0,2,4,6 <cmd>` on bare metal, or `--cpuset-cpus` in Docker. `lscpu --extended` shows which CPU numbers are P-cores (they have the higher MAXMHZ). On most Linux kernels these are the lowest numbers, two hyper-threads per core.
- Close browsers and IDE indexers. Before pinning, single runs varied by up to 70%.
- Use a **new CSV / output directory** for each experiment.
- Report medians over 5 seeds, and t_ε rather than total time (§5).

## 10. Troubleshooting

| symptom | fix |
|---|---|
| `uint64_t` / `uint32_t` not declared in `Symbol.h` | configure with `-DCMAKE_CXX_FLAGS="-include cstdint"` |
| `git submodule update` asks for SSH keys | `git config --global url."https://github.com/".insteadOf git@github.com:` |
| CMake: `libs/Optimization does not contain a CMakeLists.txt` | the submodules weren't checked out. Run `git submodule update --init --recursive && git apply --directory=libs/Optimization patches/optimization_lean_tnt.patch` |
| Docker image: `Illegal instruction` | the image was built on a different CPU. Rebuild it on the host that runs it |
| `AcceleratedVarPro glue not wired; dropping it` | the build isn't from `accelerated-varpro-final` |
| Pass B gaps look different from the table | check that `--f-star` came from the Pass A run on the **same input file and convention** (§3) |
| `unknown/incomplete argument` | the flag isn't in the table in §4. `benchmark_three_way` has no `--help` |
