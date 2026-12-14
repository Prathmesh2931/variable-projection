# SPARSER + AcceleratedVarPro (`Formulation::AcceleratedVarPro`)

This fork extends `UMich-RobotExploration/variable-projection` (SPARSER) with **`Formulation::AcceleratedVarPro`**, an optimized CPU solver and self-certifying benchmark suite for certifiable $\mathrm{SE}(3)$ pose-graph optimization (PGO). The original upstream README is preserved at `README.upstream.md`.

## Key Additions

- **Row-major $3N \times p$ block solver (`Formulation::AcceleratedVarPro`):** Solves the same translation-reduced Schur problem $Q_s V = Q_{RR}V - \hat{B}L^{-\top}L^{-1}\hat{B}^\top V$ and zero-padded $(Q+\mu I)^{-1}_{RR}$ preconditioning construction as SPARSER's CPU `TNT(Implicit)` path, using contiguous $3N \times 5$ row-major storage, multi-RHS CHOLMOD + METIS triangular solves, and Gershgorin regularization ($\mu = \|\bar{M}\|_\infty / (0.9(\kappa_{\max}-1))$, $<0.1\,\text{ms}$).
- **RTR + pTCG fixes:** Unpinned rotation gauge (`ACCEL_VARPRO_GAUGE=0`), raised pTCG cap (`100 -> 300`) with DES forcing $\eta_k = \min(0.35, \sqrt{\|g_k\|})$, cancellation-free quadratic reduction, and precision-floor stop ($100\,\epsilon_{\text{mach}}\max(1,|f|)$).
- **Numerical dual certificate & saddle escape:** $Y$-deflated block LOBPCG on $S(Y) = Q_s - \Lambda(Y) \succeq 0$ (`SO3_OPT` / `SDP_LB`) plus rank-deficient saddle escape ($\dot{Y} = vw^\top$, $Yw = 0$).
- **Fair benchmark (`benchmark_three_way`):** Normalizes `.g2o` quaternions (`q.normalize()`), starts all solvers (`TNT(Implicit)`, `CpuRTR`, `AccelVarPro`) from the exact same $x_0$, scores with one residual-form referee objective, and records time-to-accuracy $t_\varepsilon$.

## Clone & Build (Release Mode)

Always compile on the target machine (`-O3 -march=native` in CMake `Release` mode):

    git clone git@github.com:Prathmesh2931/variable-projection.git
    cd variable-projection
    git switch accelerated-varpro-final
    git submodule update --init --recursive
    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS="-include cstdint"
    cmake --build build -j"$(nproc)" --target benchmark_three_way benchmark_schur benchmark_precompute

Dependencies: C++17 (GCC 11–14 / Clang), CMake >= 3.16, Eigen 3.4.0, SuiteSparse (CHOLMOD + METIS), OpenBLAS.

## Reproducing CSV Benchmarks

    # Pass A: certified reference f* -> reference_certificate.csv
    OPENBLAS_NUM_THREADS=4 ACCEL_VARPRO_GRAD_TOL=1e-6 ACCEL_VARPRO_REL_DECREASE_TOL=0 \
      ./build/bin/benchmark_three_way --dataset /path/to/sphere2500.g2o \
      --init odom --seeds 1 --rank 5 --solvers accel --csv reference_certificate.csv

    # Pass B: 5-seed matched-stop timing -> timing.csv
    OPENBLAS_NUM_THREADS=4 ACCEL_VARPRO_GRAD_TOL=1e-6 ACCEL_VARPRO_REL_DECREASE_TOL=1e-6 \
      ./build/bin/benchmark_three_way --dataset /path/to/sphere2500.g2o \
      --init random --seeds 5 --rank 5 --solvers tnt,cpurtr,accel --accel-no-cert --csv timing.csv

## Frozen Runtime Defaults (`ACCEL_VARPRO_*`)

- `ACCEL_VARPRO_GAUGE=0` (no pose-0 rotation pin)
- `ACCEL_VARPRO_PTCG_MNORM=0` (Euclidean TR norm)
- `ACCEL_VARPRO_PTCG_MAX_ITERS=300`, `ACCEL_VARPRO_PTCG_REL_TOL=0`
- `ACCEL_VARPRO_CHOLMOD_LNZ=0` (force CHOLMOD + METIS)
- `ACCEL_VARPRO_GRAD_TOL=1e-6`, `ACCEL_VARPRO_REL_DECREASE_TOL=1e-6`
- `ACCEL_VARPRO_SADDLE_ESCAPES=2`, `ACCEL_VARPRO_FORCING_MAX=0.35`, `ACCEL_VARPRO_PRECISION_FLOOR=100`

## Installing Dependencies on Ubuntu (22.04 / 24.04)

    sudo apt-get update && sudo apt-get install -y \
      build-essential cmake git pkg-config \
      libeigen3-dev libsuitesparse-dev libmetis-dev libopenblas-dev

## Reproducing via Docker (Linux Host)

Build the image **on the target host** so `-march=native` compiles for your CPU (avoid Docker Desktop on macOS/Windows for timing runs):

    docker build -t sparser-accel:latest .
    mkdir -p results/docker_run

    # Quick check using built-in dataset:
    docker run --rm -v /path/to/datasets:/data:ro -v "$(pwd)/results/docker_run:/out" \
      sparser-accel:latest --dataset  \
      --init random --seeds 1 --rank 5 --solvers tnt,cpurtr,accel --accel-no-cert \
      --csv /out/smoke_timing.csv

    # Pass A: certified reference f* -> reference_certificate.csv
    docker run --rm -e ACCEL_VARPRO_REL_DECREASE_TOL=0 \
      -v /path/to/datasets:/data:ro -v /path/to/datasets:/data:ro -v "$(pwd)/results/docker_run:/out" \
      sparser-accel:latest --dataset /data/sphere2500.g2o \
      --init odom --seeds 1 --rank 5 --solvers accel \
      --csv /out/reference_certificate.csv

    # Pass B: 5-seed matched-stop timing -> timing.csv (add --cpuset-cpus="0,2,4,6" on hybrid Intel CPUs)
    docker run --rm \
      -v /path/to/datasets:/data:ro -v /path/to/datasets:/data:ro -v "$(pwd)/results/docker_run:/out" \
      sparser-accel:latest --dataset /data/sphere2500.g2o \
      --init random --seeds 5 --rank 5 --solvers tnt,cpurtr,accel --accel-no-cert \
      --csv /out/timing.csv
