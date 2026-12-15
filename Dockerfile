# SPARSER + AcceleratedVarPro, CPU build.
# Build ON THE MACHINE THAT RUNS THE TIMINGS (the project compiles with -march=native).
#   git submodule update --init --recursive     # on the host first (.gitmodules uses SSH)
#   docker build -t sparser-accel:latest .
# Default entrypoint is benchmark_three_way; for the scripts use --entrypoint bash.
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake git pkg-config ca-certificates \
    libeigen3-dev libsuitesparse-dev libmetis-dev libopenblas-dev \
    python3 curl util-linux \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/variable-projection
COPY . .
RUN git config --global --add safe.directory /workspace/variable-projection

RUN test -f libs/Optimization/CMakeLists.txt && test -f libs/Preconditioners/CMakeLists.txt \
    || (echo "libs/ submodules missing: run 'git submodule update --init --recursive' on the host" && exit 1)

RUN git apply --directory=libs/Optimization patches/optimization_lean_tnt.patch && cmake -S . -B build \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CXX_FLAGS="-include cstdint" && \
    cmake --build build -j"$(nproc)" \
      --target benchmark_three_way benchmark_schur benchmark_precompute

# Frozen v6 solver defaults (Pass B values). Pass A overrides:
#   -e ACCEL_VARPRO_REL_DECREASE_TOL=0 -e ACCEL_VARPRO_CERTIFY=1
ENV OPENBLAS_NUM_THREADS=4 \
    ACCEL_VARPRO_GAUGE=0 \
    ACCEL_VARPRO_PTCG_MNORM=0 \
    ACCEL_VARPRO_PTCG_MAX_ITERS=300 \
    ACCEL_VARPRO_PTCG_REL_TOL=0 \
    ACCEL_VARPRO_CHOLMOD_LNZ=0 \
    ACCEL_VARPRO_GRAD_TOL=1e-6 \
    ACCEL_VARPRO_REL_DECREASE_TOL=1e-6 \
    ACCEL_VARPRO_SADDLE_ESCAPES=2 \
    ACCEL_VARPRO_FORCING_MAX=0.35 \
    ACCEL_VARPRO_PRECISION_FLOOR=100

# Paths used by scripts/accel/*.sh (mount datasets at /data, results at /out)
ENV DATA_DIR=/data OUT=/out SKIP_BUILD=1

ENTRYPOINT ["./build/bin/benchmark_three_way"]
