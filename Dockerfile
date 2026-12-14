FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake git pkg-config ca-certificates \
    libeigen3-dev libsuitesparse-dev libmetis-dev libopenblas-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/variable-projection
COPY . .

RUN cmake -S . -B build \
      -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CXX_FLAGS="-include cstdint" && \
    cmake --build build -j"$(nproc)" \
      --target benchmark_three_way benchmark_schur benchmark_precompute

# Frozen v6 solver defaults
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

ENTRYPOINT ["./build/bin/benchmark_three_way"]
