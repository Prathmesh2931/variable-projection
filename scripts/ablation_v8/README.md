# v8: RTR/tCG solver ablation on SE(3) PGO

This package answers one question: **where does solver time go, and what makes one RTR/tCG solver faster than
another?** Every solver starts from the same random x0 per seed and uses the same stopping rule (gradient 1e-6,
relative decrease 1e-6). The rank is 5 and the certificate is off. The headline metric is t@1e-6: time with setup
included until the gap to the certified f* is ≤ 1e-6. Every number is a median over 5 seeds.

## What each block answers

| Block | Runs | Question |
|---|---|---|
| `forms` | TNT with Explicit, ExplicitVarPro, Implicit (the paper's method), and Dense (parking, sphere and torus only) | How much does applying Q_s matrix-free (the paper's contribution) buy, inside one solver? |
| `precond` | TNT Implicit with none → Jacobi diag(Q_RR)⁻¹ → block Q_RR⁻¹ (no rotation–translation coupling) → regularized Cholesky (Schur complement of Q+μI) | How much of the inverse Hessian does the preconditioner need to capture? (Nick's point) |
| `ladder` | TNT K0 default (Δ0 5, tCG cap 80, κ 0.1, θ 0.8) → K1 Δ0 1 → K2 cap 300 → K3 κ 0.35, θ 0.5 (= Accel's settings). Accel A0 (frozen v6), and A1 = Accel with TNT's settings (radius 5, cap 80, forcing 0.1, M-norm) | Is the TNT→Accel speedup the settings or the implementation? Speedup = K0/K3 (settings) × K3/A0 (implementation). |
| `sesync` | SE-Sync (Simplified formulation, regularized Cholesky, its own tCG settings) from the same x0 | External reference with the same mathematics (translations eliminated, same TNT library) |
| `profile` | 1 seed with kernel timers on: TNT K0, TNT K3, Accel | Time split per solve: setup, Hessian-vector products, preconditioner, gradient/cost/retraction, other, and cost per call |

CpuRTR is left out because it is the same algorithm as TNT, and the certificate and saddle escape are off.

## Steps (on your machine)

```bash
cd ~/Downloads/accelerated_varpro_ablation_v8          # wherever you unpacked it
python3 29_apply_ablation.py --check                  # anchors only
python3 29_apply_ablation.py                          # backups: <file>.pre_v8
cmake --build ~/variable-projection/build -j --target VARPRO benchmark_three_way

SESYNC=~/SESync bash 30_build_sesync_bench.sh         # builds sesync_bench in ~/SESync/C++/build
                                                      # (if submodules are empty: git -C ~/SESync submodule update --init C++/Optimization C++/Preconditioners)

QUICK=1 bash 31_run_ablation.sh                       # ~5 min smoke test: 1 seed, sphere/torus/cubicle
SEEDS=5 bash 31_run_ablation.sh 2>&1 | tee ablation.log   # full run: about 1.5-3 h, machine idle, performance governor
```

The output goes to `~/variable-projection/results/ablation_<stamp>/`:
- one CSV per configuration
- `logs/`
- `summary.md`
- `ablation_tables.tex`
- `ablation_report.tex/.pdf`, the 2-page report: 4 tables and a headline sentence

To regenerate the tables, run `python3 32_summarize_ablation.py <dir>`.

### Useful variables

- `BLOCKS="ladder profile"` runs only some blocks.
- `DATASETS=...` and `INITS="random odom"` change the datasets and initializations.
- `FSTAR_CSV=results/final_20261212_041718/reference_certificate.csv` reads f* from the v6 Pass A results. Without it, the Pass A values are built in.
- `VARPRO_MAX_COMPUTATION_TIME=120` (the default) caps each TNT solve. A configuration that runs into the cap shows as n.r.

## What the patch changes

With no new flag or environment variable set, the default TNT run is unchanged.

- **`src/Solver.cpp` and `include/VarPro/Solver.h`:**
  - environment overrides `VARPRO_TNT_DELTA0`, `_MAX_TPCG`, `_KAPPA`, `_THETA`, `_ETA1`, `_ETA2`, `_ALPHA1` and `_ALPHA2`;
  - `VARPRO_TNT_PRECON=none|jacobi`;
  - `VARPRO_PROFILE=1`, which times and counts objective, gradient, HVP, preconditioner, retraction and the separable update. The results are read with `VarPro::lastSolverProfile()`.
- **`src/Problem.cpp`:** fixes an upstream bug. BlockCholesky combined with the pinned last translation threw an exception, because the block sizes summed to 4N for a 4N−1 matrix.
- **`benchmarks/benchmark_three_way.cpp`:**
  - new `--solvers` values `tnt-explicit` and `tnt-dense`;
  - `--precond regchol|block|jacobi|none`;
  - `--profile`, which prints `PROFILE` lines;
  - `--save-x0 DIR`, which saves the starting points for SE-Sync.

Upstream Jacobi cannot be used with the Implicit formulation, because its diagonal has size 4N while the variable has size 3N. The patch therefore applies Jacobi inside Solver.cpp, using diag(Q) restricted to the solver's own variable block.

## Tested here (mock tree, not your machine)

- **Build:** the patch builds against upstream ac8f1ae plus the v1–v7bench integration. It is idempotent.
- **Configurations:** all 4 formulations × 4 preconditioners ran on smallGrid3D, and the settings ladder ran on sphere2500 and torus3D. Every configuration reached the optimum.
- **SE-Sync starting point:** SE-Sync's f(Y0) equals the benchmark's referee f(x0) to 1e-10 relative, so poses and layout line up.
- **End to end:** `QUICK=1` on sphere2500 and torus3D ran apply, build, sweep, summary and the 2-page PDF.
- **Accel is not real here.** The mock has no prototype, so Accel appears as n.r. Your machine gives the real Accel rows.
- **Early signal (this container, 1 seed, needs your run to confirm):**
  - On sphere2500 and torus3D, Accel's settings make TNT only 0.97–1.10× faster.
  - TNT's solve time is spent roughly 45% in the preconditioner, 30% in HVPs and 20% in gradient, cost and retraction.
  - The dense Schur formulation is 20–50× slower than Implicit.
  - SE-Sync, with its own tCG settings, is slower than TNT from the same x0 on sphere2500.
- **SE-Sync's final cost** is about 8e-8 (relative) below our f* on sphere2500. This is below every target. The likely cause is small differences in how each code reads the measurement rotations and weights. This is a hypothesis.
