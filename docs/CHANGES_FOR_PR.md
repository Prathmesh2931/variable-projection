# Change log for the PR (v1 to v9)

This file lists every file we changed or added, so the PR description and the review are easy to put together.

- Repository: `~/variable-projection`, fork Prathmesh2931/variable-projection, branch `accelerated-varpro-final`.
- Upstream base: ac8f1ae.
- `libs/Optimization` is a git submodule pinned at c3e4821. v9 changes two headers inside it (see section C).

Before you commit:

- Do not commit the backup files the scripts leave next to each changed file: `*.pre_accel`, `*.pre_v2` … `*.pre_v9`, `*.pre_lean`.
  - Remove them with `find . -name '*.pre_*' -delete`, or add `*.pre_*` to `.gitignore`.
- Do not commit `results/`.

Tags used below:

- [default off] means nothing changes unless an env variable or flag is set.
- [changes default] means the default behaviour is different from upstream.

---

## A. New files in variable-projection

| File | Added in | What it is |
|---|---|---|
| `include/VarPro/AcceleratedVarPro.h` | v1, replaced v2 | Public entry `solveAcceleratedVarPro`, options, `lastAcceleratedVarProStats()` |
| `src/AcceleratedVarPro.cpp` | v1, replaced v2 | Adapter: VarPro::Problem → edges + Y0 → bridge → result in the Implicit layout |
| `src/accelerated_varpro/AcceleratedVarProBridge.h/.cpp` | v1; bridge .cpp replaced in v2, v3, v4, v5, v6; v9 adds setup timers | RTR options from env (`ACCEL_VARPRO_*`), certificate, saddle escape, trace and profile output |
| `src/accelerated_varpro/PrototypeGlue.h/.cpp` | v1 skeleton, wired by you (2026-12-11); v4 adds `ACCEL_VARPRO_CHOLMOD_LNZ` | Builds the prototype's reduced problem and preconditioner from SE3Input |
| `include/cora_symforce/*.hpp` + `src/accelerated_varpro/*.cpp` (vendored prototype, see the list below) | v1 | The SPARSER-VarPro SE(3) prototype, compiled into the VARPRO library |
| `include/cora_symforce/sparser_varpro_se3_state.hpp` | added by you to the vendoring | Header the prototype needs |
| `benchmarks/benchmark_three_way.cpp` | v2; edited v4, v7bench, v8, v9 | Fair TNT / CpuRTR / Accel benchmark with the same x0, referee cost and t@eps |
| `benchmarks/accel_micro_common.hpp` | v7bench | Timing helpers + Problem → SE3Input for the micro benchmarks |

The vendored prototype files are these, each with a `.hpp` and a `.cpp`:

- `sparser_varpro_se3_coefficients`
- `sparser_varpro_se3_graph`
- `sparser_varpro_se3_translation`
- `sparser_varpro_se3_reduced`
- `sparser_varpro_se3_g2o_dataset`
- `sparser_varpro_se3_manifold`
- `sparser_varpro_ptcg`
- `sparser_varpro_se3_rtr`
- `sparser_varpro_se3_preconditioner`
- `sparser_varpro_se3_certificate`

They are patched by v3, v4, v5 and v9 (see section D). The same patches go to the prototype repo `~/cora_symforce_foundation/prototypes/sparser_varpro`.

## B. Modified upstream files in variable-projection

| File | Package | Change |
|---|---|---|
| `CMakeLists.txt` | v1 | Vendored sources into VARPRO, CHOLMOD/METIS lookup, `CORA_HAS_CHOLMOD=1`, adapter sources |
| `benchmarks/CMakeLists.txt` | v2 | `add_varpro_bench(benchmark_three_way ...)` |
| `include/VarPro/Types.h` | v1 | `Formulation::AcceleratedVarPro`; `isMarginalized()` includes it |
| `src/Solver.cpp` | v1 | `solveProblem()` sends AcceleratedVarPro to the adapter |
| | v8 | [default off] `SolverProfile` timers (`VARPRO_PROFILE`), `VARPRO_TNT_*` settings knobs, `VARPRO_TNT_PRECON=none\|jacobi` |
| | v9 | [default off] `VARPRO_TNT_LEAN` (P(g) reuse, H·h reuse, Q·Y reuse, row-block HVP, eigen retraction, cheap metric); `VARPRO_TNT_PRECON=chol32\|chol64` (`DirectCholPrecon` class) |
| `include/VarPro/Solver.h` | v8 | `SolverProfile`, `lastSolverProfile()` |
| | v9 | `lastPreconditionerBuildSeconds()` |
| `src/Problem.cpp` | v1 | `dataMatrixProduct()` treats AcceleratedVarPro like Implicit |
| | by you | Removed the duplicate-edge throw (needed for cubicle/rim) |
| | v8 | **Bug fix**: BlockCholesky with the pinned last translation; block sizes summed to 4N for a 4N−1 matrix |
| | v9 | New methods `canUseLeanKernels`, `leanObjective`, `leanHessianVectorProduct`, `leanRetract`; nothing calls them unless `VARPRO_TNT_LEAN` is set |
| `include/VarPro/Problem.h` | v9 | Declarations of those 4 methods |
| `src/PyfgTextParser.cpp` | v2 | **Bug fix** [changes default]: `fromQuat()` normalizes the quaternion (R_ij was not orthogonal). This changes upstream's costs at about 1e-6 |
| `benchmarks/benchmark_solver.cpp` | v1 | `--dataset` accepts .g2o, `--solvers`, `--csv`, `--accel-no-cert`, same x0 for all solvers |
| `benchmarks/benchmark_schur.cpp` | v7bench | Upstream output unchanged, plus `--accel` kernels |
| `benchmarks/benchmark_precompute.cpp` | v7bench | Upstream output unchanged, plus `--accel` |
| `examples/cpp/optimizer_diagnostics.cpp` | v1 | Switch case for the new formulation |

## C. libs/Optimization submodule (v9 only)

| File | Change |
|---|---|
| `include/Optimization/LinearAlgebra/IterativeSolvers.h` | `STPCG(...)` takes a new last argument `Vector *Hs_out = nullptr`. When it is given, STPCG returns H·s, built from the H·p_k it already computed. Existing callers are unchanged. |
| `include/Optimization/Riemannian/TNT.h` | `TNTParams::reuse_cg_hessian_products` (default false). When it is true, the model decrease uses that H·h instead of one more `Hess(x,h)` call. |

For the PR there are two options:

1. Put these two files in a separate PR to the Optimization repo (david-m-rosen/Optimization) and bump the submodule.
2. Keep a patched copy.

Without them, `VARPRO_TNT_LEAN=hs` cannot work. The other lean parts do not need them.

## D. Prototype files (prototype repo and the vendored copy, both the same)

| File | Package | Change |
|---|---|---|
| `sparser_varpro_se3_rtr.hpp/.cpp` | v3 | Shrink the radius from min(radius, ‖step‖). Two new stops, off by default: precision floor and relative decrease. |
| | v4 | Radius bookkeeping in the norm pTCG used |
| | v5 | An empty `fixed_rotation_poses` list is allowed (no gauge) |
| `sparser_varpro_se3_reduced.cpp` | v3 | Row-grouped normal operator writes straight into the output |
| | v9 | Setup timers (`ACCEL_VARPRO_PROFILE=1`) |
| `sparser_varpro_ptcg.cpp` | v4 (replaced) | H·s accumulated in CG (no extra HVP); `ACCEL_VARPRO_PTCG_MNORM` |
| | v5 | `ACCEL_VARPRO_PTCG_LOG` |
| `sparser_varpro_se3_certificate.hpp/.cpp` | v4 | `min_eigenvector` for the saddle escape |
| `sparser_varpro_se3_preconditioner.cpp` | v4 | Backend diagnostics |
| | v9 | Setup timers; [changes default] `ACCEL_VARPRO_SETUP_FAST=1`: no extra symmetrize, one CHOLMOD analyze with CHOLMOD's own ordering choice; [default off] `ACCEL_VARPRO_PRECOND_FLOAT=1` single-precision factor and solves |

## E. Outside variable-projection

| File | Package | Change |
|---|---|---|
| `~/SESync/C++/examples/sesync_bench.cpp` + an appended CMake snippet | v8 | SE-Sync runner from the same x0 and with the same stops |

## F. Scripts (in /mnt/project-files; scripts/accel/ in the fork if you want them in the PR)

| Package | Scripts |
|---|---|
| v1 | 01_vendor_and_cmake.py, 02_add_formulation_and_adapter.py, 03_patch_benchmark.py |
| v2 | 05_install_v2.py, 06 knob sweep, 07 headline run |
| v3 | 08_patch_prototype_rtr.py, 09_install_bridge_v3.py, 10 diagnostics |
| v4 | 11_patch_v4_prototype.py, 12_install_v4.py, 13 diagnostics |
| v5 | 14_apply_v5.py, 15_ptcg_spectrum.py, 16 diagnostics |
| v6 | 17_apply_v6.py, 18_final_sweep.sh |
| report | 19–24 (datasets, SE(2) lift, sweep, plots, tables) |
| v7bench | 25_apply_v7bench.py, 26_check_results_json.py, 27 run, 28_summarize_micro.py |
| v8 | 29_apply_ablation.py, 30_build_sesync_bench.sh, 31_run_ablation.sh, 32_summarize_ablation.py (v9: fixed reading of solver names with a comma) |
| v9 | 33_apply_lean_tnt.py, 34_patch_accel_setup.py, 35_run_v9.sh, 36_summarize_v9.py, 37_make_nick_report.py |

The repro set for Nick (README, Dockerfile, `scripts/accel/`) is in `accelerated_varpro_repro_readme/`.

## G. Suggested PR split

1. **Bug fixes upstream would want on their own:**
   - quaternion normalization;
   - the BlockCholesky size with the pinned translation;
   - the duplicate-edge throw (if they agree);
   - Jacobi with Implicit. This one is not fixed upstream yet. Our `VARPRO_TNT_PRECON=jacobi` works around it.
2. **TNT speed-ups:** lean TNT (Problem/Solver) plus the Optimization submodule change, all default off.
3. **AcceleratedVarPro formulation:** the vendored prototype, adapter, bridge and glue.
4. **Benchmarks:** three_way, the micro benchmarks and the SE-Sync runner.

## H. 2026-12-16 follow-up (reproducibility)
- `35_run_v9.sh`: new `forms` block (F_explicit, F_explvarpro), off by default. Use `BLOCKS="main profile forms"`.
- `37_make_nick_report.py`: `--v8` is now optional and defaults to the `--v9` folder.
- New `optimization_lean_tnt.patch`: the libs/Optimization change (IterativeSolvers.h + TNT.h, 32+/4-) as a patch against c3e4821. Commit it as `patches/optimization_lean_tnt.patch`.
- New `README_repo_corrected.md`: repo README for branch `lean-tnt-v9`.
- Technical doc: `../accelerated_varpro_techdoc/accelerated_varpro_changes.{tex,pdf}`. Suggested repo path: `docs/`.
