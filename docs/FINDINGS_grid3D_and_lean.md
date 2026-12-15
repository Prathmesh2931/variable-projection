# Why grid3D is slow, and what v9 does about it

All numbers here come from the container (Ubuntu 24.04, CHOLMOD 5.2, OpenBLAS). Unless a section says otherwise, runs use 1 BLAS thread, are pinned to one core, and use 1 seed with random init.

The Accel numbers come from the patched prototype preconditioner code, extracted and compiled on its own on matrices built from the g2o files. The full Accel solver cannot be built here. Your machine will give different absolute times, so only the ratios should carry over.

Tags: [MEAS] measured here; [CODE] read in the source; [HYP] not tested yet.

## 1. The cause: Cholesky fill on a 3D lattice

grid3D is a 20×20×20 lattice. A 3D lattice graph has no small separators, so the Cholesky factor of the 4N×4N preconditioner matrix fills in badly. [MEAS]

| dataset | nnz(M̄) | nnz(L), AMD | nnz(L), METIS | L/M̄ | factorize (1 thr) | solve, 5 rhs |
|---|---|---|---|---|---|---|
| grid3D | 0.71M | 15.0M | 10.5M | 15× | 329 ms | 23.7 ms |
| rim | 0.74M | 3.0M | 2.8M | 4× | 52 ms | 8.4 ms |
| cubicle | 0.42M | 1.45M | 1.53M | 3.5× | 32 ms | 4.8 ms |
| torus3D | 0.32M | 1.39M | 1.33M | 4× | 30 ms | 4.1 ms |
| sphere2500 | 0.17M | 0.66M | 0.68M | 4× | 12 ms | 1.7 ms |

- On grid3D one preconditioner solve costs about 2.5 HVPs. The factorization is the largest single setup item.
- TNT and Accel both factor the same matrix, so both pay this cost. That is why Accel was only 1.06× faster than TNT on grid3D: most of the time is in work that is the same for both, so implementation tricks cannot show. [MEAS + CODE]
- Of Accel's grid3D t@1e-6 on your machine, 43% was setup and 35% was preconditioner solves (v8 profile).

## 2. Accel setup waste (prototype `sparser_varpro_se3_preconditioner.cpp`)

Per-phase times on grid3D, 1 thread [MEAS]:

| step | ms | needed? |
|---|---|---|
| Qc = AcᵀAc (full 9N×9N Kronecker) | 36 | only for non-row-grouped paths and the Kronecker check |
| B = AcᵀC | 6 | same |
| Qc_bar/B_bar extraction + `coeff()` check | 11 | check only |
| A_bar extraction | 5 | yes |
| M̄ = ĀᵀĀ | 13 | yes |
| (M̄ + M̄ᵀ)/2 | 9 | **no**: CHOLMOD only reads the upper triangle |
| CHOLMOD analyze, AMD | 29 | **no** when CHOLMOD is forced (our runs use `ACCEL_VARPRO_CHOLMOD_LNZ=0`) |
| CHOLMOD analyze, METIS | 162 | yes on grid3D, **no** on the other five |
| CHOLMOD factorize | 329 | yes (float halves it, see section 3) |

- The old code always ran a second analyze with METIS. On rim, cubicle, torus, sphere and parking, AMD gives the same or less fill, and on parking AMD also picks a faster simplicial factor.
- CHOLMOD's own default choice (`nmethods = 0`, one analyze call) picks METIS only on grid3D. [MEAS]

Preconditioner build and per-solve time after patch 34 (`ACCEL_VARPRO_SETUP_FAST=1`, now the default) [MEAS]:

| dataset | build old → new | + float | solve old → new | + float |
|---|---|---|---|---|
| grid3D | 602 → 558 ms | 386 ms | 23.8 → 23.7 ms | 13.9 ms |
| rim | 299 → 128 ms | 105 ms | 9.3 → 9.6 ms | 6.1 ms |
| cubicle | 150 → 62 ms | 50 ms | 5.1 → 4.8 ms | 3.6 ms |
| torus3D | 110 → 51 ms | 39 ms | 4.8 → 4.5 ms | 3.3 ms |
| sphere2500 | 51 → 22 ms | 16 ms | 2.3 → 1.8 ms | 1.4 ms |
| parking-garage | 29 → 16 ms | 13 ms | 0.98 → 0.63 ms | 0.43 ms |

Your parking runs do about 10k inner iterations. At 0.35 ms saved per solve, that could save roughly 3.5 s [HYP until you run it].

The rest of Accel's 0.91 s grid3D setup on your machine is graph assembly and the translation factorization. Those live in prototype files I don't have. The new `[setup:bridge]` and `[setup:reduced]` lines will show their share.

## 3. Float (single precision) preconditioner

A preconditioner only needs a few correct digits, so factoring it in float halves memory traffic. The matrix is the same; only the arithmetic is single precision.

- On grid3D: factorize 329 → 175 ms, solve 23.7 → 13.5 ms, and ‖M̄x − b‖/‖b‖ = 1.7e-6. [MEAS]
- Tested inside TNT (`--precond chol32` against `chol64`, with the same μ from LOBPCG as upstream RegChol):

| dataset | chol64 outer/inner | chol32 outer/inner | final cost |
|---|---|---|---|
| sphere2500 | 24/84 | 24/82 | same to 5e-12 |
| torus3D | 17/15 | 17/15 | same to 2e-13 |
| grid3D | 17/29 | 17/29 | same to 2e-12 |
| parking-garage | 288/10156 | 319/11943 | both stop at relative_decrease |

  Float does not cost iterations except on parking, where it costs 10–15% more. Parking is the near-null-space case.
- Accel uses max_cond 1e8, a 100× smaller μ than TNT's 1e6. The float error grows with the condition number: on grid3D the float solve differs from the double one by 2.5e-4 relative. If Accel needs more inner iterations with float, try `ACCEL_VARPRO_MAX_COND=1e6` [HYP].

### Side finding: μ matters a lot on parking-garage [MEAS, TNT]

- With μ from the Gershgorin bound, which is 1.2–1.4× larger than the LOBPCG estimate, parking needed 16,963 inner iterations instead of 10,156.
- With a 10× smaller μ (max_cond 1e7), chol32 TNT needed 186 outer / 4,247 inner and took 8.4 s instead of 22 s.
- This is the λ_max(PH) ≈ 1/μ question from v5. It is worth one sweep of `VARPRO_REG_CHOLESKY_MAX_COND` ∈ {1e6, 1e7, 1e8} for TNT and `ACCEL_VARPRO_MAX_COND` for Accel.

## 4. Lean TNT: what the redundant work costs [MEAS]

Default TNT against `VARPRO_TNT_LEAN=1`. The trajectory is identical: same outer and inner counts and the same final cost to all printed digits.

| dataset | solve default → lean | HVP calls | P calls |
|---|---|---|---|
| sphere2500 | 0.617 → 0.476 s (1.30×) | 128 → 104 | 129 → 105 |
| torus3D | 0.646 → 0.421 s (1.53×) | 45 → 28 | 49 → 32 |
| grid3D | 2.66 → 1.75 s (1.52×) | 59 → 42 | 63 → 46 |

- The cut is exactly 1 HVP + 1 P per outer iteration. The counts now follow HVP = inner + truncated and P = inner + outer, which is what Accel does.
- The retraction got 2× cheaper per call (eigen form instead of a JacobiSVD per pose).
- The gradient got 3–5× cheaper, because it reuses Q·Y from the cost.
- The row-block HVP alone did **not** help: transposes are not the cost, the Schur product is. Accel's cheaper HVP therefore comes from its row-grouped Schur operator, not from the projection code.

All together on grid3D (1 thread), t@1e-6:

| config | t@1e-6 | total |
|---|---|---|
| TNT default | 3.57 s | 4.01 s |
| TNT lean | 2.75 s | 3.15 s |
| TNT lean + chol64 | 2.45 s | 2.81 s |
| TNT lean + chol32 | 1.87 s | 2.17 s |

That is 1.9× on grid3D from changes that do not touch the algorithm.

## 5. What this means for the "Accel vs TNT" story

- Most of Accel's 1.5–2× over TNT(Implicit) is TNT's redundant work, which lean TNT now removes.
- The fair comparison from now on is Accel against lean TNT, both with the same preconditioner precision.
- Expect Accel's lead over lean TNT to shrink to the row-grouped HVP and setup differences [HYP until the full run].
- grid3D gains come from the preconditioner. Both solvers get them from the float factor, and Accel also gets the setup fix.

## 6. Bug found on the way (v8 results)

- The v8 precond block wrote solver names with a comma, e.g. `TNT(Implicit,block)`, so every later CSV column moved one place.
- The v8 summary therefore showed t@1e-4 as t@1e-6 for none, Jacobi and block.
- Fixed in 32_summarize_ablation.py, and the solver name now uses `+`. Re-run `python3 32_summarize_ablation.py <your ablation_20261215_223325 folder>` before using the preconditioner table. FINDINGS_full_run.md has a correction note.
