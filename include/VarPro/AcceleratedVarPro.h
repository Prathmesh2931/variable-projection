/**
 * @file AcceleratedVarPro.h
 * @brief Formulation::AcceleratedVarPro: adapter that solves a VarPro::Problem
 * (pure SE(3) pose-graph) with the vendored SPARSER-VarPro SE(3) solver:
 *
 *   - exact translation elimination  Q_red = Q_rot - B L_t^{-1} B^T  (t_0 = 0)
 *   - RTR on St(3, p)^N with the exact 4N x 4N Kronecker preconditioner
 *     (CHOLMOD AMD probe -> METIS supernodal switch) and Eisenstat-Walker pTCG
 *   - Y-deflated preconditioned LOBPCG dual certificate on the reduced operator
 *   - translation recovery t* = -L_t^{-1} B^T vec(Y*)
 *
 * The returned ProblemResult has exactly the layout of Formulation::Implicit:
 * result.x is the reduced (3N x p) rotation block and result.f is evaluated by
 * VarPro's own objective, so it is directly comparable with TNT (Implicit).
 */
#pragma once

#include <VarPro/Problem.h>
#include <VarPro/Types.h>

#include <Optimization/Riemannian/TNT.h>

#include <string>

namespace VarPro
{

  struct AcceleratedVarProOptions
  {
    /** RTR stopping tolerance on the Riemannian gradient norm. Default matches
     * params.gradient_tolerance used for TNT in Solver.cpp. Env:
     * ACCEL_VARPRO_GRAD_TOL. */
    double gradient_tolerance = 1e-6;

    /** Outer iteration cap. Default matches TNT (500). Env: reuses
     * VARPRO_MAX_ITERATIONS (<= 0 means effectively unbounded). */
    int max_iterations = 500;

    /** Run the Y-deflated LOBPCG dual certificate. Env: ACCEL_VARPRO_CERTIFY=0/1 */
    bool run_certificate = true;

    /** LOBPCG block size (3, 4 or 5). Env: ACCEL_VARPRO_CERT_BLOCK */
    int certificate_block_size = 4;

    /** Recover translations after the solve. Env: ACCEL_VARPRO_TRANSLATIONS=0/1 */
    bool recover_translations = true;

    /** Evaluate VarPro's own (Schur-form) objective on the result. Needs
     * updateProblemData() to have been called. Env: ACCEL_VARPRO_EVAL=0/1 */
    bool evaluate_varpro_cost = true;

    static AcceleratedVarProOptions fromEnvironment();
  };

  struct AcceleratedVarProStats
  {
    std::string backend;    // preconditioner backend reported by the prototype
    std::string rtr_status; // RTR termination status string

    double extract_ms = 0.0;     // VarPro::Problem -> SE(3) edge list + x0 gauge fix
    double setup_ms = 0.0;       // reduced problem + 4N x 4N Kronecker factorization
    double rtr_ms = 0.0;         // RTR + pTCG loop
    double certificate_ms = 0.0; // dual certificate (0 if disabled)
    double recovery_ms = 0.0;    // translation recovery (0 if disabled)
    double evaluate_ms = 0.0;    // VarPro::Problem::evaluateObjective on the result
    double total_ms = 0.0;

    int outer_iterations = 0;
    int total_ptcg_iterations = 0;
    bool converged = false;
    double gradient_norm = 0.0;

    double internal_cost = 0.0; // prototype's f_red at the solution (Schur form)
    double varpro_cost = 0.0;   // VarPro's 0.5 tr(Y^T Q_sc Y) (Schur form; NaN if skipped)
    /** Same objective evaluated as a sum of squared residuals at (Y, t*) with the
     * prototype's recovered translations: no cancellation, so this is the
     * numerically reliable value (NaN if translations were not recovered). */
    double residual_cost = 0.0;

    double preconditioner_regularization = 0.0;     // mu actually used by RTR
    double preconditioner_condition_bound = 0.0;
    double final_radius = 0.0;
    int accepted_steps = 0;
    int rejected_steps = 0;
    int negative_curvature_steps = 0;

    bool certificate_ran = false;
    double lambda_min = 0.0;
    double relative_lambda_min = 0.0;
    double relative_rounding_gap = 0.0;
    int numerical_rank = 0;
    int lobpcg_iterations = 0;
    bool certified_sdp_optimal = false;
    bool certified_so3_optimal = false;

    /** N x p lifted translations (row i = pose index i), gauge t_0 = 0.
     * Empty if recover_translations is false. */
    Matrix translations;
  };

  using AcceleratedVarProResult = Optimization::Riemannian::TNTResult<Matrix, Scalar>;

  /** Options are read from the environment (see AcceleratedVarProOptions). */
  AcceleratedVarProResult solveAcceleratedVarPro(Problem &problem, const Matrix &x0,
                                                 bool verbose = false);

  AcceleratedVarProResult solveAcceleratedVarPro(Problem &problem, const Matrix &x0,
                                                 const AcceleratedVarProOptions &options,
                                                 bool verbose);

  /** Diagnostics from the most recent solveAcceleratedVarPro call (this thread). */
  const AcceleratedVarProStats &lastAcceleratedVarProStats();

  /** False until src/accelerated_varpro/PrototypeGlue.cpp is wired to the
   * prototype's builder APIs. The benchmark uses this to skip cleanly. */
  bool acceleratedVarProAvailable();

} // namespace VarPro
