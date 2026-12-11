/**
 * @file AcceleratedVarProBridge.cpp
 * @brief reduce -> factor once -> RTR (Kronecker pTCG, Eisenstat-Walker)
 *        -> Y-deflated LOBPCG certificate -> translation recovery.
 *
 * Uses only the APIs declared in sparser_varpro_se3_rtr.hpp and
 * sparser_varpro_se3_certificate.hpp, plus the four glue calls.
 */
#include "AcceleratedVarProBridge.h"
#include "PrototypeGlue.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace VarPro::accel
{
  namespace
  {
    using Clock = std::chrono::steady_clock;
    double msSince(Clock::time_point t0)
    {
      return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    }

    int envInt(const char *name, int fallback)
    {
      const char *v = std::getenv(name);
      return (v && *v) ? std::atoi(v) : fallback;
    }

    template <typename T>
    T at(const std::vector<T> &v, size_t k)
    {
      return k < v.size() ? v[k] : T{};
    }

    /** Per-iteration RTR trace, written when ACCEL_VARPRO_TRACE=<path>. One
     * file per call; appends "_<n>" so multi-seed runs don't overwrite. */
    void writeTrace(const cora_symforce::SparserSE3RTRResult &r, double setup_ms)
    {
      const char *base = std::getenv("ACCEL_VARPRO_TRACE");
      if (!base || !*base)
        return;
      static int call = 0;
      const std::string path = std::string(base) + "_" + std::to_string(call++) + ".csv";
      std::ofstream f(path);
      if (!f)
      {
        std::cerr << "[AcceleratedVarPro] cannot write trace " << path << std::endl;
        return;
      }
      f.precision(17);
      f << "# setup_ms=" << setup_ms << " mu=" << r.preconditioner_regularization
        << " cond_bound=" << r.preconditioner_condition_number_upper_bound
        << " status=" << r.status << "\n";
      f << "k,elapsed_ms,cost,grad_norm,post_step_grad_norm,radius,actual_reduction,"
           "predicted_reduction,rho\n";
      const size_t n = std::max({r.cost_history.size(), r.gradient_norm_history.size(),
                                 r.radius_history.size(), r.acceptance_ratio_history.size()});
      for (size_t k = 0; k < n; ++k)
        f << k << ',' << at(r.iteration_elapsed_ms, k) << ',' << at(r.cost_history, k) << ','
          << at(r.gradient_norm_history, k) << ',' << at(r.post_step_gradient_norm_history, k)
          << ',' << at(r.radius_history, k) << ',' << at(r.actual_reduction_history, k) << ','
          << at(r.predicted_reduction_history, k) << ',' << at(r.acceptance_ratio_history, k)
          << '\n';
      std::cout << "[AcceleratedVarPro] trace -> " << path << std::endl;
    }
  } // namespace

  double accelEnvDouble(const char *name, double fallback)
  {
    const char *v = std::getenv(name);
    return (v && *v) ? std::atof(v) : fallback;
  }

  bool prototypeGlueWired() { return glue::isWired(); }

  BridgeOutput runAcceleratedSE3(const SE3Input &in, const BridgeOptions &opt)
  {
    if (in.rank < 3 || in.rank > 5)
      throw std::invalid_argument(
          "AcceleratedVarPro: Stiefel rank must be 3, 4 or 5 (unrolled multi-RHS "
          "solves); got " + std::to_string(in.rank));
    if (in.num_poses < 2)
      throw std::invalid_argument("AcceleratedVarPro: need at least 2 poses");
    if (in.Y0.rows() != 3 * in.num_poses || in.Y0.cols() != in.rank)
      throw std::invalid_argument("AcceleratedVarPro: Y0 must be 3N x rank");
    if (opt.certificate_block_size < 3 || opt.certificate_block_size > 5)
      throw std::invalid_argument("AcceleratedVarPro: certificate block size must be 3, 4 or 5");

    BridgeOutput out;

    // ---- setup: reduced problem + one 4N x 4N Kronecker factorization ------
    const auto t_setup = Clock::now();
    const auto reduced = glue::buildReducedProblem(in);
    glue::PreconditionerInfo pinfo;
    const auto precon = glue::buildRowGroupedPreconditioner(*reduced, in.rank, &pinfo);
    out.setup_ms = msSince(t_setup);
    out.backend = pinfo.backend;

    // ---- RTR ----------------------------------------------------------------
    // Defaults = the v14 settings you validated; every knob can be overridden
    // from the environment for sweeps (see 06_sweep_rtr_knobs.sh).
    cora_symforce::SparserSE3RTROptions rtr;
    rtr.max_iterations = opt.max_iterations;
    rtr.gradient_tolerance = opt.gradient_tolerance;
    rtr.relative_gradient_tolerance = accelEnvDouble("ACCEL_VARPRO_REL_GRAD_TOL", 0.0);
    rtr.stiefel_rank = in.rank;
    rtr.fixed_rotation_poses = {0}; // gauge Y_0 = [I_3, 0] (x0 is pre-aligned)
    rtr.initial_radius = accelEnvDouble("ACCEL_VARPRO_INITIAL_RADIUS", 1.0);
    rtr.minimum_radius = accelEnvDouble("ACCEL_VARPRO_MIN_RADIUS", rtr.minimum_radius);
    // V1.2 row-grouped spatial Kronecker operator + preconditioner
    rtr.use_regularized_cholesky_preconditioner = true;
    rtr.preconditioner_max_condition_number = accelEnvDouble("ACCEL_VARPRO_MAX_COND", 1e8);
    rtr.use_row_grouped_operator = true;
    rtr.use_row_grouped_preconditioner = true;
    rtr.preconditioner_backend_mode = cora_symforce::SparserSE3PreconditionerBackendMode::Auto;
    rtr.prebuilt_row_grouped_preconditioner = precon.get();
    // V1.3 adaptive Eisenstat-Walker forcing:  ||r_k|| <= min(c, sqrt(||g||)) ||g||
    rtr.use_adaptive_ptcg_forcing = envInt("ACCEL_VARPRO_ADAPTIVE_FORCING", 1) != 0;
    rtr.forcing_max_tolerance = accelEnvDouble("ACCEL_VARPRO_FORCING_MAX", 0.35);
    // V1.5 (needs 08_patch_prototype_rtr.py): stop once the model decrease is
    // below 100*eps*|f| (unverifiable in double); optional TNT-style
    // relative-decrease stop (TNT/CpuRTR use 1e-6).
    rtr.precision_floor_factor = accelEnvDouble("ACCEL_VARPRO_PRECISION_FLOOR", 100.0);
    rtr.relative_decrease_tolerance = accelEnvDouble("ACCEL_VARPRO_REL_DECREASE_TOL", 0.0);
    if (std::getenv("ACCEL_VARPRO_PTCG_MAX_ITERS"))
      rtr.ptcg_options.max_iterations = envInt("ACCEL_VARPRO_PTCG_MAX_ITERS", 0);
    if (std::getenv("ACCEL_VARPRO_PTCG_REL_TOL"))
      rtr.ptcg_options.relative_tolerance = accelEnvDouble("ACCEL_VARPRO_PTCG_REL_TOL", 0.0);

    const Eigen::VectorXd y0 = glue::packStiefel(in.Y0, in.num_poses, in.rank);

    // ACCEL_VARPRO_PROFILE=1: the prototype's own counters (pTCG exit reasons,
    // time in Hessian / preconditioner / translation solves).
    const bool profile = envInt("ACCEL_VARPRO_PROFILE", 0) != 0;
    cora_symforce::SparserSE3ProfileStats prof{};
    if (profile)
      cora_symforce::setActiveSparserSE3ProfileStats(&prof);

    const auto t_rtr = Clock::now();
    cora_symforce::SparserSE3RTRResult r;
    try
    {
      r = cora_symforce::optimizeSparserSE3RotationsRTR(*reduced, y0, rtr);
    }
    catch (...)
    {
      if (profile)
        cora_symforce::setActiveSparserSE3ProfileStats(nullptr);
      throw;
    }
    out.rtr_ms = msSince(t_rtr);

    if (profile)
    {
      cora_symforce::setActiveSparserSE3ProfileStats(nullptr);
      const double ms = 1e-3;
      std::cout << "[AcceleratedVarPro profile] rtr=" << out.rtr_ms << "ms outer=" << r.iterations
                << " ptcg_max_iters=" << rtr.ptcg_options.max_iterations
                << " ptcg_rel_tol_floor=" << rtr.ptcg_options.relative_tolerance << "\n"
                << "  pTCG subproblems=" << prof.ptcg_subproblems
                << " iters=" << prof.ptcg_total_iters << " exits: converged="
                << prof.ptcg_exit_converged << " max_iters=" << prof.ptcg_exit_max_iters
                << " tr_boundary=" << prof.ptcg_exit_tr_boundary
                << " neg_curv=" << prof.ptcg_exit_neg_curv << " other=" << prof.ptcg_exit_other
                << "\n"
                << "  hessian: calls=" << prof.hessian_op_calls
                << " total=" << prof.hessian_op_total_us * ms << "ms"
                << " | precond: calls=" << prof.precond_apply_calls
                << " solve=" << prof.precond_solve_us * ms << "ms proj="
                << prof.precond_proj_us * ms << "ms\n"
                << "  normal op: Qc*V=" << prof.qcv_us * ms << "ms B'V=" << prof.btv_us * ms
                << "ms L_t solves=" << prof.trans_solve_us * ms << "ms B*z=" << prof.bz_us * ms
                << "ms\n"
                << "  unaccounted (pTCG vector ops, allocation, retraction, gradient) = "
                << out.rtr_ms - (prof.hessian_op_total_us + prof.precond_solve_us +
                                 prof.precond_proj_us) * ms
                << "ms" << std::endl;
    }

    out.Y = glue::unpackStiefel(r.rotations, in.num_poses, in.rank);
    out.iterations = r.iterations;
    out.total_ptcg_iterations = r.total_ptcg_iterations;
    out.converged = r.converged;
    out.rtr_status = r.status;
    out.final_cost = r.final_cost;
    out.gradient_norm = r.gradient_norm;
    out.cost_history = r.cost_history;
    out.gradient_norm_history = r.gradient_norm_history;
    out.iteration_elapsed_ms = r.iteration_elapsed_ms;
    out.preconditioner_regularization = r.preconditioner_regularization;
    out.preconditioner_condition_bound = r.preconditioner_condition_number_upper_bound;
    out.final_radius = r.final_radius;
    out.accepted_steps = r.accepted_steps;
    out.rejected_steps = r.rejected_steps;
    out.negative_curvature_steps = r.negative_curvature_steps;
    writeTrace(r, out.setup_ms);

    // ---- certificate (reuses the factored preconditioner) -------------------
    if (opt.run_certificate)
    {
      cora_symforce::SparserSE3DualCertificateOptions co;
      co.block_size = opt.certificate_block_size;
      const auto t_cert = Clock::now();
      const cora_symforce::SparserSE3DualCertificateResult c =
          cora_symforce::certifySparserSE3StiefelSolution(*reduced, r.rotations, in.rank,
                                                          precon.get(), co);
      out.certificate_ms = msSince(t_cert);
      out.certificate_ran = true;
      out.lambda_min = c.lambda_min;
      out.relative_lambda_min = c.relative_lambda_min;
      out.relative_rounding_gap = c.relative_rounding_gap;
      out.numerical_rank = c.numerical_rank;
      out.lobpcg_iterations = c.lobpcg_iterations;
      out.certified_sdp_optimal = c.certified_sdp_optimal;
      out.certified_so3_optimal = c.certified_so3_optimal;
    }

    // ---- translations --------------------------------------------------------
    if (opt.recover_translations)
    {
      const auto t_rec = Clock::now();
      out.T = glue::recoverTranslations(*reduced, r.rotations, in.rank);
      out.recovery_ms = msSince(t_rec);
    }

    if (opt.verbose)
    {
      std::cout << "[AcceleratedVarPro] backend=" << out.backend
                << " setup=" << out.setup_ms << "ms rtr=" << out.rtr_ms
                << "ms iters=" << out.iterations << " ptcg=" << out.total_ptcg_iterations
                << " status=" << out.rtr_status << " f=" << out.final_cost
                << " |g|=" << out.gradient_norm;
      if (out.certificate_ran)
        std::cout << " lambda_min=" << out.lambda_min << " cert=" << out.certificate_ms
                  << "ms " << (out.certified_so3_optimal   ? "SO3_OPT"
                               : out.certified_sdp_optimal ? "SDP_LB"
                                                           : "REJECT");
      std::cout << std::endl;
    }
    return out;
  }

} // namespace VarPro::accel
