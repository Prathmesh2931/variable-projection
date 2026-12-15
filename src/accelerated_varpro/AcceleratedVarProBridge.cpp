/**
 * @file AcceleratedVarProBridge.cpp
 * @brief reduce -> factor once -> RTR (Kronecker pTCG, Eisenstat-Walker)
 *        -> Y-deflated LOBPCG certificate -> translation recovery.
 *
 * Uses only the APIs declared in sparser_varpro_se3_rtr.hpp and
 * sparser_varpro_se3_certificate.hpp, plus the four glue calls.
 *
 * v6: defaults gauge OFF, relative-decrease stop 1e-6 (matched to TNT/CpuRTR),
 *     no saddle escape from a non-stationary point.
 * v5: ACCEL_VARPRO_GAUGE (pose-0 gauge on/off).
 * v4: pTCG defaults (cap 300, no forcing floor), M-norm trust region knobs,
 *     and a saddle escape along the certificate's min eigenvector.
 */
#include "AcceleratedVarProBridge.h"
#include "PrototypeGlue.h"

#include "cora_symforce/sparser_varpro_se3_certificate.hpp"
#include "cora_symforce/sparser_varpro_se3_reduced.hpp"

#include <Eigen/SVD>

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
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

    using RowMat = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

    /** Lifted cost <Y, Qs Y>, the same quantity the certificate and RTR use. */
    double liftedCost(const cora_symforce::SparserSE3ReducedProblem &problem,
                      const Eigen::VectorXd &y, int p)
    {
      return y.dot(cora_symforce::applySparserSE3ReducedNormalOperatorRowGroupedRankD(problem, y, p));
    }

    /** Polar retraction of every 3 x p block of (Y + alpha*D) onto St(3, p). */
    Eigen::VectorXd retractBlocks(const Eigen::VectorXd &y, const RowMat &D, double alpha,
                                  int n, int p)
    {
      Eigen::VectorXd out(y.size());
      Eigen::Map<const RowMat> Y(y.data(), 3 * n, p);
      Eigen::Map<RowMat> O(out.data(), 3 * n, p);
      for (int i = 0; i < n; ++i)
      {
        const Eigen::MatrixXd B = Y.middleRows(3 * i, 3) + alpha * D.middleRows(3 * i, 3);
        Eigen::JacobiSVD<Eigen::MatrixXd> svd(B, Eigen::ComputeThinU | Eigen::ComputeThinV);
        O.middleRows(3 * i, 3) = svd.matrixU() * svd.matrixV().transpose();
      }
      return out;
    }

    /**
     * Second-order saddle escape at a stationary, rank-deficient Y (3N x p):
     * with w a unit null vector of Y and v the certificate's min eigenvector of
     * S = Qs - Lambda (v orthogonal to range(Y)), Ydot = v w^T is tangent
     * (Ydot_i Y_i^T = v_i (Y_i w)^T = 0) and f(Y + a Ydot) ~ f(Y) + a^2 lambda_min.
     * v is first shifted by Y a (a = Y_0^T v_0) so the gauge pose 0 stays fixed;
     * that shift is a symmetry direction and does not change the curvature.
     * Returns false (and why) when no escape at this rank exists or none decreases f.
     */
    bool escapeSaddle(const cora_symforce::SparserSE3ReducedProblem &problem,
                      const Eigen::VectorXd &y, int n, int p, const Eigen::VectorXd &v,
                      double lambda_min, Eigen::VectorXd &y_new, std::string &why)
    {
      const int dim = 3 * n;
      Eigen::Map<const RowMat> Y(y.data(), dim, p);
      Eigen::JacobiSVD<Eigen::MatrixXd> svd(Eigen::MatrixXd(Y), Eigen::ComputeThinV);
      const Eigen::VectorXd sv = svd.singularValues();
      if (sv(0) <= 0.0 || sv(p - 1) > 1e-6 * sv(0))
      {
        why = "Y has full rank " + std::to_string(p) +
              ": the escape needs rank p+1 (not supported above 5)";
        return false;
      }
      const Eigen::VectorXd w = svd.matrixV().col(p - 1);

      const Eigen::VectorXd a = Y.topRows(3).transpose() * v.head(3);
      Eigen::VectorXd vg = v - Y * a;
      vg.head(3).setZero();
      const double nv = vg.norm();
      if (!(nv > 0.0) || !std::isfinite(nv))
      {
        why = "eigenvector vanishes after gauge fixing";
        return false;
      }
      const RowMat D = (vg / nv) * w.transpose();
      const double curvature = lambda_min / (nv * nv); // expected d2f along D (< 0)

      const double f0 = liftedCost(problem, y, p);
      double alpha = std::sqrt(static_cast<double>(n));
      for (int k = 0; k < 80; ++k, alpha *= 0.5)
      {
        Eigen::VectorXd trial = retractBlocks(y, D, alpha, n, p);
        const double f = liftedCost(problem, trial, p);
        if (std::isfinite(f) && f0 - f >= 0.25 * alpha * alpha * std::abs(curvature) &&
            f0 - f > 1e3 * std::numeric_limits<double>::epsilon() * std::max(1.0, f0))
        {
          std::cout << "[AcceleratedVarPro] saddle escape: lambda_min=" << lambda_min
                    << " alpha=" << alpha << " f " << f0 << " -> " << f << std::endl;
          y_new = std::move(trial);
          return true;
        }
      }
      why = "no decrease along the eigenvector (lambda_min too small or eigenvector inaccurate)";
      return false;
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
    const double reduced_ms = msSince(t_setup);  // accel-setup-v9
    glue::PreconditionerInfo pinfo;
    const auto precon = glue::buildRowGroupedPreconditioner(*reduced, in.rank, &pinfo);
    out.setup_ms = msSince(t_setup);
    if (envInt("ACCEL_VARPRO_PROFILE", 0) != 0)
    {
      // reduced = graph assembly + translation factor + Qc/B (see [setup:reduced])
      std::cout << "[setup:bridge] reduced problem " << reduced_ms << " ms, preconditioner "
                << (out.setup_ms - reduced_ms) << " ms, total " << out.setup_ms << " ms"
                << std::endl;
    }
    out.backend = pinfo.backend;

    // ---- RTR ----------------------------------------------------------------
    // Defaults = the v14 settings you validated; every knob can be overridden
    // from the environment for sweeps (see 06_sweep_rtr_knobs.sh).
    cora_symforce::SparserSE3RTROptions rtr;
    rtr.max_iterations = opt.max_iterations;
    rtr.gradient_tolerance = opt.gradient_tolerance;
    rtr.relative_gradient_tolerance = accelEnvDouble("ACCEL_VARPRO_REL_GRAD_TOL", 0.0);
    rtr.stiefel_rank = in.rank;
    // v5: ACCEL_VARPRO_GAUGE=0 drops the pose-0 gauge, as VarPro's TNT does.
    // Suspected cause of v4's parking max_iters exits: the preconditioner
    // (M_bar + mu I)^-1 treats the global-rotation directions as nearly free
    // (gain ~1/mu), while the pinned pose makes them stiff, so P*H gets a bad
    // spectrum. 15_ptcg_spectrum.py on an ACCEL_VARPRO_PTCG_LOG file shows it.
    // v6 default: no gauge (v5: parking 75 s -> 8.3 s, rim 1624 -> 760 inner).
    if (envInt("ACCEL_VARPRO_GAUGE", 0) != 0)
      rtr.fixed_rotation_poses = {0}; // gauge Y_0 = [I_3, 0] (x0 is pre-aligned)
    else
      rtr.fixed_rotation_poses.clear();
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
    // v6 default 1e-6 = the relative-decrease stop TNT and CpuRTR use (matched
    // stopping for the benchmark). 0 polishes down to the gradient tolerance.
    rtr.relative_decrease_tolerance = accelEnvDouble("ACCEL_VARPRO_REL_DECREASE_TOL", 1e-6);
    // v4 defaults from the v3 parking-garage diagnosis: the old cap of 100 inner
    // iterations and the 1e-4 forcing floor truncated 246/251 Newton steps
    // (251 outer / 35 s -> 12 outer / 2.3 s with 300 and 0).
    rtr.ptcg_options.max_iterations = envInt("ACCEL_VARPRO_PTCG_MAX_ITERS", 300);
    rtr.ptcg_options.relative_tolerance = accelEnvDouble("ACCEL_VARPRO_PTCG_REL_TOL", 0.0);
    // ACCEL_VARPRO_PTCG_MNORM=1 (read inside pTCG, needs 11_patch_v4_prototype.py):
    // trust region in the preconditioner norm, like VarPro's TNT. Radii then
    // follow TNT's scale: Delta0 = 5, no practical upper cap.
    const bool mnorm = envInt("ACCEL_VARPRO_PTCG_MNORM", 0) != 0;
    rtr.initial_radius = accelEnvDouble("ACCEL_VARPRO_INITIAL_RADIUS", mnorm ? 5.0 : 1.0);
    rtr.maximum_radius = accelEnvDouble("ACCEL_VARPRO_MAX_RADIUS", mnorm ? 1e10 : rtr.maximum_radius);
    rtr.expansion_factor = accelEnvDouble("ACCEL_VARPRO_EXPANSION", rtr.expansion_factor);

    const Eigen::VectorXd y0 = glue::packStiefel(in.Y0, in.num_poses, in.rank);

    // ACCEL_VARPRO_PROFILE=1: the prototype's own counters (pTCG exit reasons,
    // time in Hessian / preconditioner / translation solves), summed over all
    // RTR runs (the first one plus one per saddle escape).
    const bool profile = envInt("ACCEL_VARPRO_PROFILE", 0) != 0;
    cora_symforce::SparserSE3ProfileStats prof{};
    const int max_escapes = envInt("ACCEL_VARPRO_SADDLE_ESCAPES", 2);

    const auto t_solve = Clock::now();
    Eigen::VectorXd y = y0;
    cora_symforce::SparserSE3RTRResult r;
    out.rtr_ms = 0.0;
    out.certificate_ms = 0.0;
    out.iterations = 0;
    out.total_ptcg_iterations = 0;
    out.accepted_steps = out.rejected_steps = out.negative_curvature_steps = 0;
    out.cost_history.clear();
    out.gradient_norm_history.clear();
    out.iteration_elapsed_ms.clear();
    int escapes = 0;

    for (;;)
    {
      const double offset_ms = msSince(t_solve);
      if (profile)
        cora_symforce::setActiveSparserSE3ProfileStats(&prof);
      const auto t_rtr = Clock::now();
      try
      {
        r = cora_symforce::optimizeSparserSE3RotationsRTR(*reduced, y, rtr);
      }
      catch (...)
      {
        if (profile)
          cora_symforce::setActiveSparserSE3ProfileStats(nullptr);
        throw;
      }
      if (profile)
        cora_symforce::setActiveSparserSE3ProfileStats(nullptr);
      out.rtr_ms += msSince(t_rtr);

      out.iterations += r.iterations;
      out.total_ptcg_iterations += r.total_ptcg_iterations;
      out.accepted_steps += r.accepted_steps;
      out.rejected_steps += r.rejected_steps;
      out.negative_curvature_steps += r.negative_curvature_steps;
      out.cost_history.insert(out.cost_history.end(), r.cost_history.begin(), r.cost_history.end());
      out.gradient_norm_history.insert(out.gradient_norm_history.end(),
                                       r.gradient_norm_history.begin(), r.gradient_norm_history.end());
      for (double t : r.iteration_elapsed_ms)
        out.iteration_elapsed_ms.push_back(t + offset_ms);
      writeTrace(r, out.setup_ms);

      if (!opt.run_certificate)
        break;

      // ---- certificate (reuses the factored preconditioner) -----------------
      cora_symforce::SparserSE3DualCertificateOptions co;
      co.block_size = opt.certificate_block_size;
      const auto t_cert = Clock::now();
      const cora_symforce::SparserSE3DualCertificateResult c =
          cora_symforce::certifySparserSE3StiefelSolution(*reduced, r.rotations, in.rank,
                                                          precon.get(), co);
      out.certificate_ms += msSince(t_cert);
      out.certificate_ran = true;
      out.lambda_min = c.lambda_min;
      out.relative_lambda_min = c.relative_lambda_min;
      out.relative_rounding_gap = c.relative_rounding_gap;
      out.numerical_rank = c.numerical_rank;
      out.lobpcg_iterations = c.lobpcg_iterations;
      out.certified_sdp_optimal = c.certified_sdp_optimal;
      out.certified_so3_optimal = c.certified_so3_optimal;

      if (c.certified_sdp_optimal || !(c.lambda_min < 0.0))
        break;
      if (!c.stationary)
      {
        // v6: the certificate (and the escape direction) assume S*Y = 0. With
        // the matched relative-decrease stop RTR can end before that holds.
        std::cout << "[AcceleratedVarPro] certificate inconclusive: not stationary (rel "
                  << c.relative_stationarity << " > 1e-6); rerun with "
                     "ACCEL_VARPRO_REL_DECREASE_TOL=0 to certify" << std::endl;
        break;
      }
      if (escapes >= max_escapes)
      {
        std::cout << "[AcceleratedVarPro] certificate REJECT (lambda_min=" << c.lambda_min
                  << ", rank " << c.numerical_rank << "/" << in.rank
                  << "); saddle escapes exhausted (" << escapes
                  << ", ACCEL_VARPRO_SADDLE_ESCAPES)" << std::endl;
        break;
      }
      if (c.min_eigenvector.size() != 3 * in.num_poses)
      {
        std::cout << "[AcceleratedVarPro] certificate REJECT but no eigenvector returned "
                     "(apply 11_patch_v4_prototype.py)" << std::endl;
        break;
      }
      const auto t_esc = Clock::now();
      Eigen::VectorXd y_new;
      std::string why;
      const bool moved = escapeSaddle(*reduced, r.rotations, in.num_poses, in.rank,
                                      c.min_eigenvector, c.lambda_min, y_new, why);
      out.rtr_ms += msSince(t_esc);
      if (!moved)
      {
        std::cout << "[AcceleratedVarPro] certificate REJECT (lambda_min=" << c.lambda_min
                  << "); no saddle escape: " << why << std::endl;
        break;
      }
      ++escapes;
      y = std::move(y_new);
    }

    if (profile)
    {
      const double ms = 1e-3;
      std::cout << "[AcceleratedVarPro profile] rtr=" << out.rtr_ms << "ms outer=" << out.iterations
                << " escapes=" << escapes
                << " ptcg_max_iters=" << rtr.ptcg_options.max_iterations
                << " ptcg_rel_tol_floor=" << rtr.ptcg_options.relative_tolerance
                << " mnorm=" << (mnorm ? 1 : 0) << " radius0=" << rtr.initial_radius
                << " gauge=" << (rtr.fixed_rotation_poses.empty() ? 0 : 1) << "\n"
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
    out.converged = r.converged;
    out.rtr_status = escapes > 0 ? r.status + " (after " + std::to_string(escapes) + " saddle escape(s))"
                                 : r.status;
    out.final_cost = r.final_cost;
    out.gradient_norm = r.gradient_norm;
    out.preconditioner_regularization = r.preconditioner_regularization;
    out.preconditioner_condition_bound = r.preconditioner_condition_number_upper_bound;
    out.final_radius = r.final_radius;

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
