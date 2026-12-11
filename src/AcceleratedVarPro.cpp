/**
 * @file AcceleratedVarPro.cpp
 * @brief VarPro::Problem <-> SPARSER-VarPro SE(3) adapter
 *        (Formulation::AcceleratedVarPro).
 */
#include <VarPro/AcceleratedVarPro.h>

#include "accelerated_varpro/AcceleratedVarProBridge.h"

#include <Eigen/QR>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace VarPro
{
  namespace
  {
    using Clock = std::chrono::steady_clock;
    double msSince(Clock::time_point t0)
    {
      return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    }

    thread_local AcceleratedVarProStats g_last_stats;

    /**
     * Precision convention.
     *
     * VarPro builds Q from kappa_c = RelativePoseMeasurement::getRotPrecision()
     * (= 1.5 / tr(cov_rr)) and tau_c = getTransPrecision() (= 3 / tr(cov_tt))
     * and minimises f = 0.5 tr(X^T Q X)
     *                 = 0.5 * sum kappa_c ||R_j - R_i R_ij||^2 + tau_c ||t_j - t_i - R_i t_ij||^2.
     *
     * The prototype minimises sum kappa ||.||^2 + tau ||.||^2 and maps to CORA
     * covariances as cov_tt = I/(2 tau), cov_rr = I/(4 kappa)
     * (benchmark_phase2_baselines.cpp), i.e. kappa_c = 2 kappa, tau_c = 2 tau.
     * With kappa = kappa_c / 2 and tau = tau_c / 2 both objectives are the same
     * function, so costs and gradient tolerances are directly comparable.
     * The adapter checks this after every solve (internal vs VarPro cost).
     */
    constexpr double kPrecisionScale = 0.5;

    bool envBool(const char *name, bool fallback)
    {
      const char *v = std::getenv(name);
      if (!v || !*v)
        return fallback;
      return !(v[0] == '0' || v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N');
    }

    /** Right-multiply Y by an orthogonal p x p matrix so that Y_0 = [I_3, 0].
     * f(Y) = 0.5 tr(Y^T Q Y) is invariant under Y -> Y Q. */
    Matrix gaugeFixFirstPose(const Matrix &Y, int d)
    {
      const Index p = Y.cols();
      const Matrix Y0t = Y.topRows(d).transpose(); // p x d, orthonormal columns
      Eigen::HouseholderQR<Matrix> qr(Y0t);
      const Matrix Qfull = qr.householderQ() * Matrix::Identity(p, p);
      Matrix G(p, p);
      G.leftCols(d) = Y0t;
      if (p > d)
        G.rightCols(p - d) = Qfull.rightCols(p - d);
      return Y * G;
    }

    /** f(Y, T) as a plain sum of squared residuals (prototype precisions,
     * identical to VarPro's 0.5 tr(X^T Q X)). Every term is >= 0, so there
     * is no cancellation, unlike Y^T Q_rot Y - Y^T B L^{-1} B^T Y. */
    double residualCost(const std::vector<accel::SE3Edge> &edges, const Matrix &Y,
                        const Matrix &T)
    {
      long double f = 0.0L;
      for (const accel::SE3Edge &e : edges)
      {
        const auto Yi = Y.middleRows(3 * e.i, 3);
        const auto Yj = Y.middleRows(3 * e.j, 3);
        f += e.kappa * (Yj - e.R.transpose() * Yi).squaredNorm();
        f += e.tau * (T.row(e.j) - T.row(e.i) - (Yi.transpose() * e.t).transpose()).squaredNorm();
      }
      return static_cast<double>(f);
    }
  } // namespace

  AcceleratedVarProOptions AcceleratedVarProOptions::fromEnvironment()
  {
    AcceleratedVarProOptions o;
    if (const char *v = std::getenv("ACCEL_VARPRO_GRAD_TOL"))
      o.gradient_tolerance = std::atof(v);
    if (const char *v = std::getenv("VARPRO_MAX_ITERATIONS"))
    {
      const long n = std::atol(v);
      o.max_iterations = (n > 0) ? static_cast<int>(n) : 1000000;
    }
    if (const char *v = std::getenv("ACCEL_VARPRO_CERT_BLOCK"))
      o.certificate_block_size = std::atoi(v);
    o.run_certificate = envBool("ACCEL_VARPRO_CERTIFY", o.run_certificate);
    o.recover_translations = envBool("ACCEL_VARPRO_TRANSLATIONS", o.recover_translations);
    o.evaluate_varpro_cost = envBool("ACCEL_VARPRO_EVAL", o.evaluate_varpro_cost);
    return o;
  }

  const AcceleratedVarProStats &lastAcceleratedVarProStats() { return g_last_stats; }

  bool acceleratedVarProAvailable() { return accel::prototypeGlueWired(); }

  AcceleratedVarProResult solveAcceleratedVarPro(Problem &problem, const Matrix &x0,
                                                 bool verbose)
  {
    return solveAcceleratedVarPro(problem, x0, AcceleratedVarProOptions::fromEnvironment(),
                                  verbose);
  }

  AcceleratedVarProResult solveAcceleratedVarPro(Problem &problem, const Matrix &x0,
                                                 const AcceleratedVarProOptions &options,
                                                 bool verbose)
  {
    const auto t_total = Clock::now();
    AcceleratedVarProStats st;

    // ---- scope checks: the prototype solves pure SE(3) pose-graph problems --
    const int d = problem.dim();
    if (d != 3)
      throw NotImplementedException("AcceleratedVarPro for dim != 3");
    if (problem.numLandmarks() > 0 || problem.numRangeMeasurements() > 0 ||
        problem.numPosePriors() > 0 || problem.numLandmarkPriors() > 0 ||
        problem.numPoseLandmarkMeasurements() > 0)
      throw NotImplementedException(
          "AcceleratedVarPro with landmarks, ranges or priors (pure SE(3) PGO only)");
    if (problem.isScaledStiefel())
      throw NotImplementedException("AcceleratedVarPro on the scaled Stiefel manifold");

    const int N = problem.numPoses();
    const int p = static_cast<int>(x0.cols());
    checkMatrixShape("solveAcceleratedVarPro::x0", problem.rotAndRangeMatrixSize(), p,
                     x0.rows(), x0.cols());
    if (p != static_cast<int>(problem.getRelaxationRank()))
      throw std::invalid_argument("solveAcceleratedVarPro: x0.cols() != relaxation rank");

    // ---- extract poses + relative pose measurements -------------------------
    const auto t_extract = Clock::now();
    accel::SE3Input in;
    in.num_poses = N;
    in.rank = p;

    const std::map<Symbol, int> pose_idx = problem.getPoseSymbolMap();
    const std::vector<RelativePoseMeasurement> rpms = problem.getRPMs();
    in.edges.reserve(rpms.size());
    for (const RelativePoseMeasurement &m : rpms)
    {
      const auto it_i = pose_idx.find(m.first_id);
      const auto it_j = pose_idx.find(m.second_id);
      if (it_i == pose_idx.end() || it_j == pose_idx.end())
        throw std::runtime_error("AcceleratedVarPro: measurement " + m.toString() +
                                 " references an unknown pose");
      if (m.R.rows() != 3 || m.R.cols() != 3 || m.t.size() != 3)
        throw std::runtime_error("AcceleratedVarPro: non-3D measurement " + m.toString());

      accel::SE3Edge e;
      e.i = it_i->second;
      e.j = it_j->second;
      e.R = m.R;
      e.t = m.t;
      e.kappa = kPrecisionScale * m.getRotPrecision();
      e.tau = kPrecisionScale * m.getTransPrecision();
      if (!(e.kappa > 0.0) || !(e.tau > 0.0) || !std::isfinite(e.kappa) || !std::isfinite(e.tau))
        throw std::runtime_error("AcceleratedVarPro: non-positive precision on " + m.toString());
      in.edges.push_back(std::move(e));
    }

    // same starting point as TNT gets (projected), rotated into the Y_0 gauge
    in.Y0 = gaugeFixFirstPose(problem.projectToManifold(x0).topRows(3 * N), d);
    st.extract_ms = msSince(t_extract);

    // ---- solve ---------------------------------------------------------------
    accel::BridgeOptions bo;
    bo.gradient_tolerance = options.gradient_tolerance;
    bo.max_iterations = options.max_iterations;
    bo.run_certificate = options.run_certificate;
    bo.certificate_block_size = options.certificate_block_size;
    bo.recover_translations = options.recover_translations;
    bo.verbose = verbose;
    const accel::BridgeOutput out = accel::runAcceleratedSE3(in, bo);

    // ---- result in Formulation::Implicit layout ------------------------------
    Matrix Y = out.Y; // 3N x p (rotAndRangeMatrixSize() == 3N for pure PGO)

    const auto t_eval = Clock::now();
    Scalar f_varpro = std::numeric_limits<Scalar>::quiet_NaN();
    if (options.evaluate_varpro_cost)
    {
      try
      {
        f_varpro = problem.evaluateObjective(Y);
      }
      catch (const std::exception &ex)
      {
        std::cerr << "[AcceleratedVarPro] VarPro objective not evaluated (" << ex.what()
                  << ")" << std::endl;
      }
    }
    const double f_res = (out.T.rows() == N && out.T.cols() == p)
                             ? residualCost(in.edges, Y, out.T)
                             : std::numeric_limits<double>::quiet_NaN();
    st.evaluate_ms = msSince(t_eval);

    // Schur-form costs (prototype and VarPro) both suffer cancellation when the
    // translation precisions are large; compare them against the residual form.
    const double f_ref = std::isfinite(f_res) ? f_res : f_varpro;
    auto relDiff = [&](double a) { return std::abs(a - f_ref) / std::max(1.0, std::abs(f_ref)); };
    if (std::isfinite(f_ref) &&
        (relDiff(out.final_cost) > 1e-6 || (std::isfinite(f_varpro) && relDiff(f_varpro) > 1e-6)))
      std::cerr << std::setprecision(12) << "[AcceleratedVarPro] cost check: residual-form "
                << f_res << " | prototype Schur " << out.final_cost << " (rel "
                << relDiff(out.final_cost) << ") | VarPro Schur " << f_varpro << " (rel "
                << (std::isfinite(f_varpro) ? relDiff(f_varpro) : 0.0) << ")" << std::endl;

    st.backend = out.backend;
    st.rtr_status = out.rtr_status;
    st.setup_ms = out.setup_ms;
    st.rtr_ms = out.rtr_ms;
    st.certificate_ms = out.certificate_ms;
    st.recovery_ms = out.recovery_ms;
    st.outer_iterations = out.iterations;
    st.total_ptcg_iterations = out.total_ptcg_iterations;
    st.converged = out.converged;
    st.gradient_norm = out.gradient_norm;
    st.internal_cost = out.final_cost;
    st.varpro_cost = f_varpro;
    st.residual_cost = f_res;
    st.preconditioner_regularization = out.preconditioner_regularization;
    st.preconditioner_condition_bound = out.preconditioner_condition_bound;
    st.final_radius = out.final_radius;
    st.accepted_steps = out.accepted_steps;
    st.rejected_steps = out.rejected_steps;
    st.negative_curvature_steps = out.negative_curvature_steps;
    st.certificate_ran = out.certificate_ran;
    st.lambda_min = out.lambda_min;
    st.relative_lambda_min = out.relative_lambda_min;
    st.relative_rounding_gap = out.relative_rounding_gap;
    st.numerical_rank = out.numerical_rank;
    st.lobpcg_iterations = out.lobpcg_iterations;
    st.certified_sdp_optimal = out.certified_sdp_optimal;
    st.certified_so3_optimal = out.certified_so3_optimal;
    st.translations = out.T;

    AcceleratedVarProResult result;
    result.x = std::move(Y);
    result.f = std::isfinite(f_res) ? f_res : (std::isfinite(f_varpro) ? f_varpro : out.final_cost);
    result.gradfx_norm = out.gradient_norm;
    result.preconditioned_grad_f_x_norm = out.gradient_norm;
    result.status = out.converged ? Optimization::Riemannian::TNTStatus::Gradient
                                  : Optimization::Riemannian::TNTStatus::IterationLimit;
    result.objective_values = out.cost_history;
    if (result.objective_values.empty())
      result.objective_values.push_back(result.f);
    result.gradient_norms = out.gradient_norm_history;
    for (double ms : out.iteration_elapsed_ms)
      result.time.push_back(ms / 1e3);
    // RTR reports the pTCG total only; one entry keeps sum(inner_iterations) exact.
    result.inner_iterations = {static_cast<size_t>(out.total_ptcg_iterations)};

    st.total_ms = msSince(t_total);
    result.elapsed_time = st.total_ms / 1e3;
    g_last_stats = std::move(st);

    if (verbose)
      std::cout << "[AcceleratedVarPro] f=" << result.f << " total=" << g_last_stats.total_ms
                << "ms" << std::endl;
    return result;
  }

} // namespace VarPro
