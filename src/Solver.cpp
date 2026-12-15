#include <VarPro/Solver.h>

#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <limits>
#include <VarPro/Utils.h>
#include <VarPro/AcceleratedVarPro.h>

#include <Optimization/Base/Concepts.h>
#include <Optimization/Riemannian/TNT.h>

void printIfVerbose(bool verbose, std::string msg)
{
  if (verbose)
  {
    std::cout << msg << std::endl;
  }
}

VarPro::Scalar thresholdVal(VarPro::Scalar val, VarPro::Scalar lower_bound,
                            VarPro::Scalar upper_bound)
{
  if (val < lower_bound)
  {
    return lower_bound;
  }
  else if (val > upper_bound)
  {
    return upper_bound;
  }
  else
  {
    return val;
  }
}

namespace VarPro
{

  namespace
  {
    // ---- v8-ablation: kernel timers + TNT knobs --------------------------
    SolverProfile g_prof;

    struct ProfScope
    {
      double *acc = nullptr;
      long *cnt = nullptr;
      std::chrono::steady_clock::time_point t0;
      ProfScope(double &a, long &c)
      {
        if (g_prof.enabled)
        {
          acc = &a;
          cnt = &c;
          t0 = std::chrono::steady_clock::now();
        }
      }
      ~ProfScope()
      {
        if (acc)
        {
          *acc += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
          ++*cnt;
        }
      }
    };
#define VARPRO_PROF(k) ProfScope vp_prof_scope_##k(g_prof.k##_s, g_prof.k##_n)

    bool envKnob(const char *name, double &value)
    {
      const char *s = std::getenv(name);
      if (!s || !*s)
        return false;
      value = std::atof(s);
      return true;
    }
    // ----------------------------------------------------------------------


    ProblemResult solveProblemImpl(
        Problem &problem, const Matrix &x0,
        const std::optional<InstrumentationFunction> &user_function,
        bool verbose)
    {
      // Formulation::AcceleratedVarPro bypasses TNT entirely: the vendored
      // SPARSER-VarPro RTR solver + dual certificate (user_function is unused).
      if (problem.getFormulation() == Formulation::AcceleratedVarPro)
      {
        return solveAcceleratedVarPro(problem, x0, verbose);
      }

      // check that x0 has the right number of rows
      if (problem.getFormulation() == Formulation::Explicit ||
          problem.getFormulation() == Formulation::ExplicitVarPro)
      {
        checkMatrixShape("solveCora::Explicit", problem.getDataMatrixSize(),
                         x0.cols(), x0.rows(), x0.cols());
      }
      else
      {
        // Implicit and Dense share the reduced variable size; they differ only
        // in how the Schur complement operator is applied.
        checkMatrixShape("solveCora::Marginalized",
                         problem.rotAndRangeMatrixSize(),
                         x0.cols(), x0.rows(), x0.cols());
      }

      // objective function
      Optimization::Objective<Matrix, Scalar, Matrix> f =
          [&problem](const Matrix &Y, const Matrix &NablaF_Y)
      {
        VARPRO_PROF(objective);
        return problem.evaluateObjective(Y);
      };

      // quadratic model
      Optimization::Riemannian::QuadraticModel<Matrix, Matrix, Matrix> QM =
          [&problem](const Matrix &Y, Matrix &grad,
                     Optimization::Riemannian::LinearOperator<Matrix, Matrix,
                                                              Matrix> &HessOp,
                     Matrix &NablaF_Y)
      {
        // Compute and cache Euclidean gradient at the current iterate
        VARPRO_PROF(gradient);
        NablaF_Y = problem.Euclidean_gradient(Y);

        // Compute Riemannian gradient from Euclidean gradient
        grad = problem.Riemannian_gradient(Y, NablaF_Y);

        // Define linear operator for computing Riemannian Hessian-vector
        // products (cf. eq. (44) in the SE-Sync tech report)
        HessOp = [&problem](const Matrix &Y, const Matrix &Ydot,
                            const Matrix &NablaF_Y)
        {
          VARPRO_PROF(hvp);
          return problem.Riemannian_Hessian_vector_product(Y, NablaF_Y, Ydot);
        };
      };

      // variable projection function
      std::optional<SeparableStructureUpdate> separable_update = std::nullopt;
      if (problem.getFormulation() == Formulation::ExplicitVarPro)
      {
        separable_update = [&problem](Matrix &Y,
                                      Matrix &NablaF_Y)
        {
          VARPRO_PROF(separable);
          problem.separableStructureUpdate(Y);
        };
      }

      // get retraction from problem
      Optimization::Riemannian::Retraction<Matrix, Matrix, Matrix> retract =
          [&problem](const Matrix &Y, const Matrix &V, const Matrix &NablaF_Y)
      {
        VARPRO_PROF(retract);
        return problem.retract(Y, V);
      };

      // Euclidean gradient (is passed by reference to QM for caching purposes)
      Matrix NablaF_Y;

      // get preconditioner from problem
      std::optional<
          Optimization::Riemannian::LinearOperator<Matrix, Matrix, Matrix>>
          precon = [&problem](const Matrix &Y, const Matrix &Ydot,
                              const Matrix &NablaF_Y)
      {
        VARPRO_PROF(precond);
        return problem.tangent_space_projection(Y, problem.precondition(Ydot));
      };

      // default TNT parameters for VARPRO
      Optimization::Riemannian::TNTParams<Scalar> params;
      params.Delta0 = 5;
      params.alpha2 = 3.0;
      params.max_TPCG_iterations = 80;
      // Outer-iteration budget. Overridable via VARPRO_MAX_ITERATIONS so a
      // sweep can be re-run without an iteration cap; <= 0 means no limit (the
      // solve is then bounded only by the gradient / relative-decrease /
      // stepsize / trust-region tolerances). Default 500 preserves the
      // historical behaviour.
      params.max_iterations = 500;
      if (const char *env_max_iters = std::getenv("VARPRO_MAX_ITERATIONS"))
      {
        const long n = std::atol(env_max_iters);
        // Not SIZE_MAX: TNT does reserve(max_iterations + 1) on its logging
        // vectors, which would wrap. 1e6 is effectively unbounded here (the
        // slowest solve in this sweep runs ~30 s/iter) and reserves ~8 MB.
        constexpr size_t kEffectivelyUnbounded = 1000000;
        params.max_iterations =
            (n > 0) ? static_cast<size_t>(n) : kEffectivelyUnbounded;
      }
      params.preconditioned_gradient_tolerance = 1e-6;
      params.gradient_tolerance = 1e-6;
      params.theta = 0.8;
      params.Delta_tolerance = 1e-5;
      params.verbose = verbose;
      params.precision = 2;
      // Per-solve wall-clock budget, in seconds. Overridable via the
      // VARPRO_MAX_COMPUTATION_TIME environment variable so a sweep can be
      // re-run uncapped without a rebuild; <= 0 means no time limit (the
      // solve is then bounded only by max_iterations and the tolerances).
      // Default 500 preserves the historical behaviour.
      params.max_computation_time = 500;
      if (const char *env_max_time = std::getenv("VARPRO_MAX_COMPUTATION_TIME"))
      {
        const double t = std::atof(env_max_time);
        params.max_computation_time =
            (t > 0.0) ? t : std::numeric_limits<double>::max();
      }
      params.relative_decrease_tolerance = 1e-6;
      params.stepsize_tolerance = 1e-6;
      params.log_iterates = false;

      // ---- v8-ablation: environment overrides (unset = unchanged defaults) ----
      g_prof = SolverProfile{};
      {
        const char *pe = std::getenv("VARPRO_PROFILE");
        g_prof.enabled = pe && std::string(pe) != "0";
      }
      {
        bool any = false;
        double v;
        if (envKnob("VARPRO_TNT_DELTA0", v)) { params.Delta0 = v; any = true; }
        if (envKnob("VARPRO_TNT_MAX_TPCG", v)) { params.max_TPCG_iterations = static_cast<size_t>(v); any = true; }
        if (envKnob("VARPRO_TNT_KAPPA", v)) { params.kappa_fgr = v; any = true; }
        if (envKnob("VARPRO_TNT_THETA", v)) { params.theta = v; any = true; }
        if (envKnob("VARPRO_TNT_ETA1", v)) { params.eta1 = v; any = true; }
        if (envKnob("VARPRO_TNT_ETA2", v)) { params.eta2 = v; any = true; }
        if (envKnob("VARPRO_TNT_ALPHA1", v)) { params.alpha1 = v; any = true; }
        if (envKnob("VARPRO_TNT_ALPHA2", v)) { params.alpha2 = v; any = true; }
        std::string pc = "problem";
        if (const char *s = std::getenv("VARPRO_TNT_PRECON"))
          pc = s;
        if (pc == "none")
        {
          precon = std::nullopt;
          any = true;
        }
        else if (pc == "jacobi")
        {
          // diag(Q)^-1 restricted to the solver's own variable block: for the
          // marginalized formulations that is the rotation block (Q_RR), so this
          // is valid where Problem::precondition()'s Jacobi is not.
          const Vector d = problem.getDataMatrix().diagonal().head(x0.rows());
          const Vector dinv = d.cwiseMax(1e-12).cwiseInverse();
          precon = [&problem, dinv](const Matrix &Y, const Matrix &Ydot, const Matrix &)
          {
            VARPRO_PROF(precond);
            return problem.tangent_space_projection(Y, Matrix(dinv.asDiagonal() * Ydot));
          };
          any = true;
        }
        else if (pc != "problem" && pc != "default" && !pc.empty())
        {
          throw std::invalid_argument("VARPRO_TNT_PRECON must be none, jacobi or default");
        }
        if (any)
          std::cout << std::defaultfloat << std::setprecision(6) << "[TNT settings] Delta0=" << params.Delta0
                    << " max_tCG=" << params.max_TPCG_iterations << " kappa=" << params.kappa_fgr
                    << " theta=" << params.theta << " eta1=" << params.eta1 << " eta2=" << params.eta2
                    << " alpha1=" << params.alpha1 << " alpha2=" << params.alpha2
                    << " precon=" << pc << std::endl;
      }
      // -------------------------------------------------------------------------

      // metric over the tangent space is the standard matrix trace inner product
      Optimization::Riemannian::RiemannianMetric<Matrix, Matrix, Scalar, Matrix>
          metric =
              [](const Matrix &Y, const Matrix &V1, const Matrix &V2,
                 const Matrix &NablaF_Y)
      { return (V1.transpose() * V2).trace(); };

      TntResult result;
      Matrix X = problem.projectToManifold(x0);

      // solve the problem
      result = Optimization::Riemannian::TNT<Matrix, Matrix, Scalar, Matrix>(
          f, QM, metric, retract, X, NablaF_Y, precon, params, user_function, separable_update);
      printIfVerbose(verbose, "Obtained solution with objective value: " +
                                  std::to_string(result.f));

      return result;
    }

  } // namespace

  const SolverProfile &lastSolverProfile() { return g_prof; }

  ProblemResult solveProblem(Problem &problem, const Matrix &x0, bool verbose)
  {
    return solveProblemImpl(problem, x0, std::nullopt, verbose);
  }

  ProblemResult solveProblem(
      Problem &problem, const Matrix &x0,
      const std::optional<InstrumentationFunction> &user_function,
      bool verbose)
  {
    return solveProblemImpl(problem, x0, user_function, verbose);
  }

} // namespace VarPro
