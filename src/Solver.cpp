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

// lean-tnt: chol32 / chol64 preconditioner talks to CHOLMOD directly
#include <Optimization/LinearAlgebra/LOBPCG.h>
#include <cholmod.h>
#include <cstring>
#include <memory>
#include <vector>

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

    // lean-tnt: which of the "lean" changes are on (VARPRO_TNT_LEAN)
    struct LeanOptions
    {
      bool pg = false;      // reuse P(grad)
      bool hs = false;      // reuse H*h from STPCG for the model decrease
      bool obj = false;     // keep Q*Y from f(Y) for the gradient
      bool hvp = false;     // row-block Hessian-vector product
      bool retract = false; // eigen-based retraction
      bool metric = false;  // sum(V1 .* V2) inner product

      bool any() const { return pg || hs || obj || hvp || retract || metric; }
    };

    LeanOptions readLeanOptions()
    {
      LeanOptions o;
      const char *s = std::getenv("VARPRO_TNT_LEAN");
      if (!s || !*s)
        return o;
      std::string v(s);
      if (v == "0")
        return o;
      if (v == "1" || v == "all")
      {
        o.pg = o.hs = o.obj = o.hvp = o.retract = o.metric = true;
        return o;
      }
      // comma separated list, e.g. "pg,hs"
      v += ",";
      size_t start = 0;
      while (start < v.size())
      {
        size_t comma = v.find(',', start);
        std::string word = v.substr(start, comma - start);
        start = comma + 1;
        if (word.empty())
          continue;
        if (word == "pg") o.pg = true;
        else if (word == "hs") o.hs = true;
        else if (word == "obj") o.obj = true;
        else if (word == "hvp") o.hvp = true;
        else if (word == "retract") o.retract = true;
        else if (word == "metric") o.metric = true;
        else
          throw std::invalid_argument("VARPRO_TNT_LEAN: unknown option '" + word +
                                      "' (use 1, or a list of pg,hs,obj,hvp,retract,metric)");
      }
      return o;
    }

    // build time of the chol32/chol64 factor in the last solve
    double g_precond_build_s = 0.0;

    // things the lean callbacks remember between calls
    struct LeanCache
    {
      // last point where f was evaluated, and Q*Y there
      Matrix Y, QY;
      bool have_QY = false;
      // TNT's gradient (the variable QM writes into) and P(grad)
      const Matrix *grad = nullptr;
      Matrix Pg;
      bool have_Pg = false;
    };

    bool sameMatrix(const Matrix &A, const Matrix &B)
    {
      if (A.data() == B.data())
        return true;
      return A.rows() == B.rows() && A.cols() == B.cols() && A == B;
    }

    // Regularized Cholesky preconditioner that calls CHOLMOD directly, so we can
    // try a single precision (float) factor: VARPRO_TNT_PRECON=chol32.
    // chol64 is the same code in double, so the comparison is fair.
    //
    // Matrix: data matrix without the last (pinned) translation, plus mu*I,
    // mu = lambda_max / (max_cond - 1), max_cond = 1e6 like the normal
    // RegularizedCholesky (or VARPRO_REG_CHOLESKY_MAX_COND).
    // CHOLMOD picks the ordering by itself (AMD, and METIS when AMD fills badly).
    class DirectCholPrecon
    {
    public:
      DirectCholPrecon(const SparseMatrix &D, bool single) : single_(single)
      {
#if CHOLMOD_MAIN_VERSION < 5
        if (single_)
          throw std::runtime_error("chol32 needs CHOLMOD 5 or newer (single precision)");
#endif
        cholmod_start(&cm_);
        n_ = static_cast<int>(D.rows()) - 1; // drop the pinned translation

        double max_cond = 1e6;
        if (const char *s = std::getenv("VARPRO_REG_CHOLESKY_MAX_COND"))
          max_cond = std::atof(s);

        // lambda_max(D) with LOBPCG, exactly like Problem::updatePreconditioner,
        // so chol64 is the same preconditioner as the normal RegularizedCholesky.
        // (We tried the Gershgorin bound first: it is 1.2-1.4x bigger, so mu is
        // bigger, and parking-garage needed ~60% more inner iterations.)
        Optimization::LinearAlgebra::SymmetricLinearOperator<Matrix> neg_D =
            [&D](const Matrix &X) -> Matrix { return -(D * X); };
        size_t lobpcg_iters = 0, num_converged = 0;
        Vector theta;
        Matrix eigvecs;
        const size_t block = std::min<size_t>(4, static_cast<size_t>(D.rows()));
        std::tie(theta, eigvecs) = Optimization::LinearAlgebra::LOBPCG<Vector, Matrix>(
            neg_D,
            std::optional<Optimization::LinearAlgebra::SymmetricLinearOperator<Matrix>>(std::nullopt),
            std::optional<Optimization::LinearAlgebra::SymmetricLinearOperator<Matrix>>(std::nullopt),
            D.rows(), block, 1, 100,
            lobpcg_iters, num_converged, 1e-2);
        const double lambda_max = -theta(0);
        mu_ = std::max(lambda_max / (max_cond - 1.0), 1e-4);
        if (const char *s = std::getenv("VARPRO_TNT_CHOL_MU"))
          mu_ = std::atof(s); // only for experiments

        Eigen::SparseMatrix<double, Eigen::ColMajor, int> M = D.topLeftCorner(n_, n_);
        for (int i = 0; i < n_; ++i)
          M.coeffRef(i, i) += mu_;

        upper_ = M.triangularView<Eigen::Upper>();
        upper_.makeCompressed();
        if (single_)
          upper_f_.assign(upper_.valuePtr(), upper_.valuePtr() + upper_.nonZeros());

        cholmod_sparse A;
        std::memset(&A, 0, sizeof(A));
        A.nrow = n_;
        A.ncol = n_;
        A.nzmax = upper_.nonZeros();
        A.p = upper_.outerIndexPtr();
        A.i = upper_.innerIndexPtr();
        A.x = single_ ? static_cast<void *>(upper_f_.data()) : static_cast<void *>(upper_.valuePtr());
        A.stype = 1; // upper triangle stored
        A.itype = CHOLMOD_INT;
        A.xtype = CHOLMOD_REAL;
        A.dtype = single_ ? CHOLMOD_SINGLE : CHOLMOD_DOUBLE;
        A.sorted = 1;
        A.packed = 1;

        L_ = cholmod_analyze(&A, &cm_);
        if (L_ == nullptr || cm_.status != CHOLMOD_OK)
          throw std::runtime_error("chol32/chol64: cholmod_analyze failed");
        cholmod_factorize(&A, L_, &cm_);
        if (cm_.status != CHOLMOD_OK)
          throw std::runtime_error("chol32/chol64: factorization failed (try a smaller "
                                   "VARPRO_REG_CHOLESKY_MAX_COND, i.e. a bigger mu)");
      }

      ~DirectCholPrecon()
      {
        cholmod_free_dense(&B_, &cm_);
        cholmod_free_dense(&X_, &cm_);
        cholmod_free_dense(&Ywork_, &cm_);
        cholmod_free_dense(&Ework_, &cm_);
        cholmod_free_factor(&L_, &cm_);
        cholmod_finish(&cm_);
      }

      DirectCholPrecon(const DirectCholPrecon &) = delete;
      DirectCholPrecon &operator=(const DirectCholPrecon &) = delete;

      // V has the rotation rows (fewer rows than the factor). We pad it with
      // zeros, solve, and give back the same rows, like Problem::precondition.
      Matrix solve(const Matrix &V) const
      {
        if (V.rows() > n_)
          throw std::invalid_argument("chol32/chol64 only work for the Implicit formulation");
        const int p = static_cast<int>(V.cols());
        const int xd = CHOLMOD_REAL + (single_ ? CHOLMOD_SINGLE : CHOLMOD_DOUBLE);
        if (B_ == nullptr || static_cast<int>(B_->ncol) != p)
        {
          cholmod_free_dense(&B_, &cm_);
          B_ = cholmod_zeros(n_, p, xd, &cm_);
        }

        const int ld = static_cast<int>(B_->d);
        for (int j = 0; j < p; ++j)
        {
          for (int i = 0; i < V.rows(); ++i)
          {
            if (single_)
              static_cast<float *>(B_->x)[i + j * ld] = static_cast<float>(V(i, j));
            else
              static_cast<double *>(B_->x)[i + j * ld] = V(i, j);
          }
          // rows V.rows()..n_-1 stay zero from cholmod_zeros
        }

        cholmod_solve2(CHOLMOD_A, L_, B_, nullptr, &X_, nullptr, &Ywork_, &Ework_, &cm_);
        if (X_ == nullptr || cm_.status != CHOLMOD_OK)
          throw std::runtime_error("chol32/chol64: cholmod_solve2 failed");

        Matrix out(V.rows(), p);
        const int ldx = static_cast<int>(X_->d);
        for (int j = 0; j < p; ++j)
          for (int i = 0; i < V.rows(); ++i)
            out(i, j) = single_ ? static_cast<double>(static_cast<const float *>(X_->x)[i + j * ldx])
                                : static_cast<const double *>(X_->x)[i + j * ldx];
        return out;
      }

      double mu() const { return mu_; }
      double factorNonzeros() const { return cm_.lnz; }
      int orderingUsed() const { return L_ ? L_->ordering : -1; }

    private:
      bool single_;
      int n_ = 0;
      double mu_ = 0.0;
      Eigen::SparseMatrix<double, Eigen::ColMajor, int> upper_;
      std::vector<float> upper_f_;
      mutable cholmod_common cm_;
      cholmod_factor *L_ = nullptr;
      // solve buffers, reused between calls
      mutable cholmod_dense *B_ = nullptr;
      mutable cholmod_dense *X_ = nullptr;
      mutable cholmod_dense *Ywork_ = nullptr;
      mutable cholmod_dense *Ework_ = nullptr;
    };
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

      // lean-tnt switches (all off unless VARPRO_TNT_LEAN is set)
      LeanOptions lean = readLeanOptions();
      if ((lean.obj || lean.hvp || lean.retract) && !problem.canUseLeanKernels())
      {
        // these three only know plain Stiefel without range rows
        std::cout << "[lean] problem has scaled Stiefel or range rows, "
                     "using the normal obj/hvp/retract" << std::endl;
        lean.obj = lean.hvp = lean.retract = false;
      }
      if (lean.any())
        std::cout << "[lean] pg=" << lean.pg << " hs=" << lean.hs << " obj=" << lean.obj
                  << " hvp=" << lean.hvp << " retract=" << lean.retract
                  << " metric=" << lean.metric << std::endl;
      LeanCache cache;
      g_precond_build_s = 0.0;

      // objective function
      Optimization::Objective<Matrix, Scalar, Matrix> f =
          [&problem, &lean, &cache](const Matrix &Y, const Matrix &NablaF_Y)
      {
        VARPRO_PROF(objective);
        if (lean.obj)
        {
          // save Q*Y: if TNT accepts this point, QM needs exactly this product
          Scalar fy = problem.leanObjective(Y, cache.QY);
          cache.Y = Y;
          cache.have_QY = true;
          return fy;
        }
        return problem.evaluateObjective(Y);
      };

      // quadratic model
      Optimization::Riemannian::QuadraticModel<Matrix, Matrix, Matrix> QM =
          [&problem, &lean, &cache](const Matrix &Y, Matrix &grad,
                     Optimization::Riemannian::LinearOperator<Matrix, Matrix,
                                                              Matrix> &HessOp,
                     Matrix &NablaF_Y)
      {
        // Compute and cache Euclidean gradient at the current iterate
        VARPRO_PROF(gradient);
        if (lean.obj && cache.have_QY && sameMatrix(cache.Y, Y))
        {
          NablaF_Y = std::move(cache.QY); // f(Y) already computed Q*Y
          cache.have_QY = false;
        }
        else
        {
          NablaF_Y = problem.Euclidean_gradient(Y);
        }

        // Compute Riemannian gradient from Euclidean gradient
        grad = problem.Riemannian_gradient(Y, NablaF_Y);

        // new point, so any saved P(grad) is out of date
        cache.grad = &grad;
        cache.have_Pg = false;

        // Define linear operator for computing Riemannian Hessian-vector
        // products (cf. eq. (44) in the SE-Sync tech report)
        HessOp = [&problem, &lean](const Matrix &Y, const Matrix &Ydot,
                                   const Matrix &NablaF_Y)
        {
          VARPRO_PROF(hvp);
          if (lean.hvp)
            return problem.leanHessianVectorProduct(Y, NablaF_Y, Ydot);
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
          [&problem, &lean](const Matrix &Y, const Matrix &V, const Matrix &NablaF_Y)
      {
        VARPRO_PROF(retract);
        if (lean.retract)
          return problem.leanRetract(Y, V);
        return problem.retract(Y, V);
      };

      // Euclidean gradient (is passed by reference to QM for caching purposes)
      Matrix NablaF_Y;

      // get preconditioner from problem
      std::optional<
          Optimization::Riemannian::LinearOperator<Matrix, Matrix, Matrix>>
          precon = [&problem, &lean, &cache](const Matrix &Y, const Matrix &Ydot,
                                             const Matrix &NablaF_Y)
      {
        // TNT asks for P(grad) for its stopping test and STPCG asks again for
        // P(r0) with r0 = grad, so give back the saved one (not timed/counted,
        // it is not a solve)
        bool is_grad = lean.pg && cache.grad && sameMatrix(Ydot, *cache.grad);
        if (is_grad && cache.have_Pg)
          return cache.Pg;

        VARPRO_PROF(precond);
        Matrix out = problem.tangent_space_projection(Y, problem.precondition(Ydot));
        if (is_grad)
        {
          cache.Pg = out;
          cache.have_Pg = true;
        }
        return out;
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
      params.reuse_cg_hessian_products = lean.hs; // lean-tnt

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
        if (pc == "chol32" || pc == "chol64")
        {
          auto t0 = std::chrono::steady_clock::now();
          auto chol = std::make_shared<DirectCholPrecon>(problem.getDataMatrix(), pc == "chol32");
          double build_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
          g_precond_build_s = build_s;
          std::cout << "[" << pc << "] mu=" << chol->mu() << " nnz(L)=" << chol->factorNonzeros()
                    << " ordering=" << (chol->orderingUsed() == CHOLMOD_METIS ? "metis" : "amd/other")
                    << " build=" << build_s << " s" << std::endl;
          precon = [&problem, &lean, &cache, chol](const Matrix &Y, const Matrix &Ydot,
                                                   const Matrix &NablaF_Y)
          {
            // same P(grad) reuse as the default preconditioner above
            bool is_grad = lean.pg && cache.grad && sameMatrix(Ydot, *cache.grad);
            if (is_grad && cache.have_Pg)
              return cache.Pg;

            VARPRO_PROF(precond);
            Matrix out = problem.tangent_space_projection(Y, chol->solve(Ydot));
            if (is_grad)
            {
              cache.Pg = out;
              cache.have_Pg = true;
            }
            return out;
          };
          any = true;
        }
        else if (pc == "none")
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
          throw std::invalid_argument("VARPRO_TNT_PRECON must be none, jacobi, chol32, chol64 or default");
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
              [&lean](const Matrix &Y, const Matrix &V1, const Matrix &V2,
                      const Matrix &NablaF_Y) -> Scalar
      {
        if (lean.metric)
          return V1.cwiseProduct(V2).sum(); // same number, no p x p product
        return (V1.transpose() * V2).trace();
      };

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

  double lastPreconditionerBuildSeconds() { return g_precond_build_s; }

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
