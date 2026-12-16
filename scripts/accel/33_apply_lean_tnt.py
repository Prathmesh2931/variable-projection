#!/usr/bin/env python3
"""Lean TNT: remove repeated work inside TNT(Implicit) without changing the method.

Run this AFTER 29_apply_ablation.py (it uses the v8 profiling hooks).

  python3 33_apply_lean_tnt.py --check     # only look for the anchors
  python3 33_apply_lean_tnt.py             # apply (backups: <file>.pre_lean)
  python3 33_apply_lean_tnt.py --repo ~/variable-projection

Nothing changes unless VARPRO_TNT_LEAN is set, so default runs stay the same.

  VARPRO_TNT_LEAN=1 (or all)   turn on everything below
  VARPRO_TNT_LEAN=pg,hs,...    turn on only some parts (for the ablation)

  pg      reuse P(grad): TNT preconditions the gradient for its ||Pg|| stopping
          test, then STPCG preconditions the same gradient again as P(r0).
          After a rejected step it does it once more. Now it is done once per point.
  hs      reuse H*h: STPCG already has H*p_k for every CG direction, so H*h is a
          sum of those. TNT then does not need one more Hess(x, h) for the model
          decrease. (Needs the small change in libs/Optimization below.)
  obj     keep Q*Y from f(Y), so the gradient at an accepted point is not a second
          Schur product.
  hvp     Hessian-vector product on the d x p row blocks directly (no transposed
          copies of Y, grad, V and the result, and no oblique/range work when the
          problem has no range measurements).
  retract retraction with (A A^T)^(-1/2) A from a d x d eigen-decomposition
          instead of a JacobiSVD per pose. Same point as the SVD version.
  metric  inner product as sum(V1 .* V2) instead of trace(V1^T V2)
          (V1^T V2 is a p x p product that we throw away except the diagonal).

Also a preconditioner experiment (separate switch):

  VARPRO_TNT_PRECON=chol32   regularized Cholesky preconditioner built directly
                             with CHOLMOD in single precision (float)
  VARPRO_TNT_PRECON=chol64   the same code in double (fair baseline for chol32)
  benchmark_three_way: --precond chol32 | chol64

  The factor is the data matrix without the pinned last translation, plus mu*I
  with mu = lambda_max / (max_cond - 1), lambda_max from LOBPCG and max_cond = 1e6
  (or VARPRO_REG_CHOLESKY_MAX_COND), same as the normal RegularizedCholesky.
  VARPRO_TNT_CHOL_MU=<value> sets mu directly (experiments only).
  CHOLMOD chooses the ordering (AMD or METIS).
  Its build time is inside the solve time, so Total and t@eps include it.

obj / hvp / retract are only used for plain Stiefel problems with no range
measurements (all our PGO data). Otherwise they quietly fall back to the
normal code.

Files changed:
  include/VarPro/Solver.h        lastPreconditionerBuildSeconds()
  include/VarPro/Problem.h       4 new public methods
  src/Problem.cpp                their code
  src/Solver.cpp                 VARPRO_TNT_LEAN switch + caches in the TNT callbacks,
                                 chol32/chol64 preconditioner
  benchmarks/benchmark_three_way.cpp   --precond chol32|chol64
  libs/Optimization/include/Optimization/LinearAlgebra/IterativeSolvers.h
                                 STPCG gets an optional last argument Hs_out
  libs/Optimization/include/Optimization/Riemannian/TNT.h
                                 TNTParams::reuse_cg_hessian_products (default false)
  (the last two are in the Optimization submodule)
"""
import argparse
import sys
from pathlib import Path

MARK = "lean-tnt"
CHECK_ONLY = False


def die(msg):
    print("[lean] ERROR: " + msg)
    sys.exit(1)


def edit(path: Path, edits, label: str) -> None:
    """Apply (old, new, count) replacements to one file. Skips the file if the
    marker is already there, so running the script twice is fine."""
    if not path.exists():
        die(f"{label}: file not found: {path}")
    text = path.read_text()
    if MARK in text:
        print(f"[lean] {label}: already applied, skipping")
        return
    for old, new, count in edits:
        n = text.count(old)
        if n != count:
            die(f"{label}: anchor found {n} times (expected {count}) in {path}\n"
                f"---- anchor ----\n{old}\n----------------")
        text = text.replace(old, new)
    if CHECK_ONLY:
        print(f"[lean] {label}: anchors ok (check only)")
        return
    backup = path.with_name(path.name + ".pre_lean")
    if not backup.exists():
        backup.write_text(path.read_text())
    path.write_text(text)
    print(f"[lean] {label}: patched {path}")


# ---------------------------------------------------------------- Solver.h
SOLVER_H = [(
    "  const SolverProfile &lastSolverProfile();\n",
    """  const SolverProfile &lastSolverProfile();

  // lean-tnt: seconds spent building the chol32/chol64 preconditioner inside the
  // last solveProblem() call (0 for the other preconditioners)
  double lastPreconditionerBuildSeconds();
""", 1)]

# ---------------------------------------------------------------- Problem.h
PROBLEM_H = [(
    "    Matrix retract(const Matrix &Y, const Matrix &V) const;\n",
    """    Matrix retract(const Matrix &Y, const Matrix &V) const;

    // lean-tnt: faster versions of the TNT kernels (see VARPRO_TNT_LEAN in
    // Solver.cpp). They only handle plain Stiefel with no range measurements;
    // otherwise they just call the normal functions above.
    bool canUseLeanKernels() const;
    // returns f(Y) and also gives back Q*Y (= Euclidean gradient) in QY
    Scalar leanObjective(const Matrix &Y, Matrix &QY) const;
    Matrix leanHessianVectorProduct(const Matrix &Y, const Matrix &NablaF_Y,
                                    const Matrix &Ydot) const;
    Matrix leanRetract(const Matrix &Y, const Matrix &V) const;
""", 1)]

# ---------------------------------------------------------------- Problem.cpp
PROBLEM_CPP = [
    ("#include <Optimization/LinearAlgebra/LOBPCG.h>\n",
     "#include <Optimization/LinearAlgebra/LOBPCG.h>\n"
     "#include <Eigen/Eigenvalues> // lean-tnt (leanRetract)\n"
     "#include <Eigen/SVD>\n", 1),
    ("""  Matrix Problem::retract(const Matrix &Y, const Matrix &V) const
  {
    return projectToManifold(Y + V);
  }
""",
     """  Matrix Problem::retract(const Matrix &Y, const Matrix &V) const
  {
    return projectToManifold(Y + V);
  }

  // ---------------------------------------------------------------------------
  // lean-tnt kernels
  //
  // In the solver the variable is stored as (d*n) x p, so pose i is the d x p
  // row block Y_i = Y.middleRows(i*d, d). The StiefelProduct class works on the
  // transposed p x (d*n) layout, which is why the normal code transposes
  // everything before and after. Here we just work on the row blocks.

  // small fixed-max-size matrix so the per-pose temporaries live on the stack
  using SmallMat = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic, 0, 3, 3>;

  bool Problem::canUseLeanKernels() const
  {
    return !manifolds_.use_scaled_stiefel_ && numRangeMeasurements() == 0;
  }

  Scalar Problem::leanObjective(const Matrix &Y, Matrix &QY) const
  {
    checkUpToDate();
    QY = dataMatrixProduct(Y);
    // 0.5 * trace(Y^T Q Y) without making the p x p matrix
    return 0.5 * Y.cwiseProduct(QY).sum();
  }

  Matrix Problem::leanHessianVectorProduct(const Matrix &Y,
                                           const Matrix &NablaF_Y,
                                           const Matrix &Ydot) const
  {
    if (!canUseLeanKernels())
      return Riemannian_Hessian_vector_product(Y, NablaF_Y, Ydot);

    Matrix H = dataMatrixProduct(Ydot);

    // Same formula as Riemannian_Hessian_vector_product, written per row block.
    // With G = NablaF_Y and V = Ydot, for every pose i:
    //   S_i   = sym(Y_i G_i^T)                (d x d)
    //   W_i   = (Q V)_i - S_i V_i
    //   out_i = W_i - sym(W_i Y_i^T) Y_i      (projection onto the tangent space)
    // Rows after the rotations (translations in Explicit) are left as they are,
    // like in the original function.
    const int d = dim_;
    SmallMat S(d, d), T(d, d);
    for (int i = 0; i < numPoses(); ++i)
    {
      const auto Yi = Y.middleRows(i * d, d);
      auto Hi = H.middleRows(i * d, d);

      S.noalias() = Yi * NablaF_Y.middleRows(i * d, d).transpose();
      S = (0.5 * (S + S.transpose())).eval();
      Hi.noalias() -= S * Ydot.middleRows(i * d, d);

      T.noalias() = Hi * Yi.transpose();
      T = (0.5 * (T + T.transpose())).eval();
      Hi.noalias() -= T * Yi;
    }
    return H;
  }

  Matrix Problem::leanRetract(const Matrix &Y, const Matrix &V) const
  {
    if (!canUseLeanKernels())
      return retract(Y, V);

    Matrix X = Y + V;

    // Closest point on St(d, p) to a d x p block A is (A A^T)^(-1/2) A.
    // This is exactly U V^T from the thin SVD A = U S V^T, but we only need the
    // eigen-decomposition of the d x d matrix A A^T.
    // After a retraction step A A^T = I + V_i V_i^T, so it is never close to
    // singular. We still keep the SVD as a backup just in case.
    const int d = dim_;
    SmallMat AAt(d, d), W(d, d);
    Eigen::SelfAdjointEigenSolver<SmallMat> eig(d);
    for (int i = 0; i < numPoses(); ++i)
    {
      auto Ai = X.middleRows(i * d, d);
      AAt.noalias() = Ai * Ai.transpose();
      eig.compute(AAt);
      const auto &lam = eig.eigenvalues();

      if (eig.info() != Eigen::Success || lam.minCoeff() <= 1e-10 * lam.maxCoeff())
      {
        Eigen::JacobiSVD<Matrix> svd(Matrix(Ai), Eigen::ComputeThinU | Eigen::ComputeThinV);
        Ai = svd.matrixU() * svd.matrixV().transpose();
        continue;
      }

      W.noalias() = eig.eigenvectors() * lam.cwiseSqrt().cwiseInverse().asDiagonal() *
                    eig.eigenvectors().transpose();
      Ai = (W * Ai).eval();
    }
    return X;
  }
""", 1),
]

# ---------------------------------------------------------------- Solver.cpp
SOLVER_CPP = [
    ("""#include <Optimization/Riemannian/TNT.h>
""",
     """#include <Optimization/Riemannian/TNT.h>

// lean-tnt: chol32 / chol64 preconditioner talks to CHOLMOD directly
#include <Optimization/LinearAlgebra/LOBPCG.h>
#include <cholmod.h>
#include <cstring>
#include <memory>
#include <vector>
""", 1),
    # option parsing, next to the v8 envKnob helper
    ("""      value = std::atof(s);
      return true;
    }
""",
     """      value = std::atof(s);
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
""", 1),

    # read the options and set up the cache before the callbacks
    ("""      // objective function
      Optimization::Objective<Matrix, Scalar, Matrix> f =
          [&problem](const Matrix &Y, const Matrix &NablaF_Y)
      {
        VARPRO_PROF(objective);
        return problem.evaluateObjective(Y);
      };
""",
     """      // lean-tnt switches (all off unless VARPRO_TNT_LEAN is set)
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
""", 1),

    # gradient: reuse Q*Y, reset the P(grad) cache, pick the HVP
    ("""      Optimization::Riemannian::QuadraticModel<Matrix, Matrix, Matrix> QM =
          [&problem](const Matrix &Y, Matrix &grad,""",
     """      Optimization::Riemannian::QuadraticModel<Matrix, Matrix, Matrix> QM =
          [&problem, &lean, &cache](const Matrix &Y, Matrix &grad,""", 1),
    ("""        VARPRO_PROF(gradient);
        NablaF_Y = problem.Euclidean_gradient(Y);
""",
     """        VARPRO_PROF(gradient);
        if (lean.obj && cache.have_QY && sameMatrix(cache.Y, Y))
        {
          NablaF_Y = std::move(cache.QY); // f(Y) already computed Q*Y
          cache.have_QY = false;
        }
        else
        {
          NablaF_Y = problem.Euclidean_gradient(Y);
        }
""", 1),
    ("""        grad = problem.Riemannian_gradient(Y, NablaF_Y);
""",
     """        grad = problem.Riemannian_gradient(Y, NablaF_Y);

        // new point, so any saved P(grad) is out of date
        cache.grad = &grad;
        cache.have_Pg = false;
""", 1),
    ("""        HessOp = [&problem](const Matrix &Y, const Matrix &Ydot,
                            const Matrix &NablaF_Y)
        {
          VARPRO_PROF(hvp);
          return problem.Riemannian_Hessian_vector_product(Y, NablaF_Y, Ydot);
        };""",
     """        HessOp = [&problem, &lean](const Matrix &Y, const Matrix &Ydot,
                                   const Matrix &NablaF_Y)
        {
          VARPRO_PROF(hvp);
          if (lean.hvp)
            return problem.leanHessianVectorProduct(Y, NablaF_Y, Ydot);
          return problem.Riemannian_Hessian_vector_product(Y, NablaF_Y, Ydot);
        };""", 1),

    # retraction
    ("""          [&problem](const Matrix &Y, const Matrix &V, const Matrix &NablaF_Y)
      {
        VARPRO_PROF(retract);
        return problem.retract(Y, V);
      };""",
     """          [&problem, &lean](const Matrix &Y, const Matrix &V, const Matrix &NablaF_Y)
      {
        VARPRO_PROF(retract);
        if (lean.retract)
          return problem.leanRetract(Y, V);
        return problem.retract(Y, V);
      };""", 1),

    # preconditioner: answer P(grad) from the cache
    ("""          precon = [&problem](const Matrix &Y, const Matrix &Ydot,
                              const Matrix &NablaF_Y)
      {
        VARPRO_PROF(precond);
        return problem.tangent_space_projection(Y, problem.precondition(Ydot));
      };""",
     """          precon = [&problem, &lean, &cache](const Matrix &Y, const Matrix &Ydot,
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
      };""", 1),

    # chol32 / chol64 preconditioner option (next to v8's none/jacobi)
    ("""        if (pc == "none")
""",
     """        if (pc == "chol32" || pc == "chol64")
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
""", 1),
    ("""          throw std::invalid_argument("VARPRO_TNT_PRECON must be none, jacobi or default");""",
     """          throw std::invalid_argument("VARPRO_TNT_PRECON must be none, jacobi, chol32, chol64 or default");""", 1),

    ("""  const SolverProfile &lastSolverProfile() { return g_prof; }
""",
     """  const SolverProfile &lastSolverProfile() { return g_prof; }

  double lastPreconditionerBuildSeconds() { return g_precond_build_s; }
""", 1),

    # H*h reuse is a TNT parameter
    ("""      params.log_iterates = false;
""",
     """      params.log_iterates = false;
      params.reuse_cg_hessian_products = lean.hs; // lean-tnt
""", 1),

    # metric
    ("""          metric =
              [](const Matrix &Y, const Matrix &V1, const Matrix &V2,
                 const Matrix &NablaF_Y)
      { return (V1.transpose() * V2).trace(); };""",
     """          metric =
              [&lean](const Matrix &Y, const Matrix &V1, const Matrix &V2,
                      const Matrix &NablaF_Y) -> Scalar
      {
        if (lean.metric)
          return V1.cwiseProduct(V2).sum(); // same number, no p x p product
        return (V1.transpose() * V2).trace();
      };""", 1),
]

# ---------------------------------------------------------------- benchmark_three_way.cpp
BENCH = [
    # the solver name goes into the CSV, so no comma in it (v8 wrote
    # "TNT(Implicit,block)" and every later column moved one place)
    ("""(g_precond == "regchol" ? std::string() : "," + g_precond)""",
     """(g_precond == "regchol" ? std::string() : "+" + g_precond)""", 1),
    ("""  const bool in_solver = g_precond == "jacobi" || g_precond == "none";
""",
     """  // lean-tnt: chol32/chol64 are also built inside Solver.cpp
  const bool in_solver = g_precond == "jacobi" || g_precond == "none" ||
                         g_precond == "chol32" || g_precond == "chol64";
""", 1),
    ("""  auto res = VarPro::solveProblem(prob, padForFormulation(prob, x0), false);
  r.solve_s = secSince(t1);
""",
     """  auto res = VarPro::solveProblem(prob, padForFormulation(prob, x0), false);
  r.solve_s = secSince(t1);
  // lean-tnt: chol32/chol64 build their factor inside solveProblem. Count it as
  // setup (where regchol's factor is) so Total and t@eps stay comparable.
  const double pc_build = VarPro::lastPreconditionerBuildSeconds();
  r.setup_s += pc_build;
  r.solve_s -= pc_build;
""", 1),
    ("""    std::cerr << "--precond must be regchol, block, jacobi or none\\n";""",
     """    std::cerr << "--precond must be regchol, block, jacobi, none, chol32 or chol64\\n";""", 1),
]


# ------------------------------------------------- Optimization: IterativeSolvers.h
STPCG_H = [
    # new optional last argument
    ("""    const std::optional<STPCGUserFunction<Vector, Multiplier, Scalar, Args...>>
        &user_function = std::nullopt,
    Scalar epsilon = 1e-8) {
""",
     """    const std::optional<STPCGUserFunction<Vector, Multiplier, Scalar, Args...>>
        &user_function = std::nullopt,
    Scalar epsilon = 1e-8, Vector *Hs_out = nullptr) {
  // lean-tnt: if Hs_out is given, it gets H*s for the returned step s. We build
  // it from the H*p_k products the loop computes anyway, so it costs no extra
  // operator calls (the caller can skip its own H*s for the model decrease).
""", 1),
    ("""  Vector s_k = 0 * g; // s_k and g must have the same dimensions
""",
     """  Vector s_k = 0 * g; // s_k and g must have the same dimensions

  // running H*s_k (only kept if the caller asked for it)
  Vector Hs_k;
  if (Hs_out)
    Hs_k = 0 * g;
""", 1),
    # kernel branch: H*p_k is ~0 here (that is the test), so H*s does not change
    ("""      update_step_M_norm = Delta;

      s_k += sigma_k * p_k;
      return s_k;
""",
     """      update_step_M_norm = Delta;

      s_k += sigma_k * p_k;
      if (Hs_out)
        *Hs_out = Hs_k; // H*p_k is ~0 here, so H*s did not change
      return s_k;
""", 1),
    # negative curvature / boundary
    ("""      update_step_M_norm = Delta;
      s_k += sigma_k * p_k;
      return s_k;
""",
     """      update_step_M_norm = Delta;
      s_k += sigma_k * p_k;
      if (Hs_out)
        *Hs_out = Hs_k + sigma_k * Hp_k;
      return s_k;
""", 1),
    ("""    s_k = s_k + alpha_k * p_k;
""",
     """    s_k = s_k + alpha_k * p_k;
    if (Hs_out)
      Hs_k += alpha_k * Hp_k;
""", 1),
    ("""  update_step_M_norm = sqrt(sk_M_2);
  return s_k;
}
""",
     """  update_step_M_norm = sqrt(sk_M_2);
  if (Hs_out)
    *Hs_out = Hs_k;
  return s_k;
}
""", 1),
]

# ------------------------------------------------- Optimization: TNT.h
TNT_H = [
    ("""      Scalar theta = .5;
""",
     """      Scalar theta = .5;

      /** lean-tnt: if true, STPCG also returns H*h (it is a sum of the H*p
       * products CG already computed) and TNT uses it for the predicted model
       * decrease, instead of one more Hess(x, h) call per iteration. */
      bool reuse_cg_hessian_products = false;
""", 1),
    ("""        Tangent h = Optimization::LinearAlgebra::STPCG<Tangent, MultiplierType,
                                                       Scalar, Args...>(
            grad, H, inner_product, args..., h_M_norm, inner_iterations, Delta,
            params.max_TPCG_iterations, params.kappa_fgr, params.theta, Pop);
""",
     """        Tangent Hh; // H*h from STPCG (only filled when reuse_cg_hessian_products)
        Tangent h = Optimization::LinearAlgebra::STPCG<Tangent, MultiplierType,
                                                       Scalar, Args...>(
            grad, H, inner_product, args..., h_M_norm, inner_iterations, Delta,
            params.max_TPCG_iterations, params.kappa_fgr, params.theta, Pop,
            std::nullopt, std::nullopt, Scalar(1e-8),
            params.reuse_cg_hessian_products ? &Hh : nullptr);
""", 1),
    ("""        Scalar dm = -metric(x, grad, h, args...) -
                    .5 * metric(x, h, Hess(x, h, args...), args...);
""",
     """        Scalar dm;
        if (params.reuse_cg_hessian_products)
          dm = -metric(x, grad, h, args...) - .5 * metric(x, h, Hh, args...);
        else
          dm = -metric(x, grad, h, args...) -
               .5 * metric(x, h, Hess(x, h, args...), args...);
""", 1),
]


def main():
    global CHECK_ONLY
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=str(Path.home() / "variable-projection"))
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    CHECK_ONLY = a.check
    repo = Path(a.repo).expanduser()

    solver = (repo / "src/Solver.cpp").read_text()
    if "v8-ablation" not in solver:
        die("run 29_apply_ablation.py first (src/Solver.cpp has no v8 changes)")

    opt = repo / "libs/Optimization/include/Optimization"
    edit(repo / "include/VarPro/Solver.h", SOLVER_H, "Solver.h")
    edit(repo / "include/VarPro/Problem.h", PROBLEM_H, "Problem.h")
    edit(repo / "src/Problem.cpp", PROBLEM_CPP, "Problem.cpp")
    edit(repo / "src/Solver.cpp", SOLVER_CPP, "Solver.cpp")
    edit(repo / "benchmarks/benchmark_three_way.cpp", BENCH, "benchmark_three_way.cpp")
    edit(opt / "LinearAlgebra/IterativeSolvers.h", STPCG_H, "IterativeSolvers.h (submodule)")
    edit(opt / "Riemannian/TNT.h", TNT_H, "TNT.h (submodule)")
    if not CHECK_ONLY:
        print("[lean] done. Rebuild, then run e.g.\n"
              "  VARPRO_TNT_LEAN=1 ./build/bin/benchmark_three_way --dataset grid3D.g2o "
              "--solvers tnt --profile")


if __name__ == "__main__":
    main()
