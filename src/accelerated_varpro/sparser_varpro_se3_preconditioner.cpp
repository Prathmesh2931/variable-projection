#include "cora_symforce/sparser_varpro_se3_preconditioner.hpp"

#include <Eigen/SparseCholesky>
#include <Eigen/IterativeLinearSolvers>

#ifdef CORA_HAS_CHOLMOD
#include <cholmod.h>
#endif

#include <algorithm>
#include <chrono>  // accel-setup-v9
#include <cstdlib>
#include <iostream>
#include <cstring>
#include <cstdlib>
#include <iostream>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace cora_symforce {

namespace {
// accel-setup-v9: small helpers for the setup timers and switches
bool setupEnvFlag(const char* name, bool default_value) {
    const char* s = std::getenv(name);
    if (s == nullptr || *s == '\0') return default_value;
    return std::atoi(s) != 0;
}

// Prints how long each setup step took (only with ACCEL_VARPRO_PROFILE=1).
// lap() prints the time since the previous lap.
struct SetupLapTimer {
    const char* tag;
    bool on;
    std::chrono::steady_clock::time_point last;

    explicit SetupLapTimer(const char* t)
        : tag(t),
          on(setupEnvFlag("ACCEL_VARPRO_PROFILE", false)),
          last(std::chrono::steady_clock::now()) {}

    void lap(const char* what) {
        const auto now = std::chrono::steady_clock::now();
        if (on) {
            std::cout << "[setup:" << tag << "] " << what << " "
                      << std::chrono::duration<double, std::milli>(now - last).count()
                      << " ms" << std::endl;
        }
        last = now;
    }
};
}  // namespace

#ifdef CORA_HAS_CHOLMOD
struct CholmodFactorHolder {
    cholmod_common cm{};
    cholmod_factor* factor = nullptr;
    bool initialized = false;

    CholmodFactorHolder() {
        cholmod_start(&cm);
        cm.nmethods = 1;
        cm.method[0].ordering = CHOLMOD_AMD;
        cm.supernodal = CHOLMOD_AUTO;
        initialized = true;
    }

    ~CholmodFactorHolder() {
        if (initialized) {
            if (factor != nullptr) {
                cholmod_free_factor(&factor, &cm);
            }
            cholmod_finish(&cm);
        }
    }

    CholmodFactorHolder(const CholmodFactorHolder&) = delete;
    CholmodFactorHolder& operator=(const CholmodFactorHolder&) = delete;
};

struct CholmodSolveWorkspace {
    struct RankSlot {
        int rows = 0;
        int cols = 0;
        int dtype = CHOLMOD_DOUBLE;  // CHOLMOD_SINGLE for the float factor
        cholmod_dense* B = nullptr;
        cholmod_dense* X = nullptr;
        cholmod_dense* Ywork = nullptr;
        cholmod_dense* Ework = nullptr;
    };

    cholmod_common cm{};
    RankSlot slots[3]{};  // D = 3, 4, 5
    bool initialized = false;

    CholmodSolveWorkspace() {
        cholmod_start(&cm);
        initialized = true;
    }

    ~CholmodSolveWorkspace() {
        if (initialized) {
            for (int i = 0; i < 3; ++i) {
                if (slots[i].B != nullptr) cholmod_free_dense(&slots[i].B, &cm);
                if (slots[i].X != nullptr) cholmod_free_dense(&slots[i].X, &cm);
                if (slots[i].Ywork != nullptr) cholmod_free_dense(&slots[i].Ywork, &cm);
                if (slots[i].Ework != nullptr) cholmod_free_dense(&slots[i].Ework, &cm);
            }
            cholmod_finish(&cm);
        }
    }

    RankSlot& acquire(int nfull, int D, int dtype = CHOLMOD_DOUBLE) {
        RankSlot& s = slots[D - 3];
        if (s.B == nullptr || s.rows != nfull || s.cols != D || s.dtype != dtype) {
            if (s.B != nullptr) cholmod_free_dense(&s.B, &cm);
            if (s.X != nullptr) cholmod_free_dense(&s.X, &cm);
            if (s.Ywork != nullptr) cholmod_free_dense(&s.Ywork, &cm);
            if (s.Ework != nullptr) cholmod_free_dense(&s.Ework, &cm);
            s.rows = nfull;
            s.cols = D;
            s.dtype = dtype;
            s.B = cholmod_allocate_dense(
                static_cast<std::size_t>(nfull),
                static_cast<std::size_t>(D),
                static_cast<std::size_t>(nfull),
                CHOLMOD_REAL + dtype,  // xtype + dtype (CHOLMOD 5 style)
                &cm);
        }
        return s;
    }

    CholmodSolveWorkspace(const CholmodSolveWorkspace&) = delete;
    CholmodSolveWorkspace& operator=(const CholmodSolveWorkspace&) = delete;
};
#else
struct CholmodFactorHolder {};
struct CholmodSolveWorkspace {};
#endif

Eigen::VectorXd
SparserSE3RegularizedCholeskyPreconditioner::apply(
    const Eigen::VectorXd& rhs) const {

    SparserSE3PreconditionerWorkspace workspace;
    workspace.resize(full_dimension);

    return apply(rhs, workspace);
}


Eigen::VectorXd
SparserSE3RegularizedCholeskyPreconditioner::apply(
    const Eigen::VectorXd& rhs,
    SparserSE3PreconditionerWorkspace& workspace) const {

    if (rhs.size() != constrained_dimension) {
        throw std::invalid_argument(
            "SE3 preconditioner: incorrect reduced RHS dimension.");
    }

    if (!rhs.allFinite()) {
        throw std::invalid_argument(
            "SE3 preconditioner: non-finite RHS.");
    }

    if (constrained_dimension <= 0 ||
        full_dimension < constrained_dimension ||
        L.rows() != full_dimension ||
        L.cols() != full_dimension ||
        Lt.rows() != full_dimension ||
        Lt.cols() != full_dimension ||
        permutation.size() != full_dimension) {

        throw std::logic_error(
            "SE3 preconditioner: factorization is not initialized.");
    }

    if (workspace.padded_rhs.size() != full_dimension ||
        workspace.forward.size() != full_dimension ||
        workspace.backward.size() != full_dimension ||
        workspace.full_solution.size() != full_dimension) {

        throw std::logic_error(
            "SE3 preconditioner: workspace has incorrect dimensions.");
    }

    // Bottom-padding: [rhs_reduced; 0].
    workspace.padded_rhs.setZero();
    workspace.padded_rhs.head(constrained_dimension) = rhs;

    // P Q_mu P^T = L L^T.
    //
    // Reuse all full-dimensional vectors and perform triangular
    // solves in place, avoiding temporary solve-result vectors.

    workspace.forward =
        permutation * workspace.padded_rhs;

    L.triangularView<Eigen::Lower>().solveInPlace(
        workspace.forward);

    workspace.backward = workspace.forward;

    Lt.triangularView<Eigen::Upper>().solveInPlace(
        workspace.backward);

    workspace.full_solution =
        permutation.transpose() * workspace.backward;

    if (!workspace.full_solution.allFinite()) {
        throw std::runtime_error(
            "SE3 preconditioner: non-finite solution.");
    }

    // The reduced result is the rotational part of the full solution.
    // This returned vector is still allocated by the existing API.
    return workspace.full_solution.head(constrained_dimension);
}


SparserSE3RegularizedCholeskyPreconditioner
buildSparserSE3RegularizedCholeskyPreconditioner(
    const SparserSE3ReducedProblem& problem,
    double max_condition_number) {

    using SparseMatrix =
        SparserSE3RegularizedCholeskyPreconditioner::SparseMatrix;

    using StorageIndex =
        SparserSE3RegularizedCholeskyPreconditioner::StorageIndex;

    using Triplet = Eigen::Triplet<double, StorageIndex>;

    if (!(max_condition_number > 1.0) ||
        !std::isfinite(max_condition_number)) {

        throw std::invalid_argument(
            "SE3 preconditioner: condition-number target must exceed one.");
    }

    const SparseMatrix& Ac = problem.Ac;

    // Reconstruct Af from the translation factorization.
    // Af = C R.
    SparseMatrix Af =
        problem.translation.C * problem.translation.R;

    if (Ac.rows() <= 0 ||
        Ac.rows() != Af.rows() ||
        Ac.cols() <= 0 ||
        Af.cols() <= 0) {

        throw std::invalid_argument(
            "SE3 preconditioner: inconsistent Ac/Af dimensions.");
    }

    const int nc = static_cast<int>(Ac.cols());
    const int nf = static_cast<int>(Af.cols());
    const int nfull = nc + nf;

    // Construct A = [Ac Af].
    std::vector<Triplet> triplets;

    triplets.reserve(
        static_cast<std::size_t>(
            Ac.nonZeros() + Af.nonZeros()));

    for (StorageIndex outer = 0;
         outer < Ac.outerSize();
         ++outer) {

        for (SparseMatrix::InnerIterator it(Ac, outer);
             it; ++it) {

            triplets.emplace_back(
                it.row(), it.col(), it.value());
        }
    }

    for (StorageIndex outer = 0;
         outer < Af.outerSize();
         ++outer) {

        for (SparseMatrix::InnerIterator it(Af, outer);
             it; ++it) {

            triplets.emplace_back(
                it.row(), nc + it.col(), it.value());
        }
    }

    SparseMatrix A(Ac.rows(), nfull);

    A.setFromTriplets(
        triplets.begin(), triplets.end());

    A.makeCompressed();

    // Q = A^T A.
    SparseMatrix Q = A.transpose() * A;

    // Ensure numerical symmetry.
    SparseMatrix Qt = Q.transpose();

    Q = Q + Qt;
    Q *= 0.5;

    Q.makeCompressed();

    // Gershgorin bound on the largest eigenvalue.
    Eigen::VectorXd row_sums =
        Eigen::VectorXd::Zero(Q.rows());

    for (StorageIndex outer = 0;
         outer < Q.outerSize();
         ++outer) {

        for (SparseMatrix::InnerIterator it(Q, outer);
             it; ++it) {

            row_sums(it.row()) += std::abs(it.value());
        }
    }

    const double spectral_bound =
        row_sums.size() == 0
            ? 0.0
            : row_sums.maxCoeff();

    if (!std::isfinite(spectral_bound) ||
        spectral_bound < 0.0) {

        throw std::runtime_error(
            "SE3 preconditioner: invalid spectral bound.");
    }

    // Select a target strictly between 1 and the requested
    // condition-number limit.
    const double target =
        1.0 + 0.9 * (max_condition_number - 1.0);

    const double scale_floor =
        std::numeric_limits<double>::epsilon() *
        std::max(1.0, spectral_bound);

    const double mu = std::max(
        spectral_bound / (target - 1.0),
        scale_floor);

    if (!(mu > 0.0) || !std::isfinite(mu)) {
        throw std::runtime_error(
            "SE3 preconditioner: invalid regularization.");
    }

    // Q_mu = Q + mu I.
    for (int i = 0; i < nfull; ++i) {
        Q.coeffRef(i, i) += mu;
    }

    Q.makeCompressed();

    Eigen::SimplicialLLT<
        SparseMatrix,
        Eigen::Lower,
        Eigen::AMDOrdering<StorageIndex>> solver;

    solver.compute(Q);

    if (solver.info() != Eigen::Success) {
        throw std::runtime_error(
            "SE3 preconditioner: sparse Cholesky factorization failed.");
    }

    SparserSE3RegularizedCholeskyPreconditioner result;

    result.L = solver.matrixL();
    result.Lt = result.L.transpose();
    result.permutation = solver.permutationP();

    result.constrained_dimension = nc;
    result.full_dimension = nfull;

    result.regularization = mu;
    result.spectral_upper_bound = spectral_bound;

    result.condition_number_upper_bound =
        (spectral_bound + mu) / mu;

    return result;
}

Eigen::VectorXd
SparserSE3RowGroupedCholeskyPreconditioner::apply(
    const Eigen::VectorXd& rhs) const {

    SparserSE3RowGroupedPreconditionerWorkspace workspace;
    workspace.resize(full_row_dimension);
    return apply(rhs, workspace);
}

namespace {

inline void solveLowerRowMajor3(
    const SparserSE3ReducedProblem::SparseMatrix& L,
    Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>& X) {
    const int n = static_cast<int>(L.cols());
    double* x_ptr = X.data();
    for (int j = 0; j < n; ++j) {
        double* xj = x_ptr + 3 * j;
        SparserSE3ReducedProblem::SparseMatrix::InnerIterator it(L, j);
        double diag = 0.0;
        if (it && it.row() == j) {
            diag = it.value();
            ++it;
        } else {
            for (SparserSE3ReducedProblem::SparseMatrix::InnerIterator scan(L, j); scan; ++scan) {
                if (scan.row() == j) {
                    diag = scan.value();
                    break;
                }
            }
        }
        const double inv_diag = 1.0 / diag;
        const double xj0 = xj[0] * inv_diag;
        const double xj1 = xj[1] * inv_diag;
        const double xj2 = xj[2] * inv_diag;
        xj[0] = xj0;
        xj[1] = xj1;
        xj[2] = xj2;

        for (; it; ++it) {
            const int i = it.row();
            if (i == j) continue;
            const double v = it.value();
            double* xi = x_ptr + 3 * i;
            xi[0] -= v * xj0;
            xi[1] -= v * xj1;
            xi[2] -= v * xj2;
        }
    }
}

inline void solveUpperFromLowerTransposeRowMajor3(
    const SparserSE3ReducedProblem::SparseMatrix& L,
    Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>& X) {
    const int n = static_cast<int>(L.cols());
    double* x_ptr = X.data();
    for (int j = n - 1; j >= 0; --j) {
        double* xj = x_ptr + 3 * j;
        double s0 = xj[0];
        double s1 = xj[1];
        double s2 = xj[2];
        double diag = 0.0;
        SparserSE3ReducedProblem::SparseMatrix::InnerIterator it(L, j);
        if (it && it.row() == j) {
            diag = it.value();
            ++it;
        }
        for (; it; ++it) {
            const int i = it.row();
            const double v = it.value();
            if (i == j) {
                diag = v;
            } else {
                const double* xi = x_ptr + 3 * i;
                s0 -= v * xi[0];
                s1 -= v * xi[1];
                s2 -= v * xi[2];
            }
        }
        const double inv_diag = 1.0 / diag;
        xj[0] = s0 * inv_diag;
        xj[1] = s1 * inv_diag;
        xj[2] = s2 * inv_diag;
    }
}

}  // namespace

Eigen::VectorXd
SparserSE3RowGroupedCholeskyPreconditioner::apply(
    const Eigen::VectorXd& rhs,
    SparserSE3RowGroupedPreconditionerWorkspace& workspace) const {

    using RowMatrix3 = SparserSE3RowGroupedPreconditionerWorkspace::RowMatrix3;

    const int expected_rhs = 3 * constrained_row_dimension;
    if (rhs.size() != expected_rhs) {
        throw std::invalid_argument(
            "SE3 row-grouped preconditioner: incorrect reduced RHS dimension.");
    }

    if (!rhs.allFinite()) {
        throw std::invalid_argument(
            "SE3 row-grouped preconditioner: non-finite RHS.");
    }

    if (uses_cholmod) {
        return applyRankD(rhs, workspace, 3);
    }

    if (num_poses <= 0 ||
        constrained_row_dimension != 3 * num_poses ||
        full_row_dimension != 4 * num_poses ||
        L_bar.rows() != full_row_dimension ||
        L_bar.cols() != full_row_dimension ||
        Lt_bar.rows() != full_row_dimension ||
        Lt_bar.cols() != full_row_dimension ||
        permutation_bar.size() != full_row_dimension) {
        throw std::logic_error(
            "SE3 row-grouped preconditioner: factorization is not initialized.");
    }

    if (workspace.padded_rhs_bar.rows() != full_row_dimension ||
        workspace.work_bar.rows() != full_row_dimension ||
        workspace.full_solution_bar.rows() != full_row_dimension) {
        throw std::logic_error(
            "SE3 row-grouped preconditioner: workspace has incorrect dimensions.");
    }

    // Zero-copy RowMajor map: [RHS_bar (3N x 3); 0 (N x 3)].
    workspace.padded_rhs_bar.topRows(constrained_row_dimension) =
        Eigen::Map<const RowMatrix3>(rhs.data(), constrained_row_dimension, 3);
    workspace.padded_rhs_bar.bottomRows(num_poses).setZero();

    // Single-pass CSC forward & backward triangular solves on RowMajor 3-RHS.
    workspace.work_bar = permutation_bar * workspace.padded_rhs_bar;
    if (scale_bar.size() == full_row_dimension) {
        workspace.work_bar.array().colwise() *= scale_bar.array();
    }
    solveLowerRowMajor3(L_bar, workspace.work_bar);
    solveUpperFromLowerTransposeRowMajor3(L_bar, workspace.work_bar);
    if (scale_bar.size() == full_row_dimension) {
        workspace.work_bar.array().colwise() *= scale_bar.array();
    }
    workspace.full_solution_bar = permutation_bar.transpose() * workspace.work_bar;

    if (!workspace.full_solution_bar.allFinite()) {
        throw std::runtime_error(
            "SE3 row-grouped preconditioner: non-finite solution.");
    }

    Eigen::VectorXd out(expected_rhs);
    Eigen::Map<RowMatrix3>(out.data(), constrained_row_dimension, 3) =
        workspace.full_solution_bar.topRows(constrained_row_dimension);

    return out;
}

SparserSE3RowGroupedCholeskyPreconditioner
buildSparserSE3RowGroupedCholeskyPreconditioner(
    const SparserSE3ReducedProblem& problem,
    double max_condition_number,
    SparserSE3PreconditionerBackendMode backend_mode,
    long long cholmod_lnz_threshold,
    double ic0_initial_shift) {

    using SparseMatrix =
        SparserSE3RowGroupedCholeskyPreconditioner::SparseMatrix;
    using StorageIndex =
        SparserSE3RowGroupedCholeskyPreconditioner::StorageIndex;
    using Triplet = Eigen::Triplet<double, StorageIndex>;

    if (!(max_condition_number > 1.0) ||
        !std::isfinite(max_condition_number)) {
        throw std::invalid_argument(
            "SE3 row-grouped preconditioner: condition-number target must exceed one.");
    }

    SetupLapTimer timer("precond");
    const SparseMatrix& Ac = problem.Ac;
    const SparseMatrix Af = problem.translation.C * problem.translation.R;
    timer.lap("Af = C*R");
    const int n = problem.translation.num_poses;
    const int m = problem.translation.num_edges;

    if (n <= 0 || m <= 0 ||
        Ac.rows() != 12 * m || Af.rows() != 12 * m ||
        Ac.cols() != 9 * n || Af.cols() != 3 * n) {
        throw std::invalid_argument(
            "SE3 row-grouped preconditioner: inconsistent Ac/Af dimensions.");
    }

    const int nc_bar = 3 * n;
    const int nf_bar = n;
    const int nfull_bar = 4 * n;
    const int nrows_bar = 4 * m;

    // Extract single-axis row-grouped A_bar (4M x 4N) from r=0 slice of [Ac Af].
    std::vector<Triplet> triplets;
    triplets.reserve(static_cast<std::size_t>((Ac.nonZeros() + Af.nonZeros()) / 3 + 1));

    for (int col_bar = 0; col_bar < nc_bar; ++col_bar) {
        const int col0 = 3 * col_bar;
        for (SparseMatrix::InnerIterator it(Ac, col0); it; ++it) {
            if (it.row() % 3 == 0) {
                triplets.emplace_back(
                    static_cast<StorageIndex>(it.row() / 3),
                    static_cast<StorageIndex>(col_bar),
                    it.value());
            }
        }
    }

    for (int pose = 0; pose < nf_bar; ++pose) {
        const int col0 = 3 * pose;
        for (SparseMatrix::InnerIterator it(Af, col0); it; ++it) {
            if (it.row() % 3 == 0) {
                triplets.emplace_back(
                    static_cast<StorageIndex>(it.row() / 3),
                    static_cast<StorageIndex>(nc_bar + pose),
                    it.value());
            }
        }
    }

    SparseMatrix A_bar(nrows_bar, nfull_bar);
    A_bar.setFromTriplets(triplets.begin(), triplets.end());
    A_bar.makeCompressed();
    timer.lap("A_bar extraction");

    const bool setup_fast = setupEnvFlag("ACCEL_VARPRO_SETUP_FAST", true);
    const bool use_float = setupEnvFlag("ACCEL_VARPRO_PRECOND_FLOAT", false);

    // M_bar = A_bar^T A_bar (4N x 4N).
    SparseMatrix M_bar = A_bar.transpose() * A_bar;
    timer.lap("M_bar = A_bar^T A_bar");
    if (!setup_fast) {
        // A^T A is symmetric already and the factorizations below only read one
        // triangle, so this is only kept to get the old numbers back
        SparseMatrix Mt_bar = M_bar.transpose();
        M_bar = M_bar + Mt_bar;
        M_bar *= 0.5;
    }
    M_bar.makeCompressed();
    timer.lap(setup_fast ? "symmetrize (skipped)" : "symmetrize");

    // Exact same Gershgorin bound as full 12N matrix.
    Eigen::VectorXd row_sums = Eigen::VectorXd::Zero(nfull_bar);
    for (StorageIndex outer = 0; outer < M_bar.outerSize(); ++outer) {
        for (SparseMatrix::InnerIterator it(M_bar, outer); it; ++it) {
            row_sums(it.row()) += std::abs(it.value());
        }
    }

    const double spectral_bound =
        row_sums.size() == 0 ? 0.0 : row_sums.maxCoeff();

    if (!std::isfinite(spectral_bound) || spectral_bound < 0.0) {
        throw std::runtime_error(
            "SE3 row-grouped preconditioner: invalid spectral bound.");
    }

    const double target = 1.0 + 0.9 * (max_condition_number - 1.0);
    const double scale_floor =
        std::numeric_limits<double>::epsilon() * std::max(1.0, spectral_bound);
    const double mu = std::max(spectral_bound / (target - 1.0), scale_floor);

    if (!(mu > 0.0) || !std::isfinite(mu)) {
        throw std::runtime_error(
            "SE3 row-grouped preconditioner: invalid regularization.");
    }

    for (int i = 0; i < nfull_bar; ++i) {
        M_bar.coeffRef(i, i) += mu;
    }
    M_bar.makeCompressed();
    timer.lap("Gershgorin bound + mu");

    SparserSE3RowGroupedCholeskyPreconditioner result;
    bool factored_without_simplicial = false;

    if (backend_mode == SparserSE3PreconditionerBackendMode::ForceIC0) {
        Eigen::IncompleteCholesky<
            double,
            Eigen::Lower,
            Eigen::AMDOrdering<StorageIndex>> ic0;
        ic0.setInitialShift(ic0_initial_shift);
        ic0.compute(M_bar);
        if (ic0.info() != Eigen::Success) {
            throw std::runtime_error(
                "SE3 row-grouped preconditioner: IC(0) factorization failed.");
        }
        result.L_bar = ic0.matrixL();
        result.Lt_bar = result.L_bar.transpose();
        result.permutation_bar = ic0.permutationP();
        result.scale_bar = ic0.scalingS();
        result.uses_ic0 = true;
        factored_without_simplicial = true;
    }

#ifdef CORA_HAS_CHOLMOD
    if (!factored_without_simplicial && backend_mode != SparserSE3PreconditionerBackendMode::ForceEigen) {
        Eigen::SparseMatrix<double, Eigen::ColMajor, int> M_upper =
            M_bar.triangularView<Eigen::Upper>();
        M_upper.makeCompressed();

        auto holder = std::make_shared<CholmodFactorHolder>();
        cholmod_sparse A;
        std::memset(&A, 0, sizeof(A));
        A.nrow = static_cast<std::size_t>(nfull_bar);
        A.ncol = static_cast<std::size_t>(nfull_bar);
        A.nzmax = static_cast<std::size_t>(M_upper.nonZeros());
        A.p = const_cast<int*>(M_upper.outerIndexPtr());
        A.i = const_cast<int*>(M_upper.innerIndexPtr());
        A.x = const_cast<double*>(M_upper.valuePtr());
        A.stype = 1;
        A.itype = CHOLMOD_INT;
        A.xtype = CHOLMOD_REAL;
        A.dtype = CHOLMOD_DOUBLE;
        A.sorted = 1;
        A.packed = 1;

        // ACCEL_VARPRO_PRECOND_FLOAT=1: give CHOLMOD a float copy of the values,
        // then the factor (and the solves) are single precision.
        // The vector has to live until cholmod_factorize is done.
        std::vector<float> M_upper_float;
        if (use_float) {
#if CHOLMOD_MAIN_VERSION >= 5
            M_upper_float.assign(M_upper.valuePtr(), M_upper.valuePtr() + M_upper.nonZeros());
            A.x = M_upper_float.data();
            A.dtype = CHOLMOD_SINGLE;
#else
            throw std::runtime_error(
                "ACCEL_VARPRO_PRECOND_FLOAT=1 needs CHOLMOD 5 (SuiteSparse 7) for single precision.");
#endif
        }

        // If we already know CHOLMOD will be used (ForceCholmod, or the lnz
        // threshold is <= 0 like in our runs), let CHOLMOD pick the ordering in
        // one analyze call. nmethods = 0 is CHOLMOD's default: it tries AMD and
        // only goes to METIS when AMD gives a lot of fill (that is grid3D).
        // Before we always did an AMD analyze and then a METIS analyze.
        const bool one_analyze =
            setup_fast &&
            (backend_mode == SparserSE3PreconditionerBackendMode::ForceCholmod ||
             cholmod_lnz_threshold <= 0);
        if (one_analyze) {
            holder->cm.nmethods = 0;
        }
        holder->factor = cholmod_analyze(&A, &holder->cm);
        timer.lap(one_analyze ? "CHOLMOD analyze (CHOLMOD picks ordering)" : "CHOLMOD analyze (AMD)");
        if (holder->factor == nullptr || holder->cm.status != CHOLMOD_OK) {
            throw std::runtime_error(
                "SE3 row-grouped preconditioner: CHOLMOD symbolic analysis failed.");
        }

        const long long symbolic_lnz = static_cast<long long>(holder->cm.lnz);
        const bool should_use_cholmod =
            (backend_mode == SparserSE3PreconditionerBackendMode::ForceCholmod) ||
            (symbolic_lnz >= cholmod_lnz_threshold);
        const bool v4_profile = [] {  // v4: backend diagnostics
            const char* pv = std::getenv("ACCEL_VARPRO_PROFILE");
            return pv != nullptr && std::atoi(pv) != 0;
        }();
        if (v4_profile && !should_use_cholmod) {
            std::cout << "[precond] Eigen SimplicialLLT (AMD): amd_lnz=" << symbolic_lnz
                      << " < cholmod_lnz_threshold=" << cholmod_lnz_threshold << std::endl;
        }

        if (should_use_cholmod) {
            // Re-analyze with METIS nested dissection for large 3D graphs (cuts fill-in by 25-41%).
            if (!one_analyze) {
                auto metis_holder = std::make_shared<CholmodFactorHolder>();
                metis_holder->cm.method[0].ordering = CHOLMOD_METIS;
                metis_holder->factor = cholmod_analyze(&A, &metis_holder->cm);
                if (metis_holder->factor != nullptr && metis_holder->cm.status == CHOLMOD_OK) {
                    holder = std::move(metis_holder);
                }
                timer.lap("CHOLMOD analyze (METIS)");
            }

            cholmod_factorize(&A, holder->factor, &holder->cm);
            timer.lap(use_float ? "CHOLMOD factorize (float)" : "CHOLMOD factorize");
            if (holder->cm.status != CHOLMOD_OK) {
                throw std::runtime_error(
                    "SE3 row-grouped preconditioner: CHOLMOD numeric factorization failed.");
            }
            result.uses_cholmod = true;
            result.cholmod_nnz = static_cast<long long>(holder->cm.lnz);
            if (timer.on) {
                const int ord = holder->factor->ordering;
                std::cout << "[setup:precond] ordering="
                          << (ord == CHOLMOD_METIS ? "METIS" : (ord == CHOLMOD_AMD ? "AMD" : "other"))
                          << " nnz(L)=" << result.cholmod_nnz
                          << " float=" << (use_float ? 1 : 0) << std::endl;
            }
            if (v4_profile) {
                std::cout << "[precond] CHOLMOD: amd_lnz=" << symbolic_lnz
                          << " final_lnz=" << result.cholmod_nnz << " ordering="
                          << (holder->factor->ordering == CHOLMOD_METIS
                                  ? "METIS" : "AMD (METIS not available in CHOLMOD)")
                          << " supernodal=" << holder->factor->is_super << std::endl;
            }
            result.cholmod_factor = std::move(holder);
            factored_without_simplicial = true;
        }
    }
#else
    if (backend_mode == SparserSE3PreconditionerBackendMode::ForceCholmod) {
        throw std::runtime_error(
            "SE3 row-grouped preconditioner: binary built without CHOLMOD support.");
    }
#endif

    if (!factored_without_simplicial) {
        Eigen::SimplicialLLT<
            SparseMatrix,
            Eigen::Lower,
            Eigen::AMDOrdering<StorageIndex>> solver;
        solver.compute(M_bar);

        if (solver.info() != Eigen::Success) {
            throw std::runtime_error(
                "SE3 row-grouped preconditioner: sparse Cholesky factorization failed.");
        }

        result.L_bar = solver.matrixL();
        result.Lt_bar = result.L_bar.transpose();
        result.permutation_bar = solver.permutationP();
    }

    result.num_poses = n;
    result.constrained_row_dimension = nc_bar;
    result.full_row_dimension = nfull_bar;

    result.regularization = mu;
    result.spectral_upper_bound = spectral_bound;
    result.condition_number_upper_bound = (spectral_bound + mu) / mu;

    return result;
}

namespace {

template <int D>
using PrecondRowMatrix = Eigen::Matrix<double, Eigen::Dynamic, D, Eigen::RowMajor>;

template <int D>
inline void solveLowerRowMajorD(
    const SparserSE3RowGroupedCholeskyPreconditioner::SparseMatrix& L,
    PrecondRowMatrix<D>& X) {
    const int n = static_cast<int>(L.cols());
    double* x_ptr = X.data();
    for (int j = 0; j < n; ++j) {
        double* xj = x_ptr + D * j;
        SparserSE3RowGroupedCholeskyPreconditioner::SparseMatrix::InnerIterator it(L, j);
        double diag = 0.0;
        if (it && it.row() == j) {
            diag = it.value();
            ++it;
        } else {
            for (SparserSE3RowGroupedCholeskyPreconditioner::SparseMatrix::InnerIterator scan(L, j); scan; ++scan) {
                if (scan.row() == j) {
                    diag = scan.value();
                    break;
                }
            }
        }
        const double inv_diag = 1.0 / diag;
        for (int d = 0; d < D; ++d) {
            xj[d] *= inv_diag;
        }
        for (; it; ++it) {
            const int i = it.row();
            if (i == j) continue;
            const double v = it.value();
            double* xi = x_ptr + D * i;
            for (int d = 0; d < D; ++d) {
                xi[d] -= v * xj[d];
            }
        }
    }
}

template <int D>
inline void solveUpperFromLowerTransposeRowMajorD(
    const SparserSE3RowGroupedCholeskyPreconditioner::SparseMatrix& L,
    PrecondRowMatrix<D>& X) {
    const int n = static_cast<int>(L.cols());
    double* x_ptr = X.data();
    for (int j = n - 1; j >= 0; --j) {
        double* xj = x_ptr + D * j;
        double s[D];
        for (int d = 0; d < D; ++d) {
            s[d] = xj[d];
        }
        double diag = 0.0;
        SparserSE3RowGroupedCholeskyPreconditioner::SparseMatrix::InnerIterator it(L, j);
        if (it && it.row() == j) {
            diag = it.value();
            ++it;
        }
        for (; it; ++it) {
            const int i = it.row();
            const double v = it.value();
            if (i == j) {
                diag = v;
            } else {
                const double* xi = x_ptr + D * i;
                for (int d = 0; d < D; ++d) {
                    s[d] -= v * xi[d];
                }
            }
        }
        const double inv_diag = 1.0 / diag;
        for (int d = 0; d < D; ++d) {
            xj[d] = s[d] * inv_diag;
        }
    }
}

template <int D>
Eigen::VectorXd applyRowGroupedRankDImpl(
    const SparserSE3RowGroupedCholeskyPreconditioner& precond,
    const Eigen::VectorXd& rhs,
    PrecondRowMatrix<D>& padded_rhs_bar,
    PrecondRowMatrix<D>& work_bar,
    PrecondRowMatrix<D>& full_solution_bar) {
    const int nc = precond.constrained_row_dimension;
    const int nfull = precond.full_row_dimension;
    const int nposes = precond.num_poses;

    if (rhs.size() != D * nc || !rhs.allFinite()) {
        throw std::invalid_argument(
            "SE3 row-grouped preconditioner RankD: invalid RHS.");
    }
    if (nposes <= 0 || nc != 3 * nposes || nfull != 4 * nposes ||
        precond.L_bar.rows() != nfull || precond.permutation_bar.size() != nfull) {
        throw std::logic_error(
            "SE3 row-grouped preconditioner RankD: uninitialized factor.");
    }

    padded_rhs_bar.resize(nfull, D);
    padded_rhs_bar.topRows(nc) =
        Eigen::Map<const PrecondRowMatrix<D>>(rhs.data(), nc, D);
    padded_rhs_bar.bottomRows(nposes).setZero();

    work_bar = precond.permutation_bar * padded_rhs_bar;
    if (precond.scale_bar.size() == nfull) {
        work_bar.array().colwise() *= precond.scale_bar.array();
    }
    solveLowerRowMajorD<D>(precond.L_bar, work_bar);
    solveUpperFromLowerTransposeRowMajorD<D>(precond.L_bar, work_bar);
    if (precond.scale_bar.size() == nfull) {
        work_bar.array().colwise() *= precond.scale_bar.array();
    }
    full_solution_bar = precond.permutation_bar.transpose() * work_bar;

    if (!full_solution_bar.allFinite()) {
        throw std::runtime_error(
            "SE3 row-grouped preconditioner RankD: non-finite solution.");
    }

    Eigen::VectorXd out(D * nc);
    Eigen::Map<PrecondRowMatrix<D>>(out.data(), nc, D) =
        full_solution_bar.topRows(nc);
    return out;
}

}  // namespace

namespace {

template <int D>
Eigen::VectorXd applyRowGroupedCholmodRankDImpl(
    const SparserSE3RowGroupedCholeskyPreconditioner& precond,
    const Eigen::VectorXd& rhs,
    SparserSE3RowGroupedPreconditionerWorkspace& workspace) {
#ifdef CORA_HAS_CHOLMOD
    const int nc = precond.constrained_row_dimension;
    const int nfull = precond.full_row_dimension;
    const int nposes = precond.num_poses;

    if (rhs.size() != D * nc || !rhs.allFinite()) {
        throw std::invalid_argument(
            "SE3 row-grouped CHOLMOD preconditioner RankD: invalid RHS.");
    }
    if (nposes <= 0 || nc != 3 * nposes || nfull != 4 * nposes ||
        !precond.cholmod_factor || precond.cholmod_factor->factor == nullptr) {
        throw std::logic_error(
            "SE3 row-grouped CHOLMOD preconditioner RankD: uninitialized factor.");
    }

    if (!workspace.cholmod_workspace) {
        workspace.cholmod_workspace = std::make_shared<CholmodSolveWorkspace>();
    }
    auto& ws = *workspace.cholmod_workspace;
    // the factor is float when it was built with ACCEL_VARPRO_PRECOND_FLOAT=1
    const bool is_float = precond.cholmod_factor->factor->dtype == CHOLMOD_SINGLE;
    auto& slot = ws.acquire(nfull, D, is_float ? CHOLMOD_SINGLE : CHOLMOD_DOUBLE);

    if (is_float) {
        Eigen::Map<Eigen::MatrixXf> B_map(
            static_cast<float*>(slot.B->x), nfull, D);
        B_map.topRows(nc) =
            Eigen::Map<const PrecondRowMatrix<D>>(rhs.data(), nc, D).template cast<float>();
        B_map.bottomRows(nposes).setZero();
    } else {
        Eigen::Map<Eigen::MatrixXd> B_map(
            static_cast<double*>(slot.B->x), nfull, D);
        B_map.topRows(nc) =
            Eigen::Map<const PrecondRowMatrix<D>>(rhs.data(), nc, D);
        B_map.bottomRows(nposes).setZero();
    }

    cholmod_solve2(
        CHOLMOD_A,
        precond.cholmod_factor->factor,
        slot.B,
        nullptr,
        &slot.X,
        nullptr,
        &slot.Ywork,
        &slot.Ework,
        &ws.cm);

    if (ws.cm.status != CHOLMOD_OK || slot.X == nullptr) {
        throw std::runtime_error(
            "SE3 row-grouped CHOLMOD preconditioner RankD: solve failed.");
    }

    Eigen::VectorXd out(D * nc);
    if (is_float) {
        Eigen::Map<const Eigen::MatrixXf> Xf_map(
            static_cast<const float*>(slot.X->x), nfull, D);
        if (!Xf_map.allFinite()) {
            throw std::runtime_error(
                "SE3 row-grouped CHOLMOD preconditioner RankD: non-finite solution (float).");
        }
        Eigen::Map<PrecondRowMatrix<D>>(out.data(), nc, D) =
            Xf_map.topRows(nc).template cast<double>();
        return out;
    }

    Eigen::Map<const Eigen::MatrixXd> X_map(
        static_cast<const double*>(slot.X->x), nfull, D);
    if (!X_map.allFinite()) {
        throw std::runtime_error(
            "SE3 row-grouped CHOLMOD preconditioner RankD: non-finite solution.");
    }

    Eigen::Map<PrecondRowMatrix<D>>(out.data(), nc, D) = X_map.topRows(nc);
    return out;
#else
    (void)precond;
    (void)rhs;
    (void)workspace;
    throw std::runtime_error(
        "SE3 row-grouped CHOLMOD preconditioner RankD: CHOLMOD unavailable.");
#endif
}

}  // namespace

Eigen::VectorXd SparserSE3RowGroupedCholeskyPreconditioner::applyRankD(
    const Eigen::VectorXd& rhs,
    SparserSE3RowGroupedPreconditionerWorkspace& workspace,
    int stiefel_rank) const {
    if (uses_cholmod) {
        if (stiefel_rank == 3) return applyRowGroupedCholmodRankDImpl<3>(*this, rhs, workspace);
        if (stiefel_rank == 4) return applyRowGroupedCholmodRankDImpl<4>(*this, rhs, workspace);
        if (stiefel_rank == 5) return applyRowGroupedCholmodRankDImpl<5>(*this, rhs, workspace);
        throw std::invalid_argument(
            "SE3 row-grouped CHOLMOD preconditioner RankD: stiefel_rank must be 3, 4, or 5.");
    }
    if (stiefel_rank == 3) {
        return apply(rhs, workspace);
    } else if (stiefel_rank == 4) {
        return applyRowGroupedRankDImpl<4>(
            *this, rhs,
            workspace.padded_rhs_bar4,
            workspace.work_bar4,
            workspace.full_solution_bar4);
    } else if (stiefel_rank == 5) {
        return applyRowGroupedRankDImpl<5>(
            *this, rhs,
            workspace.padded_rhs_bar5,
            workspace.work_bar5,
            workspace.full_solution_bar5);
    }
    throw std::invalid_argument(
        "SE3 row-grouped preconditioner RankD: stiefel_rank must be 3, 4, or 5.");
}

}  // namespace cora_symforce
