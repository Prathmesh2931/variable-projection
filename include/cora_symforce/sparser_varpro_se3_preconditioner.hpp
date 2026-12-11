#pragma once

#include "cora_symforce/sparser_varpro_se3_reduced.hpp"

#include <Eigen/Core>
#include <Eigen/SparseCore>

#include <memory>
#include <stdexcept>

namespace cora_symforce {

// Scratch storage reused by successive preconditioner applications.
// One workspace must not be shared by simultaneous solver threads.
struct SparserSE3PreconditionerWorkspace {
    Eigen::VectorXd padded_rhs;
    Eigen::VectorXd forward;
    Eigen::VectorXd backward;
    Eigen::VectorXd full_solution;

    void resize(Eigen::Index full_dimension) {
        if (full_dimension < 0) {
            throw std::invalid_argument(
                "Preconditioner workspace: invalid dimension.");
        }

        padded_rhs.resize(full_dimension);
        forward.resize(full_dimension);
        backward.resize(full_dimension);
        full_solution.resize(full_dimension);
    }
};

struct SparserSE3RegularizedCholeskyPreconditioner {
    using SparseMatrix = SparserSE3ReducedProblem::SparseMatrix;
    using StorageIndex = SparseMatrix::StorageIndex;

    using Permutation = Eigen::PermutationMatrix<
        Eigen::Dynamic, Eigen::Dynamic, StorageIndex>;

    SparseMatrix L;
    SparseMatrix Lt;
    Permutation permutation;

    int constrained_dimension = 0;
    int full_dimension = 0;

    double regularization = 0.0;
    double spectral_upper_bound = 0.0;
    double condition_number_upper_bound = 0.0;

    // Compatibility interface. Creates temporary workspace.
    Eigen::VectorXd apply(const Eigen::VectorXd& rhs) const;

    // Reuses caller-owned scratch buffers. Prepare the workspace
    // once with resize(full_dimension) before the iterative solve.
    Eigen::VectorXd apply(
        const Eigen::VectorXd& rhs,
        SparserSE3PreconditionerWorkspace& workspace) const;
};

/**
 * Build a regularized Cholesky preconditioner from:
 *
 *   A = [Ac Af]
 *   Q = A^T A
 *   Q_mu = Q + mu I
 *
 * Application uses bottom-padding:
 *
 *   rhs_full = [rhs_reduced; 0]
 *
 * The returned vector contains the first 9*n rotational entries.
 *
 * The returned ambient vector must be projected onto the current
 * SO(3) tangent space before being used by PTCG.
 */
SparserSE3RegularizedCholeskyPreconditioner
buildSparserSE3RegularizedCholeskyPreconditioner(
    const SparserSE3ReducedProblem& problem,
    double max_condition_number = 1e6);

struct CholmodFactorHolder;
struct CholmodSolveWorkspace;

struct SparserSE3RowGroupedPreconditionerWorkspace {
    using RowMatrix3 = Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>;
    std::shared_ptr<CholmodSolveWorkspace> cholmod_workspace;

    RowMatrix3 padded_rhs_bar;
    RowMatrix3 work_bar;
    RowMatrix3 full_solution_bar;

    void resize(int full_row_dimension) {
        if (full_row_dimension < 0) {
            throw std::invalid_argument(
                "SE3 row-grouped preconditioner workspace: dimension must be non-negative.");
        }
        padded_rhs_bar.resize(full_row_dimension, 3);
        work_bar.resize(full_row_dimension, 3);
        full_solution_bar.resize(full_row_dimension, 3);
    }

    using RowMatrix4 = Eigen::Matrix<double, Eigen::Dynamic, 4, Eigen::RowMajor>;
    using RowMatrix5 = Eigen::Matrix<double, Eigen::Dynamic, 5, Eigen::RowMajor>;

    RowMatrix4 padded_rhs_bar4;
    RowMatrix4 work_bar4;
    RowMatrix4 full_solution_bar4;

    RowMatrix5 padded_rhs_bar5;
    RowMatrix5 work_bar5;
    RowMatrix5 full_solution_bar5;

    void resizeRankD(int full_row_dim, int stiefel_rank) {
        if (stiefel_rank == 3) {
            resize(full_row_dim);
        } else if (stiefel_rank == 4) {
            padded_rhs_bar4.resize(full_row_dim, 4);
            work_bar4.resize(full_row_dim, 4);
            full_solution_bar4.resize(full_row_dim, 4);
        } else if (stiefel_rank == 5) {
            padded_rhs_bar5.resize(full_row_dim, 5);
            work_bar5.resize(full_row_dim, 5);
            full_solution_bar5.resize(full_row_dim, 5);
        }
    }
};

/**
 * Row-grouped 4N x 4N augmented regularized Cholesky preconditioner.
 *
 * Exploits M_mu = P^T (I_3 kron M_bar_mu) P under scalar weights while
 * preserving all N translation variables and exact V1.1 regularization.
 */
struct SparserSE3RowGroupedCholeskyPreconditioner {
    using SparseMatrix = SparserSE3ReducedProblem::SparseMatrix;
    using StorageIndex = SparseMatrix::StorageIndex;
    using Permutation = Eigen::PermutationMatrix<
        Eigen::Dynamic, Eigen::Dynamic, StorageIndex>;

    SparseMatrix L_bar;
    SparseMatrix Lt_bar;
    Permutation permutation_bar;
    Eigen::VectorXd scale_bar;

    bool uses_ic0 = false;
    bool uses_cholmod = false;
    long long cholmod_nnz = 0;
    std::shared_ptr<CholmodFactorHolder> cholmod_factor;

    long long factorNonZeros() const {
        return uses_cholmod ? cholmod_nnz : static_cast<long long>(L_bar.nonZeros());
    }

    int num_poses = 0;
    int constrained_row_dimension = 0;  // 3 * N
    int full_row_dimension = 0;         // 4 * N

    double regularization = 0.0;
    double spectral_upper_bound = 0.0;
    double condition_number_upper_bound = 0.0;

    Eigen::VectorXd apply(const Eigen::VectorXd& rhs) const;

    Eigen::VectorXd apply(
        const Eigen::VectorXd& rhs,
        SparserSE3RowGroupedPreconditionerWorkspace& workspace) const;

    Eigen::VectorXd applyRankD(
        const Eigen::VectorXd& rhs,
        SparserSE3RowGroupedPreconditionerWorkspace& workspace,
        int stiefel_rank) const;
};

enum class SparserSE3PreconditionerBackendMode {
    Auto = 0,
    ForceEigen = 1,
    ForceCholmod = 2,
    ForceIC0 = 3
};

SparserSE3RowGroupedCholeskyPreconditioner
buildSparserSE3RowGroupedCholeskyPreconditioner(
    const SparserSE3ReducedProblem& problem,
    double max_condition_number = 1e6,
    SparserSE3PreconditionerBackendMode backend_mode = SparserSE3PreconditionerBackendMode::Auto,
    long long cholmod_lnz_threshold = 5000000LL,
    double ic0_initial_shift = 1e-3);

}  // namespace cora_symforce
