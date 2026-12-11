#pragma once

#include <cstdint>

#include <Eigen/Core>
#include <Eigen/SparseCore>

#include "cora_symforce/sparser_varpro_se3_translation.hpp"

namespace cora_symforce {

/**
 * SE(3) matrix-free variable-projection problem.
 *
 * Original objective:
 *
 *   F(Xc, Xf) = ||Ac Xc + Af Xf||^2
 *
 * Translation factorization:
 *
 *   Af = C R
 *
 * Reduced quantities:
 *
 *   Qc = Ac^T Ac
 *   B  = Ac^T C
 *   G  = C^T C
 *
 * Reduced normal operator:
 *
 *   Qs v = Qc v - B solve(G, B^T v)
 *
 * Qs is never explicitly constructed.
 */
struct SparserSE3ReducedProblem {
    using SparseMatrix = SparserSE3SparseMatrix;

    SparseMatrix Ac;
    SparseMatrix Qc;
    SparseMatrix B;

    SparserSE3TranslationFactorization translation;

    int num_rotation_variables = 0;
    int num_residual_rows = 0;
    // Row-grouped Kronecker single-axis blocks:
    // Qc = P^T (I_3 kron Qc_bar) P, B = P^T (I_3 kron B_bar) P_trans
    SparserSE3SparseMatrix Qc_bar;
    SparserSE3SparseMatrix B_bar;
    double row_grouped_operator_relative_error = 0.0;
};

/**
 * Construct Qc and B from global graph assembly and
 * a previously validated translation factorization.
 *
 * Qc = Ac^T Ac
 * B  = Ac^T C
 */
SparserSE3ReducedProblem buildSparserSE3ReducedProblem(
    const SparserSE3GraphAssembly& assembly,
    const SparserSE3TranslationFactorization& translation);

/**
 * Solve G x = rhs using the stored permutation and
 * sparse Cholesky triangular factors.
 *
 * P G P^T = L L^T
 */
Eigen::VectorXd solveSparserSE3TranslationMetric(
    const SparserSE3TranslationFactorization& translation,
    const Eigen::VectorXd& rhs);

/**
 * Apply:
 *
 * Qs v = Qc v - B G^-1 B^T v
 *
 * No explicit reduced matrix is created.
 */
Eigen::VectorXd applySparserSE3ReducedNormalOperator(
    const SparserSE3ReducedProblem& problem,
    const Eigen::VectorXd& v);

/**
 * Row-grouped Kronecker reduced normal operator:
 *
 * Applies Qs_bar to the 3N x 3 row-grouped rotation matrix
 * using a single 3-RHS sparse Cholesky back-solve on L_scalar.
 */
Eigen::VectorXd applySparserSE3ReducedNormalOperatorRowGrouped(
    const SparserSE3ReducedProblem& problem,
    const Eigen::VectorXd& v);

/**
 * Evaluate the reduced squared objective:
 *
 * F(Xc) = min_Xf ||Ac Xc + Af Xf||^2
 *
 * Uses the optimal anchor-relative translation solution.
 */
double evaluateSparserSE3ReducedSquaredCost(
    const SparserSE3ReducedProblem& problem,
    const Eigen::VectorXd& Xc);

/**
 * Euclidean ambient gradient:
 *
 * grad F(Xc) = 2 Qs Xc
 */
Eigen::VectorXd evaluateSparserSE3ReducedGradient(
    const SparserSE3ReducedProblem& problem,
    const Eigen::VectorXd& Xc);

/**
 * Euclidean ambient Hessian-vector product:
 *
 * H v = 2 Qs v
 */
Eigen::VectorXd applySparserSE3ReducedHessian(
    const SparserSE3ReducedProblem& problem,
    const Eigen::VectorXd& v);

Eigen::VectorXd applySparserSE3ReducedHessianRowGrouped(
    const SparserSE3ReducedProblem& problem,
    const Eigen::VectorXd& v);

/**
 * Recover the anchor-fixed optimal translations.
 *
 * Translation of every component anchor is set to zero.
 * Non-anchor translations equal their optimal relative coordinates.
 */
Eigen::VectorXd recoverSparserSE3AnchorFixedTranslations(
    const SparserSE3ReducedProblem& problem,
    const Eigen::VectorXd& Xc);

struct SparserSE3ProfileStats {
    std::uint64_t qcv_calls = 0;
    double qcv_us = 0.0;

    std::uint64_t btv_calls = 0;
    double btv_us = 0.0;

    std::uint64_t trans_solve_calls = 0;
    double trans_solve_us = 0.0;

    std::uint64_t bz_calls = 0;
    double bz_us = 0.0;

    std::uint64_t hessian_op_calls = 0;
    double hessian_op_total_us = 0.0;

    std::uint64_t precond_apply_calls = 0;
    double precond_solve_us = 0.0;
    double precond_proj_us = 0.0;

    std::uint64_t outer_eval_calls = 0;
    double outer_eval_us = 0.0;

    std::uint64_t ptcg_subproblems = 0;
    std::uint64_t ptcg_total_iters = 0;
    std::uint64_t ptcg_exit_converged = 0;
    std::uint64_t ptcg_exit_neg_curv = 0;
    std::uint64_t ptcg_exit_tr_boundary = 0;
    std::uint64_t ptcg_exit_max_iters = 0;
    std::uint64_t ptcg_exit_other = 0;
};

void setActiveSparserSE3ProfileStats(SparserSE3ProfileStats* stats);
SparserSE3ProfileStats* getActiveSparserSE3ProfileStats();

// ============================================================================
// Stiefel Rank-D Reduced Operators (D in {3, 4, 5})
// Input/output layout: flat vector of size 3 * D * N viewed as (3N x D) RowMajor.
// ============================================================================

Eigen::VectorXd applySparserSE3ReducedNormalOperatorRowGroupedRankD(
    const SparserSE3ReducedProblem& problem,
    const Eigen::VectorXd& v,
    int stiefel_rank);

double evaluateSparserSE3ReducedSquaredCostRankD(
    const SparserSE3ReducedProblem& problem,
    const Eigen::VectorXd& Xc,
    int stiefel_rank);

Eigen::VectorXd evaluateSparserSE3ReducedGradientRankD(
    const SparserSE3ReducedProblem& problem,
    const Eigen::VectorXd& Xc,
    int stiefel_rank);

Eigen::VectorXd applySparserSE3ReducedHessianRowGroupedRankD(
    const SparserSE3ReducedProblem& problem,
    const Eigen::VectorXd& v,
    int stiefel_rank);

}  // namespace cora_symforce
