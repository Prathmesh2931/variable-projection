#pragma once

#include "cora_symforce/sparser_varpro_se3_preconditioner.hpp"
#include "cora_symforce/sparser_varpro_se3_reduced.hpp"

#include <Eigen/Core>

namespace cora_symforce {

struct SparserSE3DualCertificateOptions {
    int block_size = 4;  // Must be 3, 4, or 5.
    int max_iterations = 200;
    double residual_tolerance = 1e-7;
    double relative_stationarity_tolerance = 1e-6;
    double relative_eigenvalue_tolerance = 1e-6;
    double relative_rounding_gap_tolerance = 1e-6;
    double singular_value_rank_tolerance = 1e-8;
    unsigned int seed = 42;
};

struct SparserSE3DualCertificateResult {
    int numerical_rank = 0;

    double lifted_cost = 0.0;
    double rounded_so3_cost = 0.0;
    double relative_rounding_gap = 0.0;

    double stationarity_pose0 = 0.0;
    double stationarity_free = 0.0;
    double relative_stationarity = 0.0;

    double lambda_min = 0.0;
    double relative_lambda_min = 0.0;
    double eigenvector_residual = 0.0;
    // v4: unit eigenvector for lambda_min (length 3N, orthogonal to range(Y));
    // used by the bridge's saddle escape.
    Eigen::VectorXd min_eigenvector;

    int lobpcg_iterations = 0;
    double certificate_ms = 0.0;

    bool stationary = false;
    bool certified_sdp_optimal = false;
    bool certified_so3_optimal = false;
};

/**
 * Post-solve dual optimality certificate for the isotropic / trace-projected
 * reduced SE(3) Stiefel relaxation:
 *
 *   1. Reconstructs dual multipliers Lambda_i = sym((Qs_bar * Y)_i * Y_i^T)
 *      across all poses i = 0..N-1 (including pose 0).
 *   2. Deflates an orthonormal basis U of range(Y) (since S * Y = 0 at
 *      stationarity) via S_defl = P_perp (Qs_bar - Lambda) P_perp + sigma U U^T.
 *   3. Computes lambda_min(S_defl) via preconditioned block LOBPCG using
 *      T = P_perp * M_bar_mu^{-1} * P_perp.
 *
 * Certifies global optimality of the lifted relaxation when stationarity holds
 * and lambda_min >= -eps_cert * max(1, f), and exact SO(3) global optimality
 * when the relative rounding gap also vanishes.
 */
SparserSE3DualCertificateResult certifySparserSE3StiefelSolution(
    const SparserSE3ReducedProblem& problem,
    const Eigen::VectorXd& Xc_stiefel,
    int stiefel_rank,
    const SparserSE3RowGroupedCholeskyPreconditioner* prebuilt_preconditioner = nullptr,
    const SparserSE3DualCertificateOptions& options = {});

}  // namespace cora_symforce
