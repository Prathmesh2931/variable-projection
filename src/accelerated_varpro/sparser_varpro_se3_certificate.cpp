#include "cora_symforce/sparser_varpro_se3_certificate.hpp"
#include "cora_symforce/sparser_varpro_se3_manifold.hpp"

#include <Eigen/Eigenvalues>
#include <Eigen/QR>
#include <Eigen/SVD>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <random>
#include <stdexcept>
#include <vector>

namespace cora_symforce {

namespace {

Eigen::MatrixXd thinOrthonormalize(const Eigen::MatrixXd& M) {
    const Eigen::Index rows = M.rows();
    const Eigen::Index cols = M.cols();
    if (cols == 0) {
        return Eigen::MatrixXd(rows, 0);
    }
    if (rows < cols) {
        throw std::invalid_argument(
            "SE3 dual certificate: cannot orthonormalize more columns than rows.");
    }
    Eigen::HouseholderQR<Eigen::MatrixXd> qr(M);
    return qr.householderQ() * Eigen::MatrixXd::Identity(rows, cols);
}

}  // namespace

SparserSE3DualCertificateResult certifySparserSE3StiefelSolution(
    const SparserSE3ReducedProblem& problem,
    const Eigen::VectorXd& Xc_stiefel,
    int stiefel_rank,
    const SparserSE3RowGroupedCholeskyPreconditioner* prebuilt_preconditioner,
    const SparserSE3DualCertificateOptions& options) {

    const auto t0 = std::chrono::steady_clock::now();

    if (stiefel_rank < 3 || stiefel_rank > 5) {
        throw std::invalid_argument(
            "SE3 dual certificate: stiefel_rank must be 3, 4, or 5.");
    }
    if (options.block_size < 3 || options.block_size > 5) {
        throw std::invalid_argument(
            "SE3 dual certificate: options.block_size must be 3, 4, or 5.");
    }
    if (options.max_iterations <= 0) {
        throw std::invalid_argument(
            "SE3 dual certificate: options.max_iterations must be positive.");
    }

    const int n = problem.translation.num_poses;
    const int dim = 3 * n;
    if (n <= 0 || Xc_stiefel.size() != dim * stiefel_rank || !Xc_stiefel.allFinite()) {
        throw std::invalid_argument(
            "SE3 dual certificate: invalid Stiefel iterate dimensions or non-finite values.");
    }
    if (dim < options.block_size + stiefel_rank) {
        throw std::invalid_argument(
            "SE3 dual certificate: problem dimension too small for deflated LOBPCG block size.");
    }

    SparserSE3RowGroupedCholeskyPreconditioner owned_precond;
    const SparserSE3RowGroupedCholeskyPreconditioner* precond = prebuilt_preconditioner;
    if (precond == nullptr) {
        owned_precond = buildSparserSE3RowGroupedCholeskyPreconditioner(problem, 1e8);
        precond = &owned_precond;
    }

    using RowMatDyn = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    Eigen::Map<const RowMatDyn> Y(Xc_stiefel.data(), dim, stiefel_rank);

    const Eigen::VectorXd QsY_flat =
        applySparserSE3ReducedNormalOperatorRowGroupedRankD(problem, Xc_stiefel, stiefel_rank);
    Eigen::Map<const RowMatDyn> G(QsY_flat.data(), dim, stiefel_rank);

    SparserSE3DualCertificateResult result;
    result.lifted_cost = (Y.array() * G.array()).sum();

    const Eigen::VectorXd rounded_so3 =
        (stiefel_rank == 3) ? Xc_stiefel
                            : roundSparserSE3StiefelToSO3(Xc_stiefel, stiefel_rank);
    result.rounded_so3_cost =
        evaluateSparserSE3ReducedSquaredCostRankD(problem, rounded_so3, 3);

    const double cost_scale = std::max(1.0, std::abs(result.lifted_cost));
    result.relative_rounding_gap =
        std::max(0.0, result.rounded_so3_cost - result.lifted_cost) / cost_scale;

    // 1. Reconstruct symmetric 3x3 dual multiplier blocks Lambda_i at all poses.
    std::vector<Eigen::Matrix3d> Lambda(static_cast<std::size_t>(n), Eigen::Matrix3d::Zero());
    for (int i = 0; i < n; ++i) {
        const Eigen::MatrixXd Gi = G.middleRows(3 * i, 3);
        const Eigen::MatrixXd Yi = Y.middleRows(3 * i, 3);
        const Eigen::Matrix3d M = Gi * Yi.transpose();
        Lambda[static_cast<std::size_t>(i)] = 0.5 * (M + M.transpose());
        const double err = (Gi - Lambda[static_cast<std::size_t>(i)] * Yi).norm();
        if (i == 0) {
            result.stationarity_pose0 = err;
        } else {
            result.stationarity_free = std::max(result.stationarity_free, err);
        }
    }
    const double max_stat = std::max(result.stationarity_pose0, result.stationarity_free);
    result.relative_stationarity = max_stat / cost_scale;
    result.stationary = (result.relative_stationarity <= options.relative_stationarity_tolerance);

    // 2. Deflate exact nullspace basis U of range(Y) (S * Y = 0).
    Eigen::JacobiSVD<Eigen::MatrixXd> svd(Eigen::MatrixXd(Y), Eigen::ComputeThinU);
    int rank_y = 0;
    const double sv0 = (svd.singularValues().size() > 0) ? svd.singularValues()(0) : 0.0;
    while (rank_y < stiefel_rank &&
           sv0 > 0.0 &&
           svd.singularValues()(rank_y) > options.singular_value_rank_tolerance * sv0) {
        ++rank_y;
    }
    result.numerical_rank = rank_y;
    const Eigen::MatrixXd U = svd.matrixU().leftCols(rank_y);
    const double shift = std::max(10.0, precond->spectral_upper_bound);

    const int k = options.block_size;
    auto applySDefl = [&](const Eigen::MatrixXd& V) -> Eigen::MatrixXd {
        const Eigen::MatrixXd UtV = U.transpose() * V;
        const Eigen::MatrixXd Vp = V - U * UtV;

        RowMatDyn Vp_row = Vp;
        Eigen::Map<const Eigen::VectorXd> vp_flat(Vp_row.data(), dim * k);
        const Eigen::VectorXd Qv_flat =
            applySparserSE3ReducedNormalOperatorRowGroupedRankD(problem, vp_flat, k);
        Eigen::Map<const RowMatDyn> Qv(Qv_flat.data(), dim, k);

        Eigen::MatrixXd SV = Qv;
        for (int i = 0; i < n; ++i) {
            SV.middleRows(3 * i, 3).noalias() -=
                Lambda[static_cast<std::size_t>(i)] * Vp.middleRows(3 * i, 3);
        }
        const Eigen::MatrixXd SVp = SV - U * (U.transpose() * SV);
        return SVp + shift * (U * UtV);
    };

    SparserSE3RowGroupedPreconditionerWorkspace ws;
    ws.resizeRankD(precond->full_row_dimension, k);
    auto applyPrecond = [&](const Eigen::MatrixXd& R) -> Eigen::MatrixXd {
        RowMatDyn Rp_row = R - U * (U.transpose() * R);
        Eigen::Map<const Eigen::VectorXd> rhs_flat(Rp_row.data(), dim * k);
        const Eigen::VectorXd sol_flat = precond->applyRankD(rhs_flat, ws, k);
        Eigen::MatrixXd W = Eigen::Map<const RowMatDyn>(sol_flat.data(), dim, k);
        return W - U * (U.transpose() * W);
    };

    // 3. Preconditioned block LOBPCG for smallest eigenvalue of S_defl.
    std::mt19937 rng(options.seed);
    std::normal_distribution<double> normal(0.0, 1.0);
    Eigen::MatrixXd X(dim, k);
    for (int j = 0; j < k; ++j) {
        for (int i = 0; i < dim; ++i) {
            X(i, j) = normal(rng);
        }
    }
    X -= U * (U.transpose() * X);
    X = thinOrthonormalize(X);

    Eigen::MatrixXd SX = applySDefl(X);
    Eigen::MatrixXd P = Eigen::MatrixXd::Zero(dim, k);
    Eigen::MatrixXd SP = Eigen::MatrixXd::Zero(dim, k);
    bool has_P = false;

    for (int iter = 1; iter <= options.max_iterations; ++iter) {
        result.lobpcg_iterations = iter;
        const Eigen::MatrixXd XtSX = 0.5 * (X.transpose() * SX + SX.transpose() * X);
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eigX(XtSX);
        const double lmin = eigX.eigenvalues()(0);
        const Eigen::VectorXd x0 = X * eigX.eigenvectors().col(0);
        const Eigen::VectorXd sx0 = SX * eigX.eigenvectors().col(0);
        const double res_norm =
            (sx0 - lmin * x0).norm() / std::max(1.0, std::abs(lmin));

        result.lambda_min = lmin;
        result.eigenvector_residual = res_norm;
        result.min_eigenvector = x0;  // v4
        if (res_norm <= options.residual_tolerance) {
            break;
        }

        Eigen::MatrixXd W = applyPrecond(SX - X * XtSX);
        W -= X * (X.transpose() * W);
        if (has_P) {
            W -= P * (P.transpose() * W);
        }
        W = thinOrthonormalize(W);
        const Eigen::MatrixXd SW = applySDefl(W);

        const int ncols = has_P ? 3 * k : 2 * k;
        Eigen::MatrixXd Z(dim, ncols);
        Eigen::MatrixXd SZ(dim, ncols);
        Z.leftCols(k) = X;
        SZ.leftCols(k) = SX;
        Z.middleCols(k, k) = W;
        SZ.middleCols(k, k) = SW;
        if (has_P) {
            Z.rightCols(k) = P;
            SZ.rightCols(k) = SP;
        }

        // Stabilized Rayleigh-Ritz via rank-revealing SVD of Z (Hetmaniuk-Lehoucq).
        Eigen::JacobiSVD<Eigen::MatrixXd> svdZ(Z, Eigen::ComputeThinU | Eigen::ComputeThinV);
        const double z_sv0 = (svdZ.singularValues().size() > 0) ? svdZ.singularValues()(0) : 0.0;
        int valid_cols = 0;
        while (valid_cols < ncols &&
               z_sv0 > 0.0 &&
               svdZ.singularValues()(valid_cols) > 1e-11 * z_sv0) {
            ++valid_cols;
        }
        if (valid_cols < k) {
            has_P = false;
            continue;
        }

        const Eigen::MatrixXd U_z = svdZ.matrixU().leftCols(valid_cols);
        const Eigen::MatrixXd V_z = svdZ.matrixV().leftCols(valid_cols);
        const Eigen::VectorXd inv_sv =
            svdZ.singularValues().head(valid_cols).cwiseInverse();
        // Map from Z coordinates to orthonormal U_z coordinates: U_z = Z * (V_z * diag(inv_sv))
        const Eigen::MatrixXd T_z = V_z * inv_sv.asDiagonal();
        const Eigen::MatrixXd SU_z = SZ * T_z;
        const Eigen::MatrixXd H_proj = 0.5 * (U_z.transpose() * SU_z + SU_z.transpose() * U_z);

        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> seig(H_proj);
        if (seig.info() != Eigen::Success) {
            has_P = false;
            continue;
        }

        // Express Ritz eigenvectors back in Z coordinates: C = T_z * eigvecs(:, 0..k-1)
        const Eigen::MatrixXd C = T_z * seig.eigenvectors().leftCols(k);
        Eigen::MatrixXd P_new = Z.rightCols(ncols - k) * C.bottomRows(ncols - k);
        if (P_new.norm() > 1e-12) {
            P_new -= X * (X.transpose() * P_new);
            if (P_new.norm() > 1e-12) {
                P = thinOrthonormalize(P_new);
                SP = applySDefl(P);
                has_P = true;
            } else {
                has_P = false;
            }
        } else {
            has_P = false;
        }

        X = thinOrthonormalize(Z * C);
        SX = applySDefl(X);
    }

    result.relative_lambda_min = result.lambda_min / cost_scale;
    result.certified_sdp_optimal =
        result.stationary &&
        (result.relative_lambda_min >= -options.relative_eigenvalue_tolerance);
    result.certified_so3_optimal =
        result.certified_sdp_optimal &&
        (result.relative_rounding_gap <= options.relative_rounding_gap_tolerance);

    result.certificate_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    return result;
}

}  // namespace cora_symforce
