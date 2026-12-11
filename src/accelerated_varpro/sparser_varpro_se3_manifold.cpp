#include "cora_symforce/sparser_varpro_se3_manifold.hpp"

#include <Eigen/LU>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <Eigen/Eigenvalues>
#include <Eigen/SVD>
#include <random>

namespace cora_symforce {
namespace {

using Matrix3d = Eigen::Matrix3d;

Matrix3d unpackRotation(
    const Eigen::VectorXd& Xc,
    Eigen::Index pose) {

    Eigen::Map<const Matrix3d> mapped(
        Xc.data() + 9 * pose);

    return mapped;
}

Matrix3d unpackBlock(
    const Eigen::VectorXd& vector,
    Eigen::Index pose) {

    Eigen::Map<const Matrix3d> mapped(
        vector.data() + 9 * pose);

    return mapped;
}

void setBlock(
    Eigen::VectorXd& vector,
    Eigen::Index pose,
    const Matrix3d& value) {

    Eigen::Map<Matrix3d> mapped(
        vector.data() + 9 * pose);

    mapped = value;
}

Matrix3d skew(const Matrix3d& A) {
    return 0.5 * (A - A.transpose());
}

Matrix3d sym(const Matrix3d& A) {
    return 0.5 * (A + A.transpose());
}

/**
 * Stable Rodrigues exponential:
 *
 * exp(Omega) = I + a Omega + b Omega^2
 *
 * a = sin(theta)/theta
 * b = (1-cos(theta))/theta^2
 */
Matrix3d so3Exponential(const Matrix3d& Omega) {

    const double theta_squared =
        0.5 * (Omega.transpose() * Omega).trace();

    if (!std::isfinite(theta_squared) ||
        theta_squared < 0.0) {
        throw std::runtime_error(
            "SO3 exponential: invalid rotation magnitude.");
    }

    double a;
    double b;

    if (theta_squared < 1e-8) {

        // Taylor expansions near zero.
        const double theta_fourth =
            theta_squared * theta_squared;

        a = 1.0
            - theta_squared / 6.0
            + theta_fourth / 120.0;

        b = 0.5
            - theta_squared / 24.0
            + theta_fourth / 720.0;

    } else {

        const double theta = std::sqrt(theta_squared);

        a = std::sin(theta) / theta;
        b = (1.0 - std::cos(theta)) / theta_squared;
    }

    return Matrix3d::Identity()
        + a * Omega
        + b * Omega * Omega;
}

void validateRotationVector(
    const Eigen::VectorXd& Xc,
    const char* function_name) {

    if (Xc.size() == 0 || Xc.size() % 9 != 0) {
        throw std::invalid_argument(
            std::string(function_name) +
            ": Xc must contain nine entries per pose.");
    }

    if (!Xc.allFinite()) {
        throw std::invalid_argument(
            std::string(function_name) +
            ": Xc contains non-finite values.");
    }

    const Eigen::Index n = Xc.size() / 9;

    for (Eigen::Index pose = 0; pose < n; ++pose) {

        const Matrix3d R = unpackRotation(Xc, pose);

        const double orthogonality_error =
            (R.transpose() * R - Matrix3d::Identity()).norm();

        const double determinant_error =
            std::abs(R.determinant() - 1.0);

        if (orthogonality_error > 1e-8 ||
            determinant_error > 1e-8) {

            throw std::invalid_argument(
                std::string(function_name) +
                ": Xc contains a block that is not a valid SO(3) rotation.");
        }
    }
}

void validateVectorPair(
    const Eigen::VectorXd& Xc,
    const Eigen::VectorXd& vector,
    const char* function_name) {

    validateRotationVector(Xc, function_name);

    if (vector.size() != Xc.size()) {
        throw std::invalid_argument(
            std::string(function_name) +
            ": vector dimension does not match Xc.");
    }

    if (!vector.allFinite()) {
        throw std::invalid_argument(
            std::string(function_name) +
            ": vector contains non-finite values.");
    }
}

void validateTangent(
    const Eigen::VectorXd& Xc,
    const Eigen::VectorXd& eta,
    const char* function_name) {

    validateVectorPair(Xc, eta, function_name);

    const Eigen::Index n = Xc.size() / 9;

    for (Eigen::Index pose = 0; pose < n; ++pose) {

        const Matrix3d R = unpackRotation(Xc, pose);
        const Matrix3d E = unpackBlock(eta, pose);

        const double tangent_error =
            (R.transpose() * E +
             E.transpose() * R).norm();

        if (tangent_error >
            1e-8 * std::max(1.0, E.norm())) {

            throw std::invalid_argument(
                std::string(function_name) +
                ": eta is not tangent at Xc.");
        }
    }
}

}  // namespace


Eigen::VectorXd projectSparserSE3AmbientToTangent(
    const Eigen::VectorXd& Xc,
    const Eigen::VectorXd& ambient_vector) {

    validateVectorPair(
        Xc, ambient_vector,
        "projectSparserSE3AmbientToTangent");

    const Eigen::Index n = Xc.size() / 9;

    Eigen::VectorXd projected =
        Eigen::VectorXd::Zero(Xc.size());

    for (Eigen::Index pose = 0; pose < n; ++pose) {

        const Matrix3d R = unpackRotation(Xc, pose);
        const Matrix3d G = unpackBlock(ambient_vector, pose);

        const Matrix3d tangent =
            R * skew(R.transpose() * G);

        setBlock(projected, pose, tangent);
    }

    return projected;
}


Eigen::VectorXd evaluateSparserSE3RiemannianGradient(
    const SparserSE3ReducedProblem& problem,
    const Eigen::VectorXd& Xc) {

    const Eigen::VectorXd euclidean_gradient =
        evaluateSparserSE3ReducedGradient(problem, Xc);

    return projectSparserSE3AmbientToTangent(
        Xc, euclidean_gradient);
}


Eigen::VectorXd applySparserSE3RiemannianHessian(
    const SparserSE3ReducedProblem& problem,
    const Eigen::VectorXd& Xc,
    const Eigen::VectorXd& eta) {

    // Compatibility path: compute the ambient gradient once here.
    const Eigen::VectorXd euclidean_gradient =
        evaluateSparserSE3ReducedGradient(problem, Xc);

    return applySparserSE3RiemannianHessian(
        problem, Xc, eta, euclidean_gradient);
}


Eigen::VectorXd applySparserSE3RiemannianHessian(
    const SparserSE3ReducedProblem& problem,
    const Eigen::VectorXd& Xc,
    const Eigen::VectorXd& eta,
    const Eigen::VectorXd& euclidean_gradient) {
    return applySparserSE3RiemannianHessian(
        problem, Xc, eta, euclidean_gradient, false);
}

Eigen::VectorXd applySparserSE3RiemannianHessian(
    const SparserSE3ReducedProblem& problem,
    const Eigen::VectorXd& Xc,
    const Eigen::VectorXd& eta,
    const Eigen::VectorXd& euclidean_gradient,
    bool use_row_grouped_operator) {

    validateTangent(
        Xc, eta,
        "applySparserSE3RiemannianHessian");

    validateVectorPair(
        Xc, euclidean_gradient,
        "cached Euclidean gradient");

    const Eigen::VectorXd euclidean_hessian_eta =
        use_row_grouped_operator
            ? applySparserSE3ReducedHessianRowGrouped(problem, eta)
            : applySparserSE3ReducedHessian(problem, eta);

    const Eigen::Index n = Xc.size() / 9;

    Eigen::VectorXd result =
        Eigen::VectorXd::Zero(Xc.size());

    for (Eigen::Index pose = 0; pose < n; ++pose) {

        const Matrix3d R = unpackRotation(Xc, pose);
        const Matrix3d G = unpackBlock(euclidean_gradient, pose);
        const Matrix3d E = unpackBlock(eta, pose);
        const Matrix3d HE = unpackBlock(
            euclidean_hessian_eta, pose);

        // Embedded-manifold curvature correction.
        const Matrix3d corrected =
            HE - E * sym(R.transpose() * G);

        const Matrix3d tangent =
            R * skew(R.transpose() * corrected);

        setBlock(result, pose, tangent);
    }

    return result;
}


Eigen::VectorXd retractSparserSE3Rotations(
    const Eigen::VectorXd& Xc,
    const Eigen::VectorXd& eta,
    double step) {

    validateTangent(
        Xc, eta,
        "retractSparserSE3Rotations");

    if (!std::isfinite(step)) {
        throw std::invalid_argument(
            "SO3 retraction: step must be finite.");
    }

    const Eigen::Index n = Xc.size() / 9;

    Eigen::VectorXd result = Xc;

    for (Eigen::Index pose = 0; pose < n; ++pose) {

        const Matrix3d R = unpackRotation(Xc, pose);
        const Matrix3d E = unpackBlock(eta, pose);

        // E = R * Omega, with Omega skew-symmetric.
        const Matrix3d Omega =
            step * skew(R.transpose() * E);

        const Matrix3d updated =
            R * so3Exponential(Omega);

        setBlock(result, pose, updated);
    }

    return result;
}


Eigen::VectorXd transportSparserSE3Tangent(
    const Eigen::VectorXd& X_from,
    const Eigen::VectorXd& X_to,
    const Eigen::VectorXd& eta_from) {

    validateTangent(
        X_from, eta_from,
        "transportSparserSE3Tangent");

    validateVectorPair(
        X_to, eta_from,
        "transportSparserSE3Tangent");

    return projectSparserSE3AmbientToTangent(
        X_to, eta_from);
}


double sparserSE3TangentInnerProduct(
    const Eigen::VectorXd& eta_a,
    const Eigen::VectorXd& eta_b) {

    if (eta_a.size() != eta_b.size()) {
        throw std::invalid_argument(
            "SO3 tangent inner product: dimension mismatch.");
    }

    if (!eta_a.allFinite() || !eta_b.allFinite()) {
        throw std::invalid_argument(
            "SO3 tangent inner product: non-finite values.");
    }

    return eta_a.dot(eta_b);
}


double sparserSE3TangentNorm(
    const Eigen::VectorXd& eta) {

    if (eta.size() == 0 ||
        eta.size() % 9 != 0 ||
        !eta.allFinite()) {

        throw std::invalid_argument(
            "SO3 tangent norm: invalid tangent vector.");
    }

    return eta.norm();
}

namespace {

using StiefelBlock = Eigen::Matrix<double, 3, Eigen::Dynamic, Eigen::RowMajor>;

void validateStiefelRank(int stiefel_rank, const char* fn) {
    if (stiefel_rank < 3 || stiefel_rank > 5) {
        throw std::invalid_argument(
            std::string(fn) + ": stiefel_rank must be 3, 4, or 5.");
    }
}

void validateStiefelState(
    const Eigen::VectorXd& Xc,
    int stiefel_rank,
    const char* fn) {
    validateStiefelRank(stiefel_rank, fn);
    const Eigen::Index stride = 3 * static_cast<Eigen::Index>(stiefel_rank);
    if (Xc.size() == 0 || Xc.size() % stride != 0 || !Xc.allFinite()) {
        throw std::invalid_argument(
            std::string(fn) + ": invalid Stiefel state vector.");
    }
    const Eigen::Index n = Xc.size() / stride;
    for (Eigen::Index pose = 0; pose < n; ++pose) {
        Eigen::Map<const StiefelBlock> Y(
            Xc.data() + stride * pose, 3, stiefel_rank);
        const double err = (Y * Y.transpose() - Matrix3d::Identity()).norm();
        if (err > 1e-6) {
            throw std::invalid_argument(
                std::string(fn) + ": block violates Y * Y^T = I_3.");
        }
    }
}

void validateStiefelTangent(
    const Eigen::VectorXd& Xc,
    const Eigen::VectorXd& eta,
    int stiefel_rank,
    const char* fn) {
    validateStiefelState(Xc, stiefel_rank, fn);
    if (eta.size() != Xc.size() || !eta.allFinite()) {
        throw std::invalid_argument(
            std::string(fn) + ": invalid Stiefel tangent vector.");
    }
    const Eigen::Index stride = 3 * static_cast<Eigen::Index>(stiefel_rank);
    const Eigen::Index n = Xc.size() / stride;
    for (Eigen::Index pose = 0; pose < n; ++pose) {
        Eigen::Map<const StiefelBlock> Y(
            Xc.data() + stride * pose, 3, stiefel_rank);
        Eigen::Map<const StiefelBlock> E(
            eta.data() + stride * pose, 3, stiefel_rank);
        const double err = sym(E * Y.transpose()).norm();
        if (err > 1e-8 * std::max(1.0, E.norm())) {
            throw std::invalid_argument(
                std::string(fn) + ": eta is not tangent to St(3, D).");
        }
    }
}

}  // namespace

Eigen::VectorXd projectSparserSE3StiefelAmbientToTangent(
    const Eigen::VectorXd& Xc,
    const Eigen::VectorXd& ambient_vector,
    int stiefel_rank) {
    validateStiefelState(Xc, stiefel_rank, "projectSparserSE3StiefelAmbientToTangent");
    if (ambient_vector.size() != Xc.size() || !ambient_vector.allFinite()) {
        throw std::invalid_argument(
            "projectSparserSE3StiefelAmbientToTangent: invalid ambient vector.");
    }

    const Eigen::Index stride = 3 * static_cast<Eigen::Index>(stiefel_rank);
    const Eigen::Index n = Xc.size() / stride;
    Eigen::VectorXd out(Xc.size());

    for (Eigen::Index pose = 0; pose < n; ++pose) {
        Eigen::Map<const StiefelBlock> Y(Xc.data() + stride * pose, 3, stiefel_rank);
        Eigen::Map<const StiefelBlock> G(ambient_vector.data() + stride * pose, 3, stiefel_rank);
        Eigen::Map<StiefelBlock> P(out.data() + stride * pose, 3, stiefel_rank);
        P.noalias() = G - sym(G * Y.transpose()) * Y;
    }
    return out;
}

Eigen::VectorXd applySparserSE3StiefelRiemannianHessian(
    const SparserSE3ReducedProblem& problem,
    const Eigen::VectorXd& Xc,
    const Eigen::VectorXd& eta,
    const Eigen::VectorXd& euclidean_gradient,
    int stiefel_rank,
    bool use_row_grouped_operator) {
    validateStiefelTangent(Xc, eta, stiefel_rank, "applySparserSE3StiefelRiemannianHessian");
    if (euclidean_gradient.size() != Xc.size() || !euclidean_gradient.allFinite()) {
        throw std::invalid_argument(
            "applySparserSE3StiefelRiemannianHessian: invalid Euclidean gradient.");
    }
    if (!use_row_grouped_operator) {
        throw std::invalid_argument(
            "applySparserSE3StiefelRiemannianHessian: requires row-grouped operator for D > 3.");
    }

    // Forward-declared from sparser_varpro_se3_reduced.hpp (added in Step 2)
    const Eigen::VectorXd euclidean_hessian_eta =
        2.0 * applySparserSE3ReducedNormalOperatorRowGroupedRankD(
                  problem, eta, stiefel_rank);

    const Eigen::Index stride = 3 * static_cast<Eigen::Index>(stiefel_rank);
    const Eigen::Index n = Xc.size() / stride;
    Eigen::VectorXd out(Xc.size());

    for (Eigen::Index pose = 0; pose < n; ++pose) {
        Eigen::Map<const StiefelBlock> Y(Xc.data() + stride * pose, 3, stiefel_rank);
        Eigen::Map<const StiefelBlock> G(euclidean_gradient.data() + stride * pose, 3, stiefel_rank);
        Eigen::Map<const StiefelBlock> E(eta.data() + stride * pose, 3, stiefel_rank);
        Eigen::Map<const StiefelBlock> HE(euclidean_hessian_eta.data() + stride * pose, 3, stiefel_rank);
        Eigen::Map<StiefelBlock> H_riem(out.data() + stride * pose, 3, stiefel_rank);

        const StiefelBlock corrected = HE - sym(G * Y.transpose()) * E;
        H_riem.noalias() = corrected - sym(corrected * Y.transpose()) * Y;
    }
    return out;
}

Eigen::VectorXd retractSparserSE3StiefelPolar(
    const Eigen::VectorXd& Xc,
    const Eigen::VectorXd& eta,
    int stiefel_rank,
    double step) {
    validateStiefelTangent(Xc, eta, stiefel_rank, "retractSparserSE3StiefelPolar");
    if (!std::isfinite(step)) {
        throw std::invalid_argument("retractSparserSE3StiefelPolar: step must be finite.");
    }

    const Eigen::Index stride = 3 * static_cast<Eigen::Index>(stiefel_rank);
    const Eigen::Index n = Xc.size() / stride;
    Eigen::VectorXd out(Xc.size());
    Eigen::SelfAdjointEigenSolver<Matrix3d> eig;

    for (Eigen::Index pose = 0; pose < n; ++pose) {
        Eigen::Map<const StiefelBlock> Y(Xc.data() + stride * pose, 3, stiefel_rank);
        Eigen::Map<const StiefelBlock> E(eta.data() + stride * pose, 3, stiefel_rank);
        Eigen::Map<StiefelBlock> Y_next(out.data() + stride * pose, 3, stiefel_rank);

        const StiefelBlock W = Y + step * E;
        const Matrix3d G = W * W.transpose();
        eig.computeDirect(G);
        if (eig.info() != Eigen::Success || eig.eigenvalues().minCoeff() <= 1e-15) {
            throw std::runtime_error("retractSparserSE3StiefelPolar: singular Gram matrix.");
        }
        const Eigen::Vector3d inv_sqrt = eig.eigenvalues().cwiseSqrt().cwiseInverse();
        const Matrix3d G_inv_sqrt =
            eig.eigenvectors() * inv_sqrt.asDiagonal() * eig.eigenvectors().transpose();
        const StiefelBlock Y_raw = G_inv_sqrt * W;
        Y_next.noalias() = 1.5 * Y_raw - 0.5 * (Y_raw * Y_raw.transpose()) * Y_raw;
        if ((Y_next * Y_next.transpose() - Matrix3d::Identity()).squaredNorm() > 1e-22) {
            Y_next = 1.5 * Y_next - 0.5 * (Y_next * Y_next.transpose()) * Y_next;
        }
    }
    return out;
}

double sparserSE3StiefelTangentNorm(
    const Eigen::VectorXd& eta,
    int stiefel_rank) {
    validateStiefelRank(stiefel_rank, "sparserSE3StiefelTangentNorm");
    const Eigen::Index stride = 3 * static_cast<Eigen::Index>(stiefel_rank);
    if (eta.size() == 0 || eta.size() % stride != 0 || !eta.allFinite()) {
        throw std::invalid_argument("sparserSE3StiefelTangentNorm: invalid vector.");
    }
    return eta.norm();
}

Eigen::VectorXd sampleRandomSparserSE3Stiefel(
    int num_poses,
    int stiefel_rank,
    unsigned int seed,
    bool fix_first_pose) {
    validateStiefelRank(stiefel_rank, "sampleRandomSparserSE3Stiefel");
    if (num_poses <= 0) {
        throw std::invalid_argument("sampleRandomSparserSE3Stiefel: num_poses must be positive.");
    }

    std::mt19937 rng(seed);
    std::normal_distribution<double> normal(0.0, 1.0);

    const Eigen::Index stride = 3 * static_cast<Eigen::Index>(stiefel_rank);
    Eigen::VectorXd Xc = Eigen::VectorXd::Zero(stride * num_poses);
    Eigen::SelfAdjointEigenSolver<Matrix3d> eig;

    for (int pose = 0; pose < num_poses; ++pose) {
        Eigen::Map<StiefelBlock> Y(Xc.data() + stride * pose, 3, stiefel_rank);
        if (pose == 0 && fix_first_pose) {
            Y.setZero();
            Y.leftCols<3>().setIdentity();
            continue;
        }
        StiefelBlock A(3, stiefel_rank);
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < stiefel_rank; ++c) {
                A(r, c) = normal(rng);
            }
        }
        eig.computeDirect(A * A.transpose());
        const Eigen::Vector3d inv_sqrt = eig.eigenvalues().cwiseSqrt().cwiseInverse();
        const Matrix3d G_inv_sqrt =
            eig.eigenvectors() * inv_sqrt.asDiagonal() * eig.eigenvectors().transpose();
        const StiefelBlock Y_raw = G_inv_sqrt * A;
        Y.noalias() = 1.5 * Y_raw - 0.5 * (Y_raw * Y_raw.transpose()) * Y_raw;
    }
    return Xc;
}

Eigen::VectorXd roundSparserSE3StiefelToSO3(
    const Eigen::VectorXd& Xc_stiefel,
    int stiefel_rank) {
    validateStiefelState(Xc_stiefel, stiefel_rank, "roundSparserSE3StiefelToSO3");

    const Eigen::Index stride = 3 * static_cast<Eigen::Index>(stiefel_rank);
    const Eigen::Index n = Xc_stiefel.size() / stride;

    // Align D x 3 column subspace with pose 0 so Y_0 rounds to I_3.
    Eigen::Map<const StiefelBlock> Y0(Xc_stiefel.data(), 3, stiefel_rank);
    Eigen::JacobiSVD<Eigen::MatrixXd> svd0(Y0, Eigen::ComputeThinU | Eigen::ComputeThinV);
    Eigen::MatrixXd V_gauge = svd0.matrixV().leftCols(3) * svd0.matrixU().transpose();
    const Matrix3d R0_raw = Y0 * V_gauge;
    if (R0_raw.determinant() < 0.0) {
        V_gauge.col(2) *= -1.0;
    }

    Eigen::VectorXd out(9 * n);
    for (Eigen::Index pose = 0; pose < n; ++pose) {
        Eigen::Map<const StiefelBlock> Yi(Xc_stiefel.data() + stride * pose, 3, stiefel_rank);
        const Matrix3d M = Yi * V_gauge;

        Eigen::JacobiSVD<Matrix3d> svd(M, Eigen::ComputeFullU | Eigen::ComputeFullV);
        Matrix3d R = svd.matrixU() * svd.matrixV().transpose();
        if (R.determinant() < 0.0) {
            Matrix3d U_fix = svd.matrixU();
            U_fix.col(2) *= -1.0;
            R = U_fix * svd.matrixV().transpose();
        }
        // Note: in RowMajor Stiefel layout, Y_i(axis, d) corresponds to R_i^T(axis, d)
        // when D=3; transpose back so out matches canonical ColumnMajor R_i in SO(3)^N.
        setBlock(out, pose, R.transpose());
    }
    return out;
}
}  // namespace cora_symforce
