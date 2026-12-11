#include "cora_symforce/sparser_varpro_se3_coefficients.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace cora_symforce {
namespace {

void validateMeasurement(
    const RelativePoseMeasurement3& measurement) {

    if (!measurement.R.allFinite() ||
        !measurement.t.allFinite()) {
        throw std::invalid_argument(
            "SPARSER SE3 edge: non-finite measurement.");
    }

    if (!std::isfinite(measurement.kappa) ||
        !std::isfinite(measurement.tau) ||
        measurement.kappa < 0.0 ||
        measurement.tau < 0.0) {
        throw std::invalid_argument(
            "SPARSER SE3 edge: weights must be finite "
            "and non-negative.");
    }
}

void validatePose(const Pose3State& pose) {
    if (!pose.R.allFinite() || !pose.t.allFinite()) {
        throw std::invalid_argument(
            "SPARSER SE3 edge: pose contains non-finite values.");
    }
}

void validateEdgeIndices(
    const std::vector<Pose3State>& poses,
    const RelativePoseMeasurement3& measurement) {

    if (measurement.i >= poses.size() ||
        measurement.j >= poses.size()) {
        throw std::out_of_range(
            "SPARSER SE3 edge: invalid pose index.");
    }
}

/**
 * Construct K such that:
 *
 *   vec(R * Z) = K * vec(R)
 *
 * For column-major vectorization:
 *
 *   K = Z^T kron I_3
 */
Eigen::Matrix<double, 9, 9> rotationProductCoefficient(
    const Eigen::Matrix3d& Z) {

    Eigen::Matrix<double, 9, 9> K =
        Eigen::Matrix<double, 9, 9>::Zero();

    for (int j = 0; j < 3; ++j) {
        for (int i = 0; i < 3; ++i) {
            for (int k = 0; k < 3; ++k) {
                K(3 * j + i, 3 * k + i) = Z(k, j);
            }
        }
    }

    return K;
}

/**
 * Construct D such that:
 *
 *   R * t = D * vec(R)
 *
 * for column-major vec(R).
 */
Eigen::Matrix<double, 3, 9> translationRotationCoefficient(
    const Eigen::Vector3d& t) {

    Eigen::Matrix<double, 3, 9> D =
        Eigen::Matrix<double, 3, 9>::Zero();

    for (int i = 0; i < 3; ++i) {
        for (int k = 0; k < 3; ++k) {
            D(i, 3 * k + i) = t(k);
        }
    }

    return D;
}

}  // namespace

SparserSE3RotationVector packSparserSE3Rotation(
    const Eigen::Matrix3d& R) {

    SparserSE3RotationVector result;

    for (int j = 0; j < 3; ++j) {
        for (int i = 0; i < 3; ++i) {
            result(3 * j + i) = R(i, j);
        }
    }

    return result;
}

SparserSE3EdgeBlocks buildSparserSE3EdgeBlocks(
    const RelativePoseMeasurement3& measurement) {

    validateMeasurement(measurement);

    SparserSE3EdgeBlocks blocks;

    const double sqrt_kappa = std::sqrt(measurement.kappa);
    const double sqrt_tau = std::sqrt(measurement.tau);

    const Eigen::Matrix<double, 9, 9> K =
        rotationProductCoefficient(measurement.R);

    const Eigen::Matrix<double, 3, 9> D =
        translationRotationCoefficient(measurement.t);

    // Rotation residual:
    //
    // sqrt(kappa) * vec(R_j - R_i * R_measurement)

    blocks.Ac.block<9, 9>(0, 0) = -sqrt_kappa * K;
    blocks.Ac.block<9, 9>(0, 9) =
        sqrt_kappa * Eigen::Matrix<double, 9, 9>::Identity();

    // Translation residual:
    //
    // sqrt(tau) * (t_j - t_i - R_i * t_measurement)

    blocks.Ac.block<3, 9>(9, 0) = -sqrt_tau * D;

    blocks.Af.block<3, 3>(9, 0) =
        -sqrt_tau * Eigen::Matrix3d::Identity();

    blocks.Af.block<3, 3>(9, 3) =
        sqrt_tau * Eigen::Matrix3d::Identity();

    return blocks;
}

SparserSE3EdgeResidual evaluateSparserSE3DirectEdge(
    const std::vector<Pose3State>& poses,
    const RelativePoseMeasurement3& measurement) {

    validateMeasurement(measurement);
    validateEdgeIndices(poses, measurement);

    const Pose3State& pose_i = poses[measurement.i];
    const Pose3State& pose_j = poses[measurement.j];

    validatePose(pose_i);
    validatePose(pose_j);

    SparserSE3EdgeResidual residual;

    const Eigen::Matrix3d rotation_error =
        pose_j.R - pose_i.R * measurement.R;

    const Eigen::Vector3d translation_error =
        pose_j.t - pose_i.t - pose_i.R * measurement.t;

    residual.head<9>() =
        std::sqrt(measurement.kappa) *
        packSparserSE3Rotation(rotation_error);

    residual.tail<3>() =
        std::sqrt(measurement.tau) * translation_error;

    return residual;
}

SparserSE3EdgeResidual evaluateSparserSE3AmbientEdge(
    const std::vector<Pose3State>& poses,
    const RelativePoseMeasurement3& measurement) {

    validateMeasurement(measurement);
    validateEdgeIndices(poses, measurement);

    const Pose3State& pose_i = poses[measurement.i];
    const Pose3State& pose_j = poses[measurement.j];

    validatePose(pose_i);
    validatePose(pose_j);

    const SparserSE3EdgeBlocks blocks =
        buildSparserSE3EdgeBlocks(measurement);

    Eigen::Matrix<double, 18, 1> Xc;
    Xc.segment<9>(0) = packSparserSE3Rotation(pose_i.R);
    Xc.segment<9>(9) = packSparserSE3Rotation(pose_j.R);

    Eigen::Matrix<double, 6, 1> Xf;
    Xf.segment<3>(0) = pose_i.t;
    Xf.segment<3>(3) = pose_j.t;

    return blocks.Ac * Xc + blocks.Af * Xf;
}

SparserSE3EdgeCheck checkSparserSE3Edge(
    const std::vector<Pose3State>& poses,
    const RelativePoseMeasurement3& measurement,
    double tolerance) {

    if (!std::isfinite(tolerance) || tolerance < 0.0) {
        throw std::invalid_argument(
            "SPARSER SE3 edge: tolerance must be finite "
            "and non-negative.");
    }

    SparserSE3EdgeCheck check;

    check.direct_residual =
        evaluateSparserSE3DirectEdge(poses, measurement);

    check.coefficient_residual =
        evaluateSparserSE3AmbientEdge(poses, measurement);

    check.absolute_error =
        (check.direct_residual - check.coefficient_residual).norm();

    check.relative_error =
        check.absolute_error /
        std::max(1.0, check.direct_residual.norm());

    check.passed = check.relative_error <= tolerance;

    return check;
}

}  // namespace cora_symforce
