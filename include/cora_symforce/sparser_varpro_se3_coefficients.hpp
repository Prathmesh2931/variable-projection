#pragma once

#include <Eigen/Core>

#include <vector>

#include "cora_symforce/sparser_varpro_se3_state.hpp"

namespace cora_symforce {

using SparserSE3RotationVector =
    Eigen::Matrix<double, 9, 1>;

using SparserSE3EdgeAc =
    Eigen::Matrix<double, 12, 18>;

using SparserSE3EdgeAf =
    Eigen::Matrix<double, 12, 6>;

using SparserSE3EdgeResidual =
    Eigen::Matrix<double, 12, 1>;

/**
 * Local ambient coefficient blocks for one SE(3) edge.
 *
 * Xc ordering:
 *   [vec(R_i), vec(R_j)]
 *
 * Xf ordering:
 *   [t_i.x, t_i.y, t_i.z, t_j.x, t_j.y, t_j.z]
 *
 * Residual ordering:
 *   [weighted rotation residual (9),
 *    weighted translation residual (3)]
 *
 * r_ij = Ac * Xc + Af * Xf
 *
 * Ac: 12 x 18
 * Af: 12 x 6
 */
struct SparserSE3EdgeBlocks {
    SparserSE3EdgeAc Ac = SparserSE3EdgeAc::Zero();
    SparserSE3EdgeAf Af = SparserSE3EdgeAf::Zero();
};

/**
 * Numerical comparison between direct residual evaluation
 * and analytical coefficient evaluation.
 */
struct SparserSE3EdgeCheck {
    SparserSE3EdgeResidual direct_residual =
        SparserSE3EdgeResidual::Zero();

    SparserSE3EdgeResidual coefficient_residual =
        SparserSE3EdgeResidual::Zero();

    double absolute_error = 0.0;
    double relative_error = 0.0;

    bool passed = false;
};

/**
 * Column-major vectorization:
 *
 * vec(R) = [R00, R10, R20, R01, R11, R21,
 *           R02, R12, R22]^T
 */
SparserSE3RotationVector packSparserSE3Rotation(
    const Eigen::Matrix3d& R);

/**
 * Build analytical local coefficient blocks.
 *
 * Uses:
 *   measurement.R
 *   measurement.t
 *   measurement.kappa
 *   measurement.tau
 *
 * Rejects non-finite measurements and negative weights.
 */
SparserSE3EdgeBlocks buildSparserSE3EdgeBlocks(
    const RelativePoseMeasurement3& measurement);

/**
 * Direct weighted residual evaluation.
 *
 * The measurement's pose indices determine the two states.
 */
SparserSE3EdgeResidual evaluateSparserSE3DirectEdge(
    const std::vector<Pose3State>& poses,
    const RelativePoseMeasurement3& measurement);

/**
 * Evaluate the same edge using:
 *
 *   Ac * Xc + Af * Xf
 */
SparserSE3EdgeResidual evaluateSparserSE3AmbientEdge(
    const std::vector<Pose3State>& poses,
    const RelativePoseMeasurement3& measurement);

/**
 * Compare direct residual evaluation with the analytical
 * coefficient formulation.
 */
SparserSE3EdgeCheck checkSparserSE3Edge(
    const std::vector<Pose3State>& poses,
    const RelativePoseMeasurement3& measurement,
    double tolerance = 1e-12);

}  // namespace cora_symforce
