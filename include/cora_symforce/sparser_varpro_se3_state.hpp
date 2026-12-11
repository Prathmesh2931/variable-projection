#pragma once

#include <cstddef>

#include <Eigen/Core>

namespace cora_symforce {

/**
 * SE(3) pose state.
 *
 * R: 3x3 rotation matrix in SO(3).
 * t: 3D translation vector.
 *
 * Ambient storage uses 9 rotation entries and 3 translation entries.
 * The actual pose has 6 degrees of freedom.
 */
struct Pose3State {
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t = Eigen::Vector3d::Zero();
};

/**
 * Relative SE(3) measurement between poses i and j.
 *
 * R: measured relative rotation.
 * t: measured relative translation.
 * kappa: scalar rotation precision.
 * tau: scalar translation precision.
 *
 * This initial implementation uses separate scalar weights.
 */
struct RelativePoseMeasurement3 {
    std::size_t i = 0;
    std::size_t j = 0;

    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t = Eigen::Vector3d::Zero();

    double kappa = 1.0;
    double tau = 1.0;
};

}  // namespace cora_symforce
