#pragma once

#include <Eigen/Core>
#include <Eigen/SparseCore>

#include <vector>

#include "cora_symforce/sparser_varpro_se3_coefficients.hpp"

namespace cora_symforce {

using SparserSE3SparseMatrix =
    Eigen::SparseMatrix<double, Eigen::ColMajor, int>;

/**
 * Global SE(3) pose-graph coefficient matrices.
 *
 * Xc = [vec(R0), vec(R1), ..., vec(Rn)]
 *
 * Xf = [t0, t1, ..., tn]
 *
 * Residual ordering:
 *   12 rows per measurement.
 *
 * Ac: (12*m) x (9*n)
 * Af: (12*m) x (3*n)
 */
struct SparserSE3GraphAssembly {
    SparserSE3SparseMatrix Ac;
    SparserSE3SparseMatrix Af;

    int num_poses = 0;
    int num_edges = 0;
};

/**
 * Assemble local SE(3) edge blocks into global sparse matrices.
 *
 * Duplicate triplets are summed. This supports self-edges
 * where measurement.i == measurement.j.
 */
SparserSE3GraphAssembly assembleSparserSE3Graph(
    const std::vector<Pose3State>& poses,
    const std::vector<RelativePoseMeasurement3>& measurements);

/**
 * Pack all rotations into global column-major ambient ordering.
 */
Eigen::VectorXd packSparserSE3GraphRotations(
    const std::vector<Pose3State>& poses);

/**
 * Pack all translations into global pose ordering.
 */
Eigen::VectorXd packSparserSE3GraphTranslations(
    const std::vector<Pose3State>& poses);

/**
 * Evaluate the complete graph residual:
 *
 *   Ac * Xc + Af * Xf
 */
Eigen::VectorXd evaluateSparserSE3AmbientGraph(
    const SparserSE3GraphAssembly& assembly,
    const std::vector<Pose3State>& poses);

}  // namespace cora_symforce
