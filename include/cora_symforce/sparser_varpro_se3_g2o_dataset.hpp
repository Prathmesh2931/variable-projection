#pragma once

#include <Eigen/Core>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "cora_symforce/sparser_varpro_se3_state.hpp"

namespace cora_symforce {

using SparserSE3InformationMatrix =
    Eigen::Matrix<double, 6, 6>;

/**
 * One EDGE_SE3:QUAT record from a g2o dataset.
 *
 * measurement:
 *   Uses contiguous internal pose indices.
 *   Contains the relative SE(3) measurement.
 *   tau is extracted from the translational information block.
 *   kappa is set to zero because this dataset representation
 *   is being used for translation-only variable projection.
 *
 * information:
 *   Preserves the complete original 6x6 information matrix,
 *   including its rotational block.
 *
 * source_vertex_i / source_vertex_j:
 *   Original vertex IDs from the g2o file.
 */
struct SparserSE3G2oEdge {
    RelativePoseMeasurement3 measurement;

    SparserSE3InformationMatrix information =
        SparserSE3InformationMatrix::Zero();

    std::int64_t source_vertex_i = -1;
    std::int64_t source_vertex_j = -1;

    std::size_t source_line = 0;
};

/**
 * Parsed SE(3) g2o pose graph.
 *
 * vertex_ids[index] gives the original g2o vertex ID
 * corresponding to poses[index].
 *
 * Vertices are stored in ascending original-ID order.
 * Edge measurements use contiguous internal indices.
 */
struct SparserSE3G2oDataset {
    std::vector<Pose3State> poses;
    std::vector<std::int64_t> vertex_ids;

    std::vector<SparserSE3G2oEdge> edges;

    // Original IDs from optional FIX records.
    std::vector<std::int64_t> fixed_vertex_ids;
};

/**
 * Numerical tolerances used when validating information matrices.
 *
 * The translational block must satisfy:
 *
 *   Omega_tt = tau * I_3
 *
 * The translation-rotation cross block must be zero:
 *
 *   Omega_tr = 0
 *
 * The rotational block is preserved without imposing
 * an isotropy assumption.
 */
struct SparserSE3G2oLoadOptions {
    double relative_tolerance = 1e-10;
    double absolute_tolerance = 1e-12;
    bool allow_trace_projected_weights = false;
};

/**
 * Load a g2o SE(3) pose graph.
 *
 * Supported records:
 *   VERTEX_SE3:QUAT
 *   EDGE_SE3:QUAT
 *   FIX
 *
 * Quaternion order in the file:
 *   qx qy qz qw
 *
 * Information matrix:
 *   21 upper-triangular entries, row-wise.
 *
 * Edges are accepted only when:
 *   1. The translational information block is tau * I_3.
 *   2. tau is non-negative.
 *   3. Translation-rotation information coupling is zero
 *      within the configured tolerances.
 *
 * The complete information matrix is retained for every edge.
 *
 * Throws std::runtime_error for malformed or unsupported records,
 * invalid quaternions, missing vertices, or incompatible weights.
 */
SparserSE3G2oDataset loadSparserSE3G2oDataset(
    const std::string& filepath,
    const SparserSE3G2oLoadOptions& options = {});

}  // namespace cora_symforce
