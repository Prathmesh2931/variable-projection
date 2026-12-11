#include "cora_symforce/sparser_varpro_se3_graph.hpp"

#include <limits>
#include <stdexcept>
#include <vector>

namespace cora_symforce {
namespace {

void validateGraphDimensions(
    std::size_t num_poses,
    std::size_t num_edges) {

    const auto max_int =
        static_cast<std::size_t>(
            std::numeric_limits<int>::max());

    if (num_poses > max_int / 9 ||
        num_edges > max_int / 12) {
        throw std::length_error(
            "SPARSER SE3 graph: dimensions exceed Eigen int index range.");
    }
}

void validateMeasurementIndices(
    const std::vector<Pose3State>& poses,
    const RelativePoseMeasurement3& measurement) {

    if (measurement.i >= poses.size() ||
        measurement.j >= poses.size()) {
        throw std::out_of_range(
            "SPARSER SE3 graph: measurement references invalid pose.");
    }
}

using Triplet = Eigen::Triplet<double, int>;

template <typename Derived>
void appendDenseBlock(
    const Eigen::MatrixBase<Derived>& block,
    int row_offset,
    int col_offset,
    std::vector<Triplet>& triplets) {

    for (int row = 0; row < block.rows(); ++row) {
        for (int col = 0; col < block.cols(); ++col) {
            const double value = block(row, col);

            if (value != 0.0) {
                triplets.emplace_back(
                    row_offset + row,
                    col_offset + col,
                    value);
            }
        }
    }
}

}  // namespace

SparserSE3GraphAssembly assembleSparserSE3Graph(
    const std::vector<Pose3State>& poses,
    const std::vector<RelativePoseMeasurement3>& measurements) {

    validateGraphDimensions(poses.size(), measurements.size());

    SparserSE3GraphAssembly assembly;

    assembly.num_poses = static_cast<int>(poses.size());
    assembly.num_edges = static_cast<int>(measurements.size());

    const int num_rows = 12 * assembly.num_edges;
    const int num_rotation_cols = 9 * assembly.num_poses;
    const int num_translation_cols = 3 * assembly.num_poses;

    std::vector<Triplet> Ac_triplets;
    std::vector<Triplet> Af_triplets;

    Ac_triplets.reserve(measurements.size() * 189);
    Af_triplets.reserve(measurements.size() * 18);

    for (std::size_t edge = 0;
         edge < measurements.size();
         ++edge) {

        const auto& measurement = measurements[edge];

        validateMeasurementIndices(poses, measurement);

        const SparserSE3EdgeBlocks blocks =
            buildSparserSE3EdgeBlocks(measurement);

        const int row_offset =
            12 * static_cast<int>(edge);

        const int rotation_i_offset =
            9 * static_cast<int>(measurement.i);

        const int rotation_j_offset =
            9 * static_cast<int>(measurement.j);

        const int translation_i_offset =
            3 * static_cast<int>(measurement.i);

        const int translation_j_offset =
            3 * static_cast<int>(measurement.j);

        // Rotation block for pose i.
        appendDenseBlock(
            blocks.Ac.block<12, 9>(0, 0),
            row_offset,
            rotation_i_offset,
            Ac_triplets);

        // Rotation block for pose j.
        appendDenseBlock(
            blocks.Ac.block<12, 9>(0, 9),
            row_offset,
            rotation_j_offset,
            Ac_triplets);

        // Translation block for pose i.
        appendDenseBlock(
            blocks.Af.block<12, 3>(0, 0),
            row_offset,
            translation_i_offset,
            Af_triplets);

        // Translation block for pose j.
        appendDenseBlock(
            blocks.Af.block<12, 3>(0, 3),
            row_offset,
            translation_j_offset,
            Af_triplets);
    }

    assembly.Ac.resize(num_rows, num_rotation_cols);
    assembly.Af.resize(num_rows, num_translation_cols);

    assembly.Ac.setFromTriplets(
        Ac_triplets.begin(),
        Ac_triplets.end(),
        [](double a, double b) { return a + b; });

    assembly.Af.setFromTriplets(
        Af_triplets.begin(),
        Af_triplets.end(),
        [](double a, double b) { return a + b; });

    assembly.Ac.makeCompressed();
    assembly.Af.makeCompressed();

    return assembly;
}

Eigen::VectorXd packSparserSE3GraphRotations(
    const std::vector<Pose3State>& poses) {

    if (poses.size() >
        static_cast<std::size_t>(
            std::numeric_limits<Eigen::Index>::max() / 9)) {
        throw std::length_error(
            "SPARSER SE3 graph: rotation vector too large.");
    }

    Eigen::VectorXd result(
        static_cast<Eigen::Index>(9 * poses.size()));

    for (std::size_t i = 0; i < poses.size(); ++i) {
        result.segment<9>(9 * static_cast<Eigen::Index>(i)) =
            packSparserSE3Rotation(poses[i].R);
    }

    return result;
}

Eigen::VectorXd packSparserSE3GraphTranslations(
    const std::vector<Pose3State>& poses) {

    if (poses.size() >
        static_cast<std::size_t>(
            std::numeric_limits<Eigen::Index>::max() / 3)) {
        throw std::length_error(
            "SPARSER SE3 graph: translation vector too large.");
    }

    Eigen::VectorXd result(
        static_cast<Eigen::Index>(3 * poses.size()));

    for (std::size_t i = 0; i < poses.size(); ++i) {
        result.segment<3>(3 * static_cast<Eigen::Index>(i)) =
            poses[i].t;
    }

    return result;
}

Eigen::VectorXd evaluateSparserSE3AmbientGraph(
    const SparserSE3GraphAssembly& assembly,
    const std::vector<Pose3State>& poses) {

    if (assembly.num_poses != static_cast<int>(poses.size())) {
        throw std::invalid_argument(
            "SPARSER SE3 graph: pose count does not match assembly.");
    }

    if (assembly.Ac.rows() != assembly.Af.rows() ||
        assembly.Ac.cols() != 9 * assembly.num_poses ||
        assembly.Af.cols() != 3 * assembly.num_poses ||
        assembly.Ac.rows() != 12 * assembly.num_edges) {
        throw std::invalid_argument(
            "SPARSER SE3 graph: inconsistent assembly dimensions.");
    }

    const Eigen::VectorXd Xc =
        packSparserSE3GraphRotations(poses);

    const Eigen::VectorXd Xf =
        packSparserSE3GraphTranslations(poses);

    return assembly.Ac * Xc + assembly.Af * Xf;
}

}  // namespace cora_symforce
