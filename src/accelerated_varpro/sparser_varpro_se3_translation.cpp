#include "cora_symforce/sparser_varpro_se3_translation.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/SparseCholesky>

namespace cora_symforce {
namespace {

class DisjointSet {
public:
    explicit DisjointSet(int n)
        : parent_(static_cast<std::size_t>(n)),
          rank_(static_cast<std::size_t>(n), 0) {
        std::iota(parent_.begin(), parent_.end(), 0);
    }

    int find(int x) {
        const std::size_t index = static_cast<std::size_t>(x);

        if (parent_[index] != x) {
            parent_[index] = find(parent_[index]);
        }

        return parent_[index];
    }

    void unite(int a, int b) {
        a = find(a);
        b = find(b);

        if (a == b) {
            return;
        }

        const std::size_t ia = static_cast<std::size_t>(a);
        const std::size_t ib = static_cast<std::size_t>(b);

        if (rank_[ia] < rank_[ib]) {
            std::swap(a, b);
        }

        const std::size_t root_a = static_cast<std::size_t>(a);
        const std::size_t root_b = static_cast<std::size_t>(b);

        parent_[root_b] = a;

        if (rank_[root_a] == rank_[root_b]) {
            ++rank_[root_a];
        }
    }

private:
    std::vector<int> parent_;
    std::vector<int> rank_;
};

double relativeSparseError(
    const SparserSE3SparseMatrix& reference,
    const SparserSE3SparseMatrix& approximation) {

    if (reference.rows() != approximation.rows() ||
        reference.cols() != approximation.cols()) {
        throw std::invalid_argument(
            "SE3 translation: sparse matrix dimension mismatch.");
    }

    const SparserSE3SparseMatrix difference =
        reference - approximation;

    return difference.norm() /
        std::max(1.0, reference.norm());
}

void validateInput(
    const SparserSE3GraphAssembly& assembly,
    const std::vector<RelativePoseMeasurement3>& measurements,
    double tolerance) {

    if (assembly.num_poses < 0 || assembly.num_edges < 0) {
        throw std::invalid_argument(
            "SE3 translation: negative graph dimensions.");
    }

    if (assembly.num_poses >
            std::numeric_limits<int>::max() / 9 ||
        assembly.num_edges >
            std::numeric_limits<int>::max() / 12) {
        throw std::length_error(
            "SE3 translation: graph dimensions exceed Eigen index range.");
    }

    if (static_cast<int>(measurements.size()) != assembly.num_edges) {
        throw std::invalid_argument(
            "SE3 translation: measurement count mismatch.");
    }

    const int expected_rows = 12 * assembly.num_edges;
    const int expected_Af_cols = 3 * assembly.num_poses;
    const int expected_Ac_cols = 9 * assembly.num_poses;

    if (assembly.Ac.rows() != expected_rows ||
        assembly.Ac.cols() != expected_Ac_cols ||
        assembly.Af.rows() != expected_rows ||
        assembly.Af.cols() != expected_Af_cols) {
        throw std::invalid_argument(
            "SE3 translation: inconsistent graph assembly dimensions.");
    }

    if (!std::isfinite(tolerance) || tolerance < 0.0) {
        throw std::invalid_argument(
            "SE3 translation: invalid tolerance.");
    }

    for (const auto& measurement : measurements) {
        if (measurement.i >=
                static_cast<std::size_t>(assembly.num_poses) ||
            measurement.j >=
                static_cast<std::size_t>(assembly.num_poses)) {
            throw std::out_of_range(
                "SE3 translation: invalid measurement pose index.");
        }

        if (!std::isfinite(measurement.tau) ||
            measurement.tau < 0.0) {
            throw std::invalid_argument(
                "SE3 translation: tau must be finite and non-negative.");
        }
    }
}

}  // namespace

SparserSE3TranslationFactorization
factorizeSparserSE3Translations(
    const SparserSE3GraphAssembly& assembly,
    const std::vector<RelativePoseMeasurement3>& measurements,
    double tolerance) {

    validateInput(assembly, measurements, tolerance);

    const int n = assembly.num_poses;
    const int m = assembly.num_edges;
    const int rows = 12 * m;
    const int full_translation_columns = 3 * n;

    using SparseMatrix = SparserSE3SparseMatrix;
    using Triplet = Eigen::Triplet<double, int>;

    SparserSE3TranslationFactorization result;

    result.num_poses = n;
    result.num_edges = m;

    // --------------------------------------------------------
    // 1. Translation-connected components.
    // --------------------------------------------------------

    DisjointSet dsu(n);

    for (const auto& measurement : measurements) {
        if (measurement.tau > 0.0) {
            dsu.unite(
                static_cast<int>(measurement.i),
                static_cast<int>(measurement.j));
        }
    }

    // Smallest pose index becomes the component anchor.
    std::vector<int> smallest_by_root(
        static_cast<std::size_t>(n), n);

    for (int pose = 0; pose < n; ++pose) {
        const int root = dsu.find(pose);

        int& smallest =
            smallest_by_root[static_cast<std::size_t>(root)];

        smallest = std::min(smallest, pose);
    }

    result.anchor_by_pose.resize(static_cast<std::size_t>(n));

    for (int pose = 0; pose < n; ++pose) {
        const int root = dsu.find(pose);

        result.anchor_by_pose[static_cast<std::size_t>(pose)] =
            smallest_by_root[static_cast<std::size_t>(root)];
    }

    for (int pose = 0; pose < n; ++pose) {
        if (result.anchor_by_pose[static_cast<std::size_t>(pose)] == pose) {
            ++result.num_components;
        }
    }

    // --------------------------------------------------------
    // 2. Assign three reduced coordinates per free pose.
    // --------------------------------------------------------

    result.reduced_col_by_pose.assign(
        static_cast<std::size_t>(n), -1);

    int free_pose_count = 0;

    for (int pose = 0; pose < n; ++pose) {
        const int anchor =
            result.anchor_by_pose[static_cast<std::size_t>(pose)];

        if (pose == anchor) {
            continue;
        }

        result.reduced_col_by_pose[static_cast<std::size_t>(pose)] =
            3 * free_pose_count;

        ++free_pose_count;
    }

    result.num_free_translation_poses = free_pose_count;

    const int reduced_dimension = 3 * free_pose_count;

    // --------------------------------------------------------
    // 3. Construct C by selecting non-anchor columns of Af.
    // --------------------------------------------------------

    result.C.resize(rows, reduced_dimension);

    std::vector<Triplet> c_triplets;
    c_triplets.reserve(
        static_cast<std::size_t>(assembly.Af.nonZeros()));

    for (int pose = 0; pose < n; ++pose) {
        const int reduced_base =
            result.reduced_col_by_pose[static_cast<std::size_t>(pose)];

        if (reduced_base < 0) {
            continue;
        }

        for (int axis = 0; axis < 3; ++axis) {
            const int source_column = 3 * pose + axis;
            const int target_column = reduced_base + axis;

            for (SparseMatrix::InnerIterator it(
                     assembly.Af, source_column);
                 it; ++it) {

                c_triplets.emplace_back(
                    it.row(), target_column, it.value());
            }
        }
    }

    result.C.setFromTriplets(
        c_triplets.begin(), c_triplets.end());

    result.C.makeCompressed();

    // --------------------------------------------------------
    // 3b. Construct scalar weighted translation incidence D.
    //
    // C stores three identical coordinate copies of this
    // scalar incidence matrix:
    //
    //     C^T C = L_t kron I_3
    //
    // The scalar column k corresponds to full columns
    // 3*k, 3*k+1, and 3*k+2 in C.
    // --------------------------------------------------------

    result.D.resize(m, free_pose_count);

    std::vector<Triplet> d_triplets;
    d_triplets.reserve(2 * measurements.size());

    for (int edge = 0; edge < m; ++edge) {
        const auto& measurement =
            measurements[static_cast<std::size_t>(edge)];

        if (!std::isfinite(measurement.tau) ||
            measurement.tau < 0.0) {
            throw std::invalid_argument(
                "SE3 translation: invalid scalar translation weight.");
        }

        if (measurement.tau == 0.0) {
            continue;
        }

        const double sqrt_tau = std::sqrt(measurement.tau);

        const int i = static_cast<int>(measurement.i);
        const int j = static_cast<int>(measurement.j);

        const int base_i =
            result.reduced_col_by_pose[static_cast<std::size_t>(i)];

        const int base_j =
            result.reduced_col_by_pose[static_cast<std::size_t>(j)];

        if (base_i >= 0) {
            d_triplets.emplace_back(edge, base_i / 3, -sqrt_tau);
        }

        if (base_j >= 0) {
            d_triplets.emplace_back(edge, base_j / 3, sqrt_tau);
        }
    }

    result.D.setFromTriplets(
        d_triplets.begin(), d_triplets.end());

    result.D.makeCompressed();

    // Independently reconstruct the expected 12-row-per-edge
    // translation coefficient matrix from the scalar incidence.
    //
    // This explicitly verifies that the Kronecker assumption
    // agrees with the assembled C matrix.

    std::vector<Triplet> expanded_triplets;
    expanded_triplets.reserve(
        static_cast<std::size_t>(3 * result.D.nonZeros()));

    for (int scalar_col = 0;
         scalar_col < result.D.outerSize();
         ++scalar_col) {

        for (SparseMatrix::InnerIterator it(result.D, scalar_col);
             it; ++it) {

            const int edge = static_cast<int>(it.row());

            for (int axis = 0; axis < 3; ++axis) {
                expanded_triplets.emplace_back(
                    12 * edge + 9 + axis,
                    3 * scalar_col + axis,
                    it.value());
            }
        }
    }

    SparseMatrix expanded_C(rows, reduced_dimension);

    expanded_C.setFromTriplets(
        expanded_triplets.begin(), expanded_triplets.end());

    expanded_C.makeCompressed();

    result.kronecker_structure_relative_error =
        relativeSparseError(result.C, expanded_C);

    if (result.kronecker_structure_relative_error > tolerance) {
        throw std::runtime_error(
            "SE3 translation: scalar incidence does not reproduce C. "
            "Relative error = " +
            std::to_string(
                result.kronecker_structure_relative_error));
    }


    // --------------------------------------------------------
    // 4. Construct R: q_p = t_p - t_component_anchor.
    // --------------------------------------------------------

    result.R.resize(reduced_dimension, full_translation_columns);

    std::vector<Triplet> r_triplets;
    r_triplets.reserve(
        static_cast<std::size_t>(6 * free_pose_count));

    for (int pose = 0; pose < n; ++pose) {
        const int reduced_base =
            result.reduced_col_by_pose[static_cast<std::size_t>(pose)];

        if (reduced_base < 0) {
            continue;
        }

        const int anchor =
            result.anchor_by_pose[static_cast<std::size_t>(pose)];

        for (int axis = 0; axis < 3; ++axis) {
            const int reduced_row = reduced_base + axis;
            const int pose_column = 3 * pose + axis;
            const int anchor_column = 3 * anchor + axis;

            r_triplets.emplace_back(
                reduced_row, pose_column, 1.0);

            r_triplets.emplace_back(
                reduced_row, anchor_column, -1.0);
        }
    }

    result.R.setFromTriplets(
        r_triplets.begin(), r_triplets.end());

    result.R.makeCompressed();

    // --------------------------------------------------------
    // 5. Verify Af = C R.
    // --------------------------------------------------------

    const SparseMatrix reconstructed_Af =
        result.C * result.R;

    result.factorization_relative_error =
        relativeSparseError(assembly.Af, reconstructed_Af);

    if (result.factorization_relative_error > tolerance) {
        throw std::runtime_error(
            "SE3 translation: Af != C*R. Relative error = " +
            std::to_string(result.factorization_relative_error));
    }

    // --------------------------------------------------------

    // --------------------------------------------------------
    // 6. Scalar translation metric.
    //
    //     G_scalar = D^T D
    //
    // The original vector metric is permutation-equivalent to
    // I_3 kron G_scalar.
    // --------------------------------------------------------

    result.G_scalar = result.D.transpose() * result.D;
    result.G_scalar.makeCompressed();

    // --------------------------------------------------------
    // 7. Sparse Cholesky of the scalar Laplacian.
    // --------------------------------------------------------

    const int scalar_dimension = free_pose_count;

    result.L_scalar.resize(
        scalar_dimension, scalar_dimension);

    if (scalar_dimension > 0) {
        Eigen::SimplicialLLT<SparseMatrix> llt;

        llt.compute(result.G_scalar);

        if (llt.info() != Eigen::Success) {
            throw std::runtime_error(
                "SE3 translation: scalar Laplacian Cholesky failed.");
        }

        result.L_scalar = llt.matrixL();
        result.L_scalar.makeCompressed();

        result.permutationP = llt.permutationP();
        result.cholesky_computed = true;

        const SparseMatrix permuted_G =
            result.permutationP *
            result.G_scalar *
            result.permutationP.transpose();

        const SparseMatrix reconstructed_G =
            result.L_scalar * result.L_scalar.transpose();

        result.cholesky_relative_error =
            relativeSparseError(
                permuted_G, reconstructed_G);

        if (result.cholesky_relative_error > tolerance) {
            throw std::runtime_error(
                "SE3 translation: scalar permuted G != L*L^T. "
                "Relative error = " +
                std::to_string(result.cholesky_relative_error));
        }
    } else {
        result.cholesky_computed = false;
        result.cholesky_relative_error = 0.0;
    }

    return result;
}

Eigen::VectorXd packSparserSE3Translations(
    const std::vector<Pose3State>& poses) {

    Eigen::VectorXd Xf(
        3 * static_cast<Eigen::Index>(poses.size()));

    for (std::size_t pose = 0; pose < poses.size(); ++pose) {
        if (!poses[pose].t.allFinite()) {
            throw std::invalid_argument(
                "SE3 translation packing: non-finite translation.");
        }

        Xf.segment<3>(
            3 * static_cast<Eigen::Index>(pose)) = poses[pose].t;
    }

    return Xf;
}

Eigen::VectorXd packSparserSE3RelativeTranslations(
    const SparserSE3TranslationFactorization& factorization,
    const std::vector<Pose3State>& poses) {

    if (static_cast<int>(poses.size()) != factorization.num_poses) {
        throw std::invalid_argument(
            "SE3 relative translation packing: pose count mismatch.");
    }

    return factorization.R * packSparserSE3Translations(poses);
}

}  // namespace cora_symforce
