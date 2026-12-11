#pragma once

#include <Eigen/Core>
#include <Eigen/SparseCore>

#include <vector>

#include "cora_symforce/sparser_varpro_se3_graph.hpp"
#include "cora_symforce/sparser_varpro_se3_state.hpp"

namespace cora_symforce {

/**
 * SE(3) translation variable-projection factorization.
 *
 * Af = C * R
 *
 * C: full-column-rank basis for col(Af).
 * R: maps absolute translations to anchor-relative translations.
 *
 * G = C^T C
 * P G P^T = L L^T
 *
 * Global translation ordering:
 *   [tx0, ty0, tz0, tx1, ty1, tz1, ...]
 *
 * Reduced ordering:
 *   For each non-anchor pose p:
 *   [tx_p-tx_anchor, ty_p-ty_anchor, tz_p-tz_anchor]
 */
struct SparserSE3TranslationFactorization {
    using SparseMatrix = SparserSE3SparseMatrix;

    SparseMatrix C;
    SparseMatrix R;

    // Scalar weighted incidence and graph Laplacian.
    // C^T C is represented implicitly as L_t kron I_3.
    SparseMatrix D;
    SparseMatrix G_scalar;
    SparseMatrix L_scalar;

    // Permutation associated with the scalar Laplacian Cholesky.
    Eigen::PermutationMatrix<
        Eigen::Dynamic, Eigen::Dynamic, int> permutationP;

    std::vector<int> anchor_by_pose;
    std::vector<int> reduced_col_by_pose;

    int num_poses = 0;
    int num_edges = 0;
    int num_components = 0;
    int num_free_translation_poses = 0;

    double factorization_relative_error = 0.0;
    double cholesky_relative_error = 0.0;
    double kronecker_structure_relative_error = 0.0;

    bool cholesky_computed = false;
};

/**
 * Factorize Af = C R.
 *
 * Translation-connected components use measurements with tau > 0.
 * The smallest-index pose in each component is the anchor.
 *
 * C consists of the non-anchor columns of Af.
 * R maps absolute translations to anchor-relative coordinates.
 *
 * Computes G = C^T C and its sparse Cholesky factorization.
 */
SparserSE3TranslationFactorization
factorizeSparserSE3Translations(
    const SparserSE3GraphAssembly& assembly,
    const std::vector<RelativePoseMeasurement3>& measurements,
    double tolerance = 1e-12);

/** Pack absolute translations in global Xf ordering. */
Eigen::VectorXd packSparserSE3Translations(
    const std::vector<Pose3State>& poses);

/** Pack q = R Xf, the anchor-relative translations. */
Eigen::VectorXd packSparserSE3RelativeTranslations(
    const SparserSE3TranslationFactorization& factorization,
    const std::vector<Pose3State>& poses);

}  // namespace cora_symforce
