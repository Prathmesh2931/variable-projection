#pragma once

#include <Eigen/Core>

#include "cora_symforce/sparser_varpro_se3_reduced.hpp"

namespace cora_symforce {

/**
 * Product manifold:
 *
 *     M = SO(3) x ... x SO(3)
 *
 * Ambient representation:
 *
 *     Xc = [vec(R0), ..., vec(Rn-1)]
 *
 * Each rotation occupies 9 column-major entries.
 * Each rotation has 3 tangent degrees of freedom.
 *
 * Metric: product Frobenius metric.
 */

/**
 * Orthogonal tangent projection:
 *
 *     Pi_R(G) = R * skew(R^T G)
 */
Eigen::VectorXd projectSparserSE3AmbientToTangent(
    const Eigen::VectorXd& Xc,
    const Eigen::VectorXd& ambient_vector);

/** Project the reduced Euclidean gradient onto the tangent space. */
Eigen::VectorXd evaluateSparserSE3RiemannianGradient(
    const SparserSE3ReducedProblem& problem,
    const Eigen::VectorXd& Xc);

/**
 * Embedded-manifold Riemannian Hessian-vector product:
 *
 * Hess f(X)[eta] =
 *     Pi_X(H_E[eta] - eta * sym(X^T * grad_E f(X)))
 *
 * eta must be tangent at Xc.
 */
Eigen::VectorXd applySparserSE3RiemannianHessian(
    const SparserSE3ReducedProblem& problem,
    const Eigen::VectorXd& Xc,
    const Eigen::VectorXd& eta);

// Cached-gradient overload. euclidean_gradient must equal
// evaluateSparserSE3ReducedGradient(problem, Xc).
// Useful when several HVPs are evaluated at the same RTR iterate.
Eigen::VectorXd applySparserSE3RiemannianHessian(
    const SparserSE3ReducedProblem& problem,
    const Eigen::VectorXd& Xc,
    const Eigen::VectorXd& eta,
    const Eigen::VectorXd& euclidean_gradient);

Eigen::VectorXd applySparserSE3RiemannianHessian(
    const SparserSE3ReducedProblem& problem,
    const Eigen::VectorXd& Xc,
    const Eigen::VectorXd& eta,
    const Eigen::VectorXd& euclidean_gradient,
    bool use_row_grouped_operator);

/**
 * Exponential-map retraction:
 *
 * R_new = R * exp(step * skew(R^T eta))
 *
 * Implemented using Rodrigues' formula.
 */
Eigen::VectorXd retractSparserSE3Rotations(
    const Eigen::VectorXd& Xc,
    const Eigen::VectorXd& eta,
    double step = 1.0);

/**
 * Projection vector transport:
 *
 * eta_new = Pi_Xto(eta_old)
 *
 * This is projection transport, not exact parallel transport.
 */
Eigen::VectorXd transportSparserSE3Tangent(
    const Eigen::VectorXd& X_from,
    const Eigen::VectorXd& X_to,
    const Eigen::VectorXd& eta_from);

/** Product Frobenius inner product. */
double sparserSE3TangentInnerProduct(
    const Eigen::VectorXd& eta_a,
    const Eigen::VectorXd& eta_b);

/** Product Frobenius norm. */
double sparserSE3TangentNorm(
    const Eigen::VectorXd& eta);

// ============================================================================
// Stiefel Rank-D Manifold Geometry: St(3, D)^N for D in {3, 4, 5}
// Storage layout: flat vector of size 3 * D * N, viewed as (3N x D) RowMajor,
// where pose i occupies a 3 x D RowMajor block Yi with Yi * Yi^T = I_3.
// ============================================================================

Eigen::VectorXd projectSparserSE3StiefelAmbientToTangent(
    const Eigen::VectorXd& Xc,
    const Eigen::VectorXd& ambient_vector,
    int stiefel_rank);

Eigen::VectorXd applySparserSE3StiefelRiemannianHessian(
    const SparserSE3ReducedProblem& problem,
    const Eigen::VectorXd& Xc,
    const Eigen::VectorXd& eta,
    const Eigen::VectorXd& euclidean_gradient,
    int stiefel_rank,
    bool use_row_grouped_operator = true);

Eigen::VectorXd retractSparserSE3StiefelPolar(
    const Eigen::VectorXd& Xc,
    const Eigen::VectorXd& eta,
    int stiefel_rank,
    double step = 1.0);

double sparserSE3StiefelTangentNorm(
    const Eigen::VectorXd& eta,
    int stiefel_rank);

Eigen::VectorXd sampleRandomSparserSE3Stiefel(
    int num_poses,
    int stiefel_rank,
    unsigned int seed = 42,
    bool fix_first_pose = true);

Eigen::VectorXd roundSparserSE3StiefelToSO3(
    const Eigen::VectorXd& Xc_stiefel,
    int stiefel_rank);

}  // namespace cora_symforce
