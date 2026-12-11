#pragma once

#include <Eigen/Core>

#include <functional>
#include <string>

namespace cora_symforce {

using SparserSE2LinearOperator =
    std::function<Eigen::VectorXd(const Eigen::VectorXd&)>;

struct SparserSE2PTCGOptions {
    int max_iterations = 100;
    double relative_tolerance = 1e-4;
    double absolute_tolerance = 1e-10;
    double curvature_tolerance = 1e-14;
    double boundary_tolerance = 1e-12;
};

struct SparserSE2PTCGResult {
    Eigen::VectorXd step;

    int iterations = 0;
    double initial_residual_norm = 0.0;
    double final_residual_norm = 0.0;
    double step_norm = 0.0;
    double predicted_reduction = 0.0;

    bool converged = false;
    bool reached_boundary = false;
    bool negative_curvature = false;
    bool hit_iteration_limit = false;

    std::string status;
};

/**
 * Preconditioned truncated CG for the Riemannian trust-region
 * quadratic subproblem:
 *
 *   min_eta <g, eta> + 0.5 <eta, H[eta]>
 *   subject to ||eta|| <= radius.
 *
 * The operator and preconditioner must act on the same fixed
 * tangent space at the current RTR iterate.
 *
 * The caller is responsible for supplying tangent-valued outputs.
 * An empty preconditioner callback means identity preconditioning.
 *
 * This is a Steihaug-Toint style truncated PCG implementation.
 */
SparserSE2PTCGResult solveSparserSE2PTCG(
    const Eigen::VectorXd& gradient,
    const SparserSE2LinearOperator& hessian_operator,
    const SparserSE2LinearOperator& preconditioner,
    double radius,
    const SparserSE2PTCGOptions& options = {});

}  // namespace cora_symforce
