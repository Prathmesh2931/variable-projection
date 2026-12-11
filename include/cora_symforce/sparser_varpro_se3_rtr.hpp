#pragma once

#include "cora_symforce/sparser_varpro_se3_manifold.hpp"
#include "cora_symforce/sparser_varpro_se3_preconditioner.hpp"
#include "cora_symforce/sparser_varpro_ptcg.hpp"

#include <Eigen/Core>

#include <functional>
#include <string>
#include <vector>

namespace cora_symforce {

struct SparserSE3RowGroupedCholeskyPreconditioner;

using SparserSE3LinearOperator =
    std::function<Eigen::VectorXd(const Eigen::VectorXd&)>;

using SparserSE3PTCGOptions = SparserSE2PTCGOptions;

struct SparserSE3RTROptions {
    int max_iterations = 200;

    double gradient_tolerance = 1e-8;
    double relative_gradient_tolerance = 0.0;

    double initial_radius = 0.5;
    double maximum_radius = 100.0;
    double minimum_radius = 1e-12;

    double acceptance_threshold = 0.1;
    double shrink_threshold = 0.25;
    double expansion_threshold = 0.75;

    double shrink_factor = 0.25;
    double expansion_factor = 2.0;

    SparserSE3PTCGOptions ptcg_options;

    // Optional regularized Cholesky preconditioning.
    bool use_regularized_cholesky_preconditioner = false;
    double preconditioner_max_condition_number = 1e6;

    // V1.2 row-grouped spatial Kronecker acceleration flags.
    bool use_row_grouped_operator = false;
    bool use_row_grouped_preconditioner = false;
    SparserSE3PreconditionerBackendMode preconditioner_backend_mode = SparserSE3PreconditionerBackendMode::Auto;

    // V1.3 adaptive Steihaug-Toint inexact-Newton forcing sequence.
    bool use_adaptive_ptcg_forcing = false;
    double forcing_max_tolerance = 0.5;

    /**
     * Fixed rotational gauge poses.
     *
     * For one connected graph, {0} fixes the first pose.
     * For disconnected graphs, provide one reference pose
     * for every independently constrained component.
     *
     * Fixed rotations remain at their initial values.
     */
    std::vector<int> fixed_rotation_poses = {0};

    /**
     * Optional positive-definite tangent-space preconditioner.
     *
     * Empty means identity preconditioning.
     * Output is projected onto the current tangent space.
     */
    SparserSE3LinearOperator preconditioner;
    const SparserSE3RowGroupedCholeskyPreconditioner* prebuilt_row_grouped_preconditioner = nullptr;
    bool record_rounded_rotations_history = false;
    int stiefel_rank = 3;

    // V1.5 stopping rules (0 = off).
    // Stop as converged when the model decrease of the computed step is below
    // precision_floor_factor * eps * max(1, |f|), i.e. not verifiable in double.
    double precision_floor_factor = 0.0;
    // TNT-style: stop after an accepted step whose actual decrease is below
    // relative_decrease_tolerance * max(1, |f|).
    double relative_decrease_tolerance = 0.0;
};

struct SparserSE3RTRResult {
    Eigen::VectorXd rotations;

    double initial_cost = 0.0;
    double final_cost = 0.0;
    double gradient_norm = 0.0;

    double preconditioner_regularization = 0.0;
    double preconditioner_condition_number_upper_bound = 0.0;
    double preconditioner_setup_ms = 0.0;
    double rtr_loop_ms = 0.0;
    double final_radius = 0.0;

    int iterations = 0;
    int total_ptcg_iterations = 0;
    int accepted_steps = 0;
    int rejected_steps = 0;
    int negative_curvature_steps = 0;

    bool converged = false;
    std::string status;

    std::vector<double> cost_history;
    std::vector<Eigen::VectorXd> rounded_rotations_history;
    std::vector<double> iteration_elapsed_ms;
    std::vector<double> gradient_norm_history;
    std::vector<double> post_step_gradient_norm_history;
    std::vector<double> radius_history;
    std::vector<double> actual_reduction_history;
    std::vector<double> predicted_reduction_history;
    std::vector<double> acceptance_ratio_history;

    double final_acceptance_ratio = 0.0;
};

SparserSE3RTRResult optimizeSparserSE3RotationsRTR(
    const SparserSE3ReducedProblem& problem,
    const Eigen::VectorXd& initial_rotations,
    const SparserSE3RTROptions& options = {});

}  // namespace cora_symforce
