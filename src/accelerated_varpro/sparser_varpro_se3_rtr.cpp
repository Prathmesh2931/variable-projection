#include "cora_symforce/sparser_varpro_se3_rtr.hpp"
#include "cora_symforce/sparser_varpro_se3_preconditioner.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace cora_symforce {

// v4: defined in sparser_varpro_ptcg.cpp (ACCEL_VARPRO_PTCG_MNORM)
bool sparserPTCGUsesPreconditionedNorm();
namespace {

Eigen::VectorXd evaluateReducedResidual(
    const SparserSE3ReducedProblem& problem,
    const Eigen::VectorXd& Xc) {

    const Eigen::VectorXd rhs =
        problem.B.transpose() * Xc;

    const Eigen::VectorXd q =
        -solveSparserSE3TranslationMetric(
            problem.translation, rhs);

    return problem.Ac * Xc +
           problem.translation.C * q;
}

void applyRotationGauge(
    Eigen::VectorXd& vector,
    const std::vector<int>& anchors) {

    for (const int pose : anchors) {
        vector.segment<9>(9 * pose).setZero();
    }
}

void validateAnchors(
    const SparserSE3ReducedProblem& problem,
    const std::vector<int>& anchors) {

    const int num_poses =
        problem.translation.num_poses;

    if (anchors.empty()) {
        throw std::invalid_argument(
            "SE3 RTR: at least one rotational gauge anchor is required.");
    }

    std::vector<bool> seen(
        static_cast<std::size_t>(num_poses), false);

    for (const int pose : anchors) {
        if (pose < 0 || pose >= num_poses) {
            throw std::out_of_range(
                "SE3 RTR: rotational gauge anchor is out of range.");
        }

        if (seen[static_cast<std::size_t>(pose)]) {
            throw std::invalid_argument(
                "SE3 RTR: duplicate rotational gauge anchor.");
        }

        seen[static_cast<std::size_t>(pose)] = true;
    }
}

void validateOptions(const SparserSE3RTROptions& o) {
    if (o.stiefel_rank < 3 || o.stiefel_rank > 5) {
        throw std::invalid_argument(
            "SE3 RTR: stiefel_rank must be 3, 4, or 5.");
    }

    if (o.relative_gradient_tolerance < 0.0 ||
        !std::isfinite(o.relative_gradient_tolerance)) {
        throw std::invalid_argument(
            "SE3 RTR: relative_gradient_tolerance must be non-negative and finite.");
    }

    if (o.max_iterations <= 0) {
        throw std::invalid_argument(
            "SE3 RTR: max_iterations must be positive.");
    }

    if (!(o.gradient_tolerance >= 0.0) ||
        !std::isfinite(o.gradient_tolerance)) {
        throw std::invalid_argument(
            "SE3 RTR: invalid gradient tolerance.");
    }

    if (!(o.minimum_radius > 0.0) ||
        !(o.initial_radius >= o.minimum_radius) ||
        !(o.maximum_radius >= o.initial_radius) ||
        !std::isfinite(o.minimum_radius) ||
        !std::isfinite(o.initial_radius) ||
        !std::isfinite(o.maximum_radius)) {
        throw std::invalid_argument(
            "SE3 RTR: invalid trust-region radii.");
    }

    if (!(o.acceptance_threshold >= 0.0 &&
          o.acceptance_threshold < 1.0) ||
        !(o.shrink_threshold >= 0.0 &&
          o.shrink_threshold < o.expansion_threshold) ||
        !(o.expansion_threshold < 1.0)) {
        throw std::invalid_argument(
            "SE3 RTR: invalid acceptance thresholds.");
    }

    if (!(o.shrink_factor > 0.0 && o.shrink_factor < 1.0) ||
        !(o.expansion_factor > 1.0) ||
        !std::isfinite(o.shrink_factor) ||
        !std::isfinite(o.expansion_factor)) {
        throw std::invalid_argument(
            "SE3 RTR: invalid trust-region update factors.");
    }
}


void applyStiefelRotationGauge(
    Eigen::VectorXd& vector,
    const std::vector<int>& anchors,
    int stiefel_rank) {
    const Eigen::Index stride = 3 * static_cast<Eigen::Index>(stiefel_rank);
    for (const int pose : anchors) {
        vector.segment(stride * pose, stride).setZero();
    }
}

SparserSE3RTRResult optimizeSparserSE3StiefelRTR(
    const SparserSE3ReducedProblem& problem,
    const Eigen::VectorXd& initial_rotations,
    const SparserSE3RTROptions& options) {

    const int D = options.stiefel_rank;
    const Eigen::Index expected_size =
        3 * static_cast<Eigen::Index>(D) * problem.translation.num_poses;

    if (initial_rotations.size() != expected_size ||
        initial_rotations.size() == 0 ||
        !initial_rotations.allFinite()) {
        throw std::invalid_argument(
            "SE3 Stiefel RTR: invalid initial rotation vector.");
    }

    if (!options.use_row_grouped_operator) {
        throw std::invalid_argument(
            "SE3 Stiefel RTR: requires use_row_grouped_operator = true.");
    }

    const bool has_builtin = options.use_regularized_cholesky_preconditioner || (options.prebuilt_row_grouped_preconditioner != nullptr);
    if (has_builtin && options.preconditioner) throw std::invalid_argument("SE3 Stiefel RTR: choose either built-in Cholesky or custom callback.");
    if (has_builtin && !options.use_row_grouped_preconditioner) throw std::invalid_argument("SE3 Stiefel RTR: requires use_row_grouped_preconditioner = true.");
    SparserSE3RTRResult result;
    result.rotations = initial_rotations;
    SparserSE3RowGroupedCholeskyPreconditioner owned_precond;
    const SparserSE3RowGroupedCholeskyPreconditioner* active_precond = nullptr;
    SparserSE3RowGroupedPreconditionerWorkspace row_grouped_workspace;
    if (options.prebuilt_row_grouped_preconditioner != nullptr) {
        active_precond = options.prebuilt_row_grouped_preconditioner;
        row_grouped_workspace.resizeRankD(active_precond->full_row_dimension, D);
        result.preconditioner_setup_ms = 0.0;
        result.preconditioner_regularization = active_precond->regularization;
        result.preconditioner_condition_number_upper_bound = active_precond->condition_number_upper_bound;
    } else if (options.use_regularized_cholesky_preconditioner) {
        const auto t0 = std::chrono::steady_clock::now();
        owned_precond = buildSparserSE3RowGroupedCholeskyPreconditioner(problem, options.preconditioner_max_condition_number, options.preconditioner_backend_mode);
        active_precond = &owned_precond;
        row_grouped_workspace.resizeRankD(active_precond->full_row_dimension, D);
        result.preconditioner_setup_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        result.preconditioner_regularization = active_precond->regularization;
        result.preconditioner_condition_number_upper_bound = active_precond->condition_number_upper_bound;
    }

    double cost = evaluateSparserSE3ReducedSquaredCostRankD(
        problem, result.rotations, D);

    Eigen::VectorXd euclidean_gradient =
        evaluateSparserSE3ReducedGradientRankD(
            problem, result.rotations, D);

    Eigen::VectorXd gradient =
        projectSparserSE3StiefelAmbientToTangent(
            result.rotations, euclidean_gradient, D);
    applyStiefelRotationGauge(gradient, options.fixed_rotation_poses, D);

    double radius = options.initial_radius;
    result.initial_cost = cost;
    result.final_cost = cost;
    result.final_radius = radius;
    result.cost_history.push_back(cost);
    result.iteration_elapsed_ms.push_back(0.0);
    result.post_step_gradient_norm_history.push_back(gradient.norm());
    if (options.record_rounded_rotations_history) result.rounded_rotations_history.push_back(roundSparserSE3StiefelToSO3(result.rotations, D));

    const auto rtr_loop_start = std::chrono::steady_clock::now();

    for (int iteration = 0; iteration < options.max_iterations; ++iteration) {
        const double gradient_norm = sparserSE3StiefelTangentNorm(gradient, D);
        result.gradient_norm = gradient_norm;
        result.gradient_norm_history.push_back(gradient_norm);
        result.radius_history.push_back(radius);

        const double effective_grad_tol = std::max(
            options.gradient_tolerance,
            options.relative_gradient_tolerance * std::max(1.0, cost));
        if (gradient_norm <= effective_grad_tol) {
            result.converged = true;
            result.status = "Riemannian gradient tolerance reached";
            break;
        }
        if (radius <= options.minimum_radius) {
            result.status = "Minimum trust-region radius reached";
            break;
        }

        const Eigen::VectorXd current_rotations = result.rotations;

        SparserSE3LinearOperator hessian_operator =
            [&problem, &current_rotations, &euclidean_gradient, &options, D](
                const Eigen::VectorXd& input) {
                auto* prof = getActiveSparserSE3ProfileStats();
                const auto t0 = std::chrono::steady_clock::now();

                Eigen::VectorXd tangent =
                    projectSparserSE3StiefelAmbientToTangent(
                        current_rotations, input, D);
                applyStiefelRotationGauge(tangent, options.fixed_rotation_poses, D);

                Eigen::VectorXd output =
                    applySparserSE3StiefelRiemannianHessian(
                        problem, current_rotations, tangent,
                        euclidean_gradient, D, true);
                applyStiefelRotationGauge(output, options.fixed_rotation_poses, D);

                if (prof) {
                    const auto t1 = std::chrono::steady_clock::now();
                    ++prof->hessian_op_calls;
                    prof->hessian_op_total_us +=
                        std::chrono::duration<double, std::micro>(t1 - t0).count();
                }
                return output;
            };

        SparserSE3LinearOperator tangent_preconditioner;
        if (active_precond != nullptr) {
            tangent_preconditioner =
                [active_precond,
                 &row_grouped_workspace,
                 &current_rotations,
                 &options,
                 D](const Eigen::VectorXd& input) {
                    auto* prof = getActiveSparserSE3ProfileStats();
                    const auto t0 = std::chrono::steady_clock::now();

                    const Eigen::VectorXd ambient =
                        active_precond->applyRankD(
                            input, row_grouped_workspace, D);

                    const auto t1 = std::chrono::steady_clock::now();

                    Eigen::VectorXd tangent =
                        projectSparserSE3StiefelAmbientToTangent(
                            current_rotations, ambient, D);
                    applyStiefelRotationGauge(tangent, options.fixed_rotation_poses, D);

                    if (prof) {
                        const auto t2 = std::chrono::steady_clock::now();
                        ++prof->precond_apply_calls;
                        prof->precond_solve_us +=
                            std::chrono::duration<double, std::micro>(t1 - t0).count();
                        prof->precond_proj_us +=
                            std::chrono::duration<double, std::micro>(t2 - t1).count();
                    }
                    return tangent;
                };
        } else if (options.preconditioner) {
            tangent_preconditioner =
                [&options, &current_rotations, D](const Eigen::VectorXd& input) {
                    Eigen::VectorXd ambient = options.preconditioner(input);
                    Eigen::VectorXd tangent =
                        projectSparserSE3StiefelAmbientToTangent(
                            current_rotations, ambient, D);
                    applyStiefelRotationGauge(tangent, options.fixed_rotation_poses, D);
                    return tangent;
                };
        }

        SparserSE3PTCGOptions step_ptcg_options = options.ptcg_options;
        if (options.use_adaptive_ptcg_forcing) {
            const double forcing_tol = std::min(
                options.forcing_max_tolerance,
                std::sqrt(std::max(0.0, gradient_norm)));
            step_ptcg_options.relative_tolerance = std::max(
                options.ptcg_options.relative_tolerance,
                forcing_tol);
        }

        const SparserSE2PTCGResult subproblem =
            solveSparserSE2PTCG(
                gradient,
                hessian_operator,
                tangent_preconditioner,
                radius,
                step_ptcg_options);

        result.total_ptcg_iterations += subproblem.iterations;
        if (subproblem.negative_curvature) {
            ++result.negative_curvature_steps;
        }

        if (auto* prof = getActiveSparserSE3ProfileStats()) {
            ++prof->ptcg_subproblems;
            prof->ptcg_total_iters += static_cast<std::uint64_t>(subproblem.iterations);
            if (subproblem.converged) {
                ++prof->ptcg_exit_converged;
            } else if (subproblem.reached_boundary && subproblem.negative_curvature) {
                ++prof->ptcg_exit_neg_curv;
            } else if (subproblem.reached_boundary) {
                ++prof->ptcg_exit_tr_boundary;
            } else if (subproblem.hit_iteration_limit) {
                ++prof->ptcg_exit_max_iters;
            } else {
                ++prof->ptcg_exit_other;
            }
        }

        Eigen::VectorXd step = subproblem.step;
        applyStiefelRotationGauge(step, options.fixed_rotation_poses, D);

        const double step_norm = step.norm();
        // v4: trust-region bookkeeping in the norm pTCG used (M-norm if enabled)
        const double tr_step_norm =
            sparserPTCGUsesPreconditionedNorm() ? subproblem.step_norm : step_norm;
        if (step_norm <= std::numeric_limits<double>::epsilon() *
                             std::max(1.0, current_rotations.norm())) {
            result.status = "pTCG returned a numerically zero step";
            break;
        }

        const Eigen::VectorXd candidate_rotations =
            retractSparserSE3StiefelPolar(current_rotations, step, D, 1.0);

        // Cancellation-free actual reduction:
        // f(X) - f(X_cand) = -(X_cand - X)^T Qs (X + X_cand).
        const Eigen::VectorXd delta_rotations =
            candidate_rotations - current_rotations;
        const Eigen::VectorXd sum_rotations =
            candidate_rotations + current_rotations;
        const Eigen::VectorXd qs_sum =
            applySparserSE3ReducedNormalOperatorRowGroupedRankD(
                problem, sum_rotations, D);

        const double actual_reduction = -delta_rotations.dot(qs_sum);
        const double candidate_cost = std::max(0.0, cost - actual_reduction);
        const double predicted_reduction = subproblem.predicted_reduction;

        double ratio = -std::numeric_limits<double>::infinity();
        if (predicted_reduction > 0.0 &&
            std::isfinite(predicted_reduction) &&
            std::isfinite(actual_reduction)) {
            ratio = actual_reduction / predicted_reduction;
        }

        result.actual_reduction_history.push_back(actual_reduction);
        result.predicted_reduction_history.push_back(predicted_reduction);
        result.acceptance_ratio_history.push_back(ratio);
        result.final_acceptance_ratio = ratio;

        const double old_radius = radius;
        if (ratio < options.shrink_threshold) {
            radius = std::max(options.minimum_radius, options.shrink_factor * std::min(radius, tr_step_norm));
        } else if (ratio > options.expansion_threshold && tr_step_norm >= 0.8 * old_radius) {
            radius = std::min(options.maximum_radius, options.expansion_factor * radius);
        }

        if (ratio > options.acceptance_threshold &&
            actual_reduction > 0.0 &&
            std::isfinite(candidate_cost)) {
            result.rotations = candidate_rotations;
            cost = candidate_cost;
            ++result.accepted_steps;

            euclidean_gradient =
                evaluateSparserSE3ReducedGradientRankD(
                    problem, result.rotations, D);
            gradient =
                projectSparserSE3StiefelAmbientToTangent(
                    result.rotations, euclidean_gradient, D);
            applyStiefelRotationGauge(gradient, options.fixed_rotation_poses, D);
        } else {
            ++result.rejected_steps;
        }

        result.iterations = iteration + 1;
        result.final_cost = cost;
        result.final_radius = radius;
        result.cost_history.push_back(cost);
        result.iteration_elapsed_ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - rtr_loop_start).count());
        result.post_step_gradient_norm_history.push_back(gradient.norm());
        {   // V1.5 stopping rules (off unless set in the options)
            const double f_scale = std::max(1.0, std::abs(cost));
            const bool accepted_now = ratio > options.acceptance_threshold &&
                                      actual_reduction > 0.0 && std::isfinite(candidate_cost);
            if (options.precision_floor_factor > 0.0 && std::isfinite(predicted_reduction) &&
                predicted_reduction < options.precision_floor_factor *
                                          std::numeric_limits<double>::epsilon() * f_scale) {
                result.converged = true;
                result.status = "Model decrease below floating-point precision";
                break;
            }
            if (options.relative_decrease_tolerance > 0.0 && accepted_now &&
                actual_reduction < options.relative_decrease_tolerance * f_scale) {
                result.converged = true;
                result.status = "Relative decrease tolerance reached";
                break;
            }
        }
        if (options.record_rounded_rotations_history) result.rounded_rotations_history.push_back(roundSparserSE3StiefelToSO3(current_rotations, D));

        if (radius <= options.minimum_radius) {
            result.status = "Minimum trust-region radius reached";
            break;
        }
    }

    const auto rtr_loop_stop = std::chrono::steady_clock::now();
    result.rtr_loop_ms =
        std::chrono::duration<double, std::milli>(
            rtr_loop_stop - rtr_loop_start).count();

    gradient = projectSparserSE3StiefelAmbientToTangent(
        result.rotations, euclidean_gradient, D);
    applyStiefelRotationGauge(gradient, options.fixed_rotation_poses, D);

    result.final_cost = evaluateSparserSE3ReducedSquaredCostRankD(
        problem, result.rotations, D);
    result.gradient_norm = sparserSE3StiefelTangentNorm(gradient, D);
    result.final_radius = radius;

    const double final_grad_tol = std::max(
        options.gradient_tolerance,
        options.relative_gradient_tolerance * std::max(1.0, result.final_cost));
    if (result.gradient_norm <= final_grad_tol) {
        result.converged = true;
        result.status = "Riemannian gradient tolerance reached";
    } else if (result.status.empty()) {
        result.status = "Maximum RTR iterations reached";
    }

    return result;
}

}  // namespace


SparserSE3RTRResult optimizeSparserSE3RotationsRTR(
    const SparserSE3ReducedProblem& problem,
    const Eigen::VectorXd& initial_rotations,
    const SparserSE3RTROptions& options) {

    validateOptions(options);
    // v5: an empty anchor list means no gauge (ACCEL_VARPRO_GAUGE=0)
    if (!options.fixed_rotation_poses.empty()) {
        validateAnchors(problem, options.fixed_rotation_poses);
    }

    if (options.stiefel_rank > 3) {
        return optimizeSparserSE3StiefelRTR(problem, initial_rotations, options);
    }

    if (initial_rotations.size() !=
            problem.num_rotation_variables ||
        initial_rotations.size() == 0 ||
        !initial_rotations.allFinite()) {

        throw std::invalid_argument(
            "SE3 RTR: invalid initial rotation vector.");
    }

    const bool has_builtin = options.use_regularized_cholesky_preconditioner || (options.prebuilt_row_grouped_preconditioner != nullptr);
    if (has_builtin && options.preconditioner) throw std::invalid_argument("SE3 RTR: choose either built-in Cholesky preconditioner or a custom callback.");
    if (options.prebuilt_row_grouped_preconditioner != nullptr && !options.use_row_grouped_preconditioner) throw std::invalid_argument("SE3 RTR: prebuilt_row_grouped_preconditioner requires use_row_grouped_preconditioner = true.");
    SparserSE3RTRResult result;
    result.rotations = initial_rotations;
    SparserSE3RegularizedCholeskyPreconditioner regularized_preconditioner;
    SparserSE3PreconditionerWorkspace preconditioner_workspace;
    SparserSE3RowGroupedCholeskyPreconditioner owned_precond;
    const SparserSE3RowGroupedCholeskyPreconditioner* active_precond = nullptr;
    SparserSE3RowGroupedPreconditionerWorkspace row_grouped_workspace;
    if (options.prebuilt_row_grouped_preconditioner != nullptr) {
        active_precond = options.prebuilt_row_grouped_preconditioner;
        row_grouped_workspace.resize(active_precond->full_row_dimension);
        result.preconditioner_setup_ms = 0.0;
        result.preconditioner_regularization = active_precond->regularization;
        result.preconditioner_condition_number_upper_bound = active_precond->condition_number_upper_bound;
    } else if (options.use_regularized_cholesky_preconditioner) {
        const auto t0 = std::chrono::steady_clock::now();
        if (options.use_row_grouped_preconditioner) {
            owned_precond = buildSparserSE3RowGroupedCholeskyPreconditioner(problem, options.preconditioner_max_condition_number, options.preconditioner_backend_mode);
            active_precond = &owned_precond;
            row_grouped_workspace.resize(active_precond->full_row_dimension);
            result.preconditioner_setup_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            result.preconditioner_regularization = active_precond->regularization;
            result.preconditioner_condition_number_upper_bound = active_precond->condition_number_upper_bound;
        } else {
            regularized_preconditioner = buildSparserSE3RegularizedCholeskyPreconditioner(problem, options.preconditioner_max_condition_number);
            preconditioner_workspace.resize(regularized_preconditioner.full_dimension);
            result.preconditioner_setup_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            result.preconditioner_regularization = regularized_preconditioner.regularization;
            result.preconditioner_condition_number_upper_bound = regularized_preconditioner.condition_number_upper_bound;
        }
    }
    double cost = options.use_row_grouped_operator ? evaluateSparserSE3ReducedSquaredCostRankD(problem, result.rotations, 3) : evaluateSparserSE3ReducedSquaredCost(problem, result.rotations);
    Eigen::VectorXd residual;
    if (!options.use_row_grouped_operator) {
        residual = evaluateReducedResidual(problem, result.rotations);
        if (std::abs(residual.squaredNorm() - cost) > 1e-9 * std::max(1.0, cost)) throw std::runtime_error("SE3 RTR: reduced residual disagrees with reduced objective.");
    }
    Eigen::VectorXd euclidean_gradient = options.use_row_grouped_operator ? evaluateSparserSE3ReducedGradientRankD(problem, result.rotations, 3) : evaluateSparserSE3ReducedGradient(problem, result.rotations);
    Eigen::VectorXd gradient = projectSparserSE3AmbientToTangent(result.rotations, euclidean_gradient);
    applyRotationGauge(gradient, options.fixed_rotation_poses);
    double radius = options.initial_radius;
    result.initial_cost = cost;
    result.final_cost = cost;
    result.final_radius = radius;
    result.cost_history.push_back(cost);
    result.iteration_elapsed_ms.push_back(0.0);
    result.post_step_gradient_norm_history.push_back(gradient.norm());
    if (options.record_rounded_rotations_history) result.rounded_rotations_history.push_back(result.rotations);

    const auto rtr_loop_start = std::chrono::steady_clock::now();

    for (int iteration = 0;
         iteration < options.max_iterations;
         ++iteration) {

        const double gradient_norm =
            sparserSE3TangentNorm(gradient);

        result.gradient_norm = gradient_norm;
        result.gradient_norm_history.push_back(gradient_norm);
        result.radius_history.push_back(radius);

        const double effective_grad_tol = std::max(
            options.gradient_tolerance,
            options.relative_gradient_tolerance * std::max(1.0, cost));
        if (gradient_norm <= effective_grad_tol) {
            result.converged = true;
            result.status =
                "Riemannian gradient tolerance reached";
            break;
        }

        if (radius <= options.minimum_radius) {
            result.status =
                "Minimum trust-region radius reached";
            break;
        }

        const Eigen::VectorXd current_rotations =
            result.rotations;

        // Hessian operator restricted to the gauge-fixed tangent space.
        SparserSE3LinearOperator hessian_operator =
            [&problem, &current_rotations, &euclidean_gradient, &options](
                const Eigen::VectorXd& input) {

                auto* prof = getActiveSparserSE3ProfileStats();
                const auto t0 = std::chrono::steady_clock::now();

                Eigen::VectorXd tangent =
                    projectSparserSE3AmbientToTangent(
                        current_rotations, input);

                applyRotationGauge(
                    tangent, options.fixed_rotation_poses);

                Eigen::VectorXd output =
                    applySparserSE3RiemannianHessian(
                        problem, current_rotations, tangent,
                        euclidean_gradient,
                        options.use_row_grouped_operator);

                applyRotationGauge(
                    output, options.fixed_rotation_poses);

                if (prof) {
                    const auto t1 = std::chrono::steady_clock::now();
                    ++prof->hessian_op_calls;
                    prof->hessian_op_total_us +=
                        std::chrono::duration<double, std::micro>(t1 - t0).count();
                }

                return output;
            };

        // Optional preconditioner. The identity is used when absent.
        SparserSE3LinearOperator tangent_preconditioner;

        if (has_builtin) {
            tangent_preconditioner =
                [&regularized_preconditioner,
                 &preconditioner_workspace,
                 active_precond,
                 &row_grouped_workspace,
                 &current_rotations,
                 &options](const Eigen::VectorXd& input) {

                    auto* prof = getActiveSparserSE3ProfileStats();
                    const auto t0 = std::chrono::steady_clock::now();

                    const Eigen::VectorXd ambient =
                        (active_precond != nullptr)
                            ? active_precond->apply(
                                  input, row_grouped_workspace)
                            : regularized_preconditioner.apply(
                                  input, preconditioner_workspace);

                    const auto t1 = std::chrono::steady_clock::now();

                    Eigen::VectorXd tangent =
                        projectSparserSE3AmbientToTangent(
                            current_rotations, ambient);

                    applyRotationGauge(
                        tangent, options.fixed_rotation_poses);

                    if (prof) {
                        const auto t2 = std::chrono::steady_clock::now();
                        ++prof->precond_apply_calls;
                        prof->precond_solve_us +=
                            std::chrono::duration<double, std::micro>(t1 - t0).count();
                        prof->precond_proj_us +=
                            std::chrono::duration<double, std::micro>(t2 - t1).count();
                    }

                    return tangent;
                };

        } else if (options.preconditioner) {
            tangent_preconditioner =
                [&options, &current_rotations](
                    const Eigen::VectorXd& input) {

                    Eigen::VectorXd ambient =
                        options.preconditioner(input);

                    Eigen::VectorXd tangent =
                        projectSparserSE3AmbientToTangent(
                            current_rotations, ambient);

                    applyRotationGauge(
                        tangent, options.fixed_rotation_poses);

                    return tangent;
                };
        }

        SparserSE3PTCGOptions step_ptcg_options = options.ptcg_options;
        if (options.use_adaptive_ptcg_forcing) {
            const double forcing_tol = std::min(
                options.forcing_max_tolerance,
                std::sqrt(std::max(0.0, gradient_norm)));
            step_ptcg_options.relative_tolerance = std::max(
                options.ptcg_options.relative_tolerance,
                forcing_tol);
        }

        // Existing, already-tested PTCG implementation.
        const SparserSE2PTCGResult subproblem =
            solveSparserSE2PTCG(
                gradient,
                hessian_operator,
                tangent_preconditioner,
                radius,
                step_ptcg_options);

        result.total_ptcg_iterations +=
            subproblem.iterations;

        if (subproblem.negative_curvature) {
            ++result.negative_curvature_steps;
        }

        if (auto* prof = getActiveSparserSE3ProfileStats()) {
            ++prof->ptcg_subproblems;
            prof->ptcg_total_iters += static_cast<std::uint64_t>(subproblem.iterations);
            if (subproblem.converged) {
                ++prof->ptcg_exit_converged;
            } else if (subproblem.reached_boundary && subproblem.negative_curvature) {
                ++prof->ptcg_exit_neg_curv;
            } else if (subproblem.reached_boundary) {
                ++prof->ptcg_exit_tr_boundary;
            } else if (subproblem.hit_iteration_limit) {
                ++prof->ptcg_exit_max_iters;
            } else {
                ++prof->ptcg_exit_other;
            }
        }

        Eigen::VectorXd step = subproblem.step;

        applyRotationGauge(
            step, options.fixed_rotation_poses);

        const double step_norm = step.norm();
        // v4: trust-region bookkeeping in the norm pTCG used (M-norm if enabled)
        const double tr_step_norm =
            sparserPTCGUsesPreconditionedNorm() ? subproblem.step_norm : step_norm;

        if (step_norm <=
            std::numeric_limits<double>::epsilon() *
            std::max(1.0, current_rotations.norm())) {

            result.status =
                "pTCG returned a numerically zero step";
            break;
        }

        // Candidate rotations remain on SO(3).
        const Eigen::VectorXd candidate_rotations =
            retractSparserSE3Rotations(
                current_rotations, step);

        const Eigen::VectorXd delta_rotations = candidate_rotations - current_rotations;
        Eigen::VectorXd candidate_residual;
        double candidate_cost = 0.0, actual_reduction = 0.0;
        if (options.use_row_grouped_operator) {
            const Eigen::VectorXd qs_sum = applySparserSE3ReducedNormalOperatorRowGroupedRankD(problem, candidate_rotations + current_rotations, 3);
            actual_reduction = -delta_rotations.dot(qs_sum);
            candidate_cost = std::max(0.0, cost - actual_reduction);
        } else {
            const Eigen::VectorXd delta_residual = evaluateReducedResidual(problem, delta_rotations);
            candidate_residual = residual + delta_residual;
            candidate_cost = candidate_residual.squaredNorm();
            actual_reduction = -2.0 * residual.dot(delta_residual) - delta_residual.squaredNorm();
        }

        const double predicted_reduction =
            subproblem.predicted_reduction;

        double ratio =
            -std::numeric_limits<double>::infinity();

        if (predicted_reduction > 0.0 &&
            std::isfinite(predicted_reduction) &&
            std::isfinite(actual_reduction)) {

            ratio = actual_reduction / predicted_reduction;
        }

        result.actual_reduction_history.push_back(
            actual_reduction);

        result.predicted_reduction_history.push_back(
            predicted_reduction);

        result.acceptance_ratio_history.push_back(ratio);
        result.final_acceptance_ratio = ratio;

        const double old_radius = radius;

        if (ratio < options.shrink_threshold) {
            radius = std::max(
                options.minimum_radius,
                options.shrink_factor * std::min(radius, tr_step_norm));

        } else if (ratio > options.expansion_threshold &&
                   tr_step_norm >= 0.8 * old_radius) {

            radius = std::min(
                options.maximum_radius,
                options.expansion_factor * radius);
        }

        if (ratio > options.acceptance_threshold &&
            actual_reduction > 0.0 &&
            std::isfinite(candidate_cost)) {

            result.rotations = candidate_rotations;
            if (!options.use_row_grouped_operator) residual = candidate_residual;
            cost = candidate_cost;
            ++result.accepted_steps;
            euclidean_gradient = options.use_row_grouped_operator ? evaluateSparserSE3ReducedGradientRankD(problem, result.rotations, 3) : evaluateSparserSE3ReducedGradient(problem, result.rotations);

            gradient =
                projectSparserSE3AmbientToTangent(
                    result.rotations, euclidean_gradient);

            applyRotationGauge(
                gradient, options.fixed_rotation_poses);

        } else {
            ++result.rejected_steps;
        }

        result.iterations = iteration + 1;
        result.final_cost = cost;
        result.final_radius = radius;
        result.cost_history.push_back(cost);
        result.iteration_elapsed_ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - rtr_loop_start).count());
        result.post_step_gradient_norm_history.push_back(gradient.norm());
        {   // V1.5 stopping rules (off unless set in the options)
            const double f_scale = std::max(1.0, std::abs(cost));
            const bool accepted_now = ratio > options.acceptance_threshold &&
                                      actual_reduction > 0.0 && std::isfinite(candidate_cost);
            if (options.precision_floor_factor > 0.0 && std::isfinite(predicted_reduction) &&
                predicted_reduction < options.precision_floor_factor *
                                          std::numeric_limits<double>::epsilon() * f_scale) {
                result.converged = true;
                result.status = "Model decrease below floating-point precision";
                break;
            }
            if (options.relative_decrease_tolerance > 0.0 && accepted_now &&
                actual_reduction < options.relative_decrease_tolerance * f_scale) {
                result.converged = true;
                result.status = "Relative decrease tolerance reached";
                break;
            }
        }
        if (options.record_rounded_rotations_history) result.rounded_rotations_history.push_back(result.rotations);

        if (radius <= options.minimum_radius) {
            result.status =
                "Minimum trust-region radius reached";
            break;
        }
    }

    const auto rtr_loop_stop = std::chrono::steady_clock::now();

    result.rtr_loop_ms =
        std::chrono::duration<double, std::milli>(
            rtr_loop_stop - rtr_loop_start)
            .count();

    // Recompute diagnostics at the final accepted iterate.
    gradient =
        projectSparserSE3AmbientToTangent(
            result.rotations, euclidean_gradient);

    applyRotationGauge(
        gradient, options.fixed_rotation_poses);

    result.final_cost =
        evaluateSparserSE3ReducedSquaredCost(
            problem, result.rotations);

    result.gradient_norm =
        sparserSE3TangentNorm(gradient);

    result.final_radius = radius;

    const double final_grad_tol = std::max(
        options.gradient_tolerance,
        options.relative_gradient_tolerance * std::max(1.0, result.final_cost));
    if (result.gradient_norm <= final_grad_tol) {
        result.converged = true;
        result.status =
            "Riemannian gradient tolerance reached";

    } else if (result.status.empty()) {
        result.status =
            "Maximum RTR iterations reached";
    }

    return result;
}

}  // namespace cora_symforce
