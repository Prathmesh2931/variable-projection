#include "cora_symforce/sparser_varpro_ptcg.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace cora_symforce {
namespace {

double dot(const Eigen::VectorXd& a, const Eigen::VectorXd& b) {
    return a.dot(b);
}

double boundaryIntersection(
    const Eigen::VectorXd& eta,
    const Eigen::VectorXd& direction,
    double radius) {

    const double a = direction.squaredNorm();
    const double b = eta.dot(direction);
    const double c = eta.squaredNorm() - radius * radius;

    if (!(a > 0.0) || !std::isfinite(a)) {
        throw std::runtime_error(
            "pTCG boundary intersection received a zero/non-finite direction");
    }

    const double discriminant = std::max(0.0, b * b - a * c);
    const double root = (-b + std::sqrt(discriminant)) / a;

    if (!std::isfinite(root) || root < 0.0) {
        throw std::runtime_error(
            "pTCG could not compute a valid trust-region boundary step");
    }

    return root;
}

void validateVector(
    const Eigen::VectorXd& value,
    Eigen::Index expected_size,
    const char* name) {

    if (value.size() != expected_size) {
        throw std::runtime_error(
            std::string("pTCG: ") + name + " returned an incorrect vector size");
    }

    if (!value.allFinite()) {
        throw std::runtime_error(
            std::string("pTCG: ") + name + " returned non-finite values");
    }
}

}  // namespace

SparserSE2PTCGResult solveSparserSE2PTCG(
    const Eigen::VectorXd& gradient,
    const SparserSE2LinearOperator& hessian_operator,
    const SparserSE2LinearOperator& preconditioner,
    double radius,
    const SparserSE2PTCGOptions& options) {

    if (gradient.size() == 0 || !gradient.allFinite()) {
        throw std::invalid_argument("pTCG requires a nonempty finite gradient");
    }
    if (!hessian_operator) {
        throw std::invalid_argument("pTCG requires a Hessian operator");
    }
    if (!(radius > 0.0) || !std::isfinite(radius)) {
        throw std::invalid_argument("pTCG radius must be positive and finite");
    }
    if (options.max_iterations <= 0 ||
        options.relative_tolerance < 0.0 ||
        options.absolute_tolerance < 0.0 ||
        options.curvature_tolerance < 0.0 ||
        options.boundary_tolerance < 0.0) {
        throw std::invalid_argument("pTCG received invalid options");
    }

    const Eigen::Index n = gradient.size();

    auto applyPreconditioner = [&](const Eigen::VectorXd& residual) {
        Eigen::VectorXd z = preconditioner
            ? preconditioner(residual)
            : residual;

        validateVector(z, n, "preconditioner");
        return z;
    };

    SparserSE2PTCGResult result;
    result.step = Eigen::VectorXd::Zero(n);

    Eigen::VectorXd residual = gradient;
    result.initial_residual_norm = residual.norm();
    result.final_residual_norm = result.initial_residual_norm;

    const double tolerance = std::max(
        options.absolute_tolerance,
        options.relative_tolerance * result.initial_residual_norm);

    if (result.initial_residual_norm <= tolerance) {
        result.converged = true;
        result.status = "initial gradient is below tolerance";
        return result;
    }

    Eigen::VectorXd z = applyPreconditioner(residual);
    double rz = dot(residual, z);

    if (!(rz > 0.0) || !std::isfinite(rz)) {
        throw std::runtime_error(
            "pTCG preconditioner must be positive definite on the tangent space");
    }

    Eigen::VectorXd direction = -z;

    for (int k = 0; k < options.max_iterations; ++k) {
        Eigen::VectorXd Hd = hessian_operator(direction);
        validateVector(Hd, n, "Hessian operator");

        const double curvature = dot(direction, Hd);

        // Negative or numerically zero curvature: move to the boundary.
        if (curvature <= options.curvature_tolerance *
                             direction.squaredNorm()) {
            const double tau =
                boundaryIntersection(result.step, direction, radius);

            result.step.noalias() += tau * direction;
            result.iterations = k + 1;
            result.reached_boundary = true;
            result.negative_curvature = curvature < 0.0;
            result.status = result.negative_curvature
                ? "negative curvature: boundary reached"
                : "near-zero curvature: boundary reached";
            break;
        }

        const double alpha = rz / curvature;
        const Eigen::VectorXd candidate =
            result.step + alpha * direction;

        if (candidate.norm() >= radius * (1.0 - options.boundary_tolerance)) {
            const double tau =
                boundaryIntersection(result.step, direction, radius);

            result.step.noalias() += tau * direction;
            result.iterations = k + 1;
            result.reached_boundary = true;
            result.status = "trust-region boundary reached";
            break;
        }

        result.step = candidate;
        residual.noalias() += alpha * Hd;

        result.iterations = k + 1;
        result.final_residual_norm = residual.norm();

        if (result.final_residual_norm <= tolerance) {
            result.converged = true;
            result.status = "preconditioned CG converged";
            break;
        }

        z = applyPreconditioner(residual);
        const double rz_new = dot(residual, z);

        if (!(rz_new > 0.0) || !std::isfinite(rz_new)) {
            result.status = "preconditioned residual lost positive definiteness";
            break;
        }

        const double beta = rz_new / rz;
        direction = -z + beta * direction;
        rz = rz_new;
    }

    if (result.status.empty()) {
        result.hit_iteration_limit = true;
        result.status = "maximum pTCG iterations reached";
    }

    result.step_norm = result.step.norm();

    Eigen::VectorXd Hstep = hessian_operator(result.step);
    validateVector(Hstep, n, "Hessian operator");

    const double model_change =
        gradient.dot(result.step) + 0.5 * result.step.dot(Hstep);

    result.predicted_reduction = -model_change;

    return result;
}

}  // namespace cora_symforce
