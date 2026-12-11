#include "cora_symforce/sparser_varpro_ptcg.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>

// v4 (accelerated_varpro_integration_v4/11_patch_v4_prototype.py):
//  * ACCEL_VARPRO_PTCG_MNORM=1 switches pTCG to the preconditioned
//    Steihaug-Toint method (Conn-Gould-Toint Alg. 7.5.1, the same scheme as
//    Optimization::STPCG used by VarPro's TNT):
//      - trust region measured in the M-norm ||s||_M = sqrt(s' P^{-1} s),
//        tracked by the standard recurrences (no extra operator applications);
//      - stopping on the P-norm residual sqrt(r' P r).
//    result.step_norm is then the M-norm, and the RTR radius lives in that norm.
//  * Both modes: H*s is accumulated during CG, so the extra Hessian product
//    that was used for the model decrease at the end is gone.
//  Default (variable unset or 0) keeps the original Euclidean behaviour.
//  v5: ACCEL_VARPRO_PTCG_LOG=<file> appends one CSV row per CG iteration
//      (alpha, beta -> Lanczos spectrum of the preconditioned Hessian;
//      see 15_ptcg_spectrum.py). Off by default; no cost when unset.

namespace cora_symforce {

bool sparserPTCGUsesPreconditionedNorm() {
    static const bool enabled = [] {
        const char* v = std::getenv("ACCEL_VARPRO_PTCG_MNORM");
        return v != nullptr && *v != '\0' && std::atoi(v) != 0;
    }();
    return enabled;
}

namespace {

// v5 CG log (ACCEL_VARPRO_PTCG_LOG). Rows:
//   solve,k,alpha,beta,res_euclid,res_pnorm,curvature_over_dirsq,mnorm,radius
// and one "solve,-1,...,status" row at exit.
struct PTCGLog {
    std::ofstream f;
    std::mutex m;
    long solve = -1;
    bool on = false;
    PTCGLog() {
        const char* p = std::getenv("ACCEL_VARPRO_PTCG_LOG");
        if (p != nullptr && *p != '\0') {
            f.open(p, std::ios::out | std::ios::trunc);
            on = static_cast<bool>(f);
            if (on) {
                f.precision(10);
                f << "solve,k,alpha,beta,res_euclid,res_pnorm,curv_over_dirsq,mnorm,radius,status\n";
            }
        }
    }
};
PTCGLog& ptcgLog() {
    static PTCGLog log;
    return log;
}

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

// Same quadratic in the M-norm: ||s + tau p||_M = radius, using the tracked
// inner products sMs = s'Ms, sMp = s'Mp, pMp = p'Mp.
double boundaryIntersectionM(double sMs, double sMp, double pMp, double radius) {
    if (!(pMp > 0.0) || !std::isfinite(pMp)) {
        throw std::runtime_error(
            "pTCG (M-norm) boundary intersection received a zero/non-finite direction");
    }
    const double discriminant =
        std::max(0.0, sMp * sMp + pMp * (radius * radius - sMs));
    const double root = (-sMp + std::sqrt(discriminant)) / pMp;
    if (!std::isfinite(root) || root < 0.0) {
        throw std::runtime_error(
            "pTCG (M-norm) could not compute a valid trust-region boundary step");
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

    const bool mnorm = sparserPTCGUsesPreconditionedNorm() && static_cast<bool>(preconditioner);
    PTCGLog& log = ptcgLog();
    long solve_id = -1;
    if (log.on) {
        std::lock_guard<std::mutex> lk(log.m);
        solve_id = ++log.solve;
    }
    auto logRow = [&](int k, double alpha_k, double beta_k, const Eigen::VectorXd& r,
                      double rz_k, double curv_k, const char* status) {
        if (!log.on) return;
        std::lock_guard<std::mutex> lk(log.m);
        log.f << solve_id << ',' << k << ',' << alpha_k << ',' << beta_k << ','
              << r.norm() << ',' << std::sqrt(std::max(0.0, rz_k)) << ',' << curv_k << ','
              << (mnorm ? 1 : 0) << ',' << radius << ',' << status << '\n';
    };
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
    Eigen::VectorXd Hstep = Eigen::VectorXd::Zero(n);

    Eigen::VectorXd residual = gradient;
    Eigen::VectorXd z;
    double rz = 0.0;

    if (mnorm) {
        z = applyPreconditioner(residual);
        rz = dot(residual, z);
        if (!(rz > 0.0) || !std::isfinite(rz)) {
            throw std::runtime_error(
                "pTCG preconditioner must be positive definite on the tangent space");
        }
        result.initial_residual_norm = std::sqrt(rz);
    } else {
        result.initial_residual_norm = residual.norm();
    }
    result.final_residual_norm = result.initial_residual_norm;

    const double tolerance = std::max(
        options.absolute_tolerance,
        options.relative_tolerance * result.initial_residual_norm);

    if (result.initial_residual_norm <= tolerance) {
        result.converged = true;
        result.status = "initial gradient is below tolerance";
        result.step_norm = 0.0;
        result.predicted_reduction = 0.0;
        return result;
    }

    if (!mnorm) {
        z = applyPreconditioner(residual);
        rz = dot(residual, z);
        if (!(rz > 0.0) || !std::isfinite(rz)) {
            throw std::runtime_error(
                "pTCG preconditioner must be positive definite on the tangent space");
        }
    }

    Eigen::VectorXd direction = -z;
    Eigen::VectorXd Hd(n);

    // M-norm bookkeeping (only used when mnorm).
    double sMs = 0.0;
    double sMp = 0.0;
    double pMp = rz;
    double last_alpha = 0.0;  // v5 log: alpha of the last CG iteration

    for (int k = 0; k < options.max_iterations; ++k) {
        Hd = hessian_operator(direction);
        validateVector(Hd, n, "Hessian operator");

        const double curvature = dot(direction, Hd);
        const double dir_sq = mnorm ? pMp : direction.squaredNorm();
        // Rayleigh quotient in the P-geometry (curvature / ||p||_M^2) is only
        // exact in M-norm mode; Euclidean mode logs curvature / ||p||^2.
        const double curv_ratio = curvature / std::max(dir_sq, 1e-300);

        // Negative or numerically zero curvature: move to the boundary.
        if (curvature <= options.curvature_tolerance * dir_sq) {
            const double tau = mnorm
                ? boundaryIntersectionM(sMs, sMp, pMp, radius)
                : boundaryIntersection(result.step, direction, radius);

            result.step.noalias() += tau * direction;
            Hstep.noalias() += tau * Hd;
            if (mnorm) sMs = radius * radius;
            result.iterations = k + 1;
            result.reached_boundary = true;
            result.negative_curvature = curvature < 0.0;
            result.status = result.negative_curvature
                ? "negative curvature: boundary reached"
                : "near-zero curvature: boundary reached";
            break;
        }

        const double alpha = rz / curvature;
        last_alpha = alpha;

        bool hits_boundary = false;
        double sMs_candidate = 0.0;
        if (mnorm) {
            sMs_candidate = sMs + 2.0 * alpha * sMp + alpha * alpha * pMp;
            hits_boundary = std::sqrt(std::max(0.0, sMs_candidate)) >=
                            radius * (1.0 - options.boundary_tolerance);
        } else {
            hits_boundary = (result.step + alpha * direction).norm() >=
                            radius * (1.0 - options.boundary_tolerance);
        }

        if (hits_boundary) {
            const double tau = mnorm
                ? boundaryIntersectionM(sMs, sMp, pMp, radius)
                : boundaryIntersection(result.step, direction, radius);

            result.step.noalias() += tau * direction;
            Hstep.noalias() += tau * Hd;
            if (mnorm) sMs = radius * radius;
            result.iterations = k + 1;
            result.reached_boundary = true;
            result.status = "trust-region boundary reached";
            break;
        }

        result.step.noalias() += alpha * direction;
        Hstep.noalias() += alpha * Hd;
        residual.noalias() += alpha * Hd;
        if (mnorm) sMs = sMs_candidate;

        result.iterations = k + 1;

        double rz_new = 0.0;
        if (mnorm) {
            z = applyPreconditioner(residual);
            rz_new = dot(residual, z);
            if (!(rz_new > 0.0) || !std::isfinite(rz_new)) {
                result.status = "preconditioned residual lost positive definiteness";
                break;
            }
            result.final_residual_norm = std::sqrt(rz_new);
        } else {
            result.final_residual_norm = residual.norm();
        }

        if (result.final_residual_norm <= tolerance) {
            result.converged = true;
            result.status = "preconditioned CG converged";
            break;
        }

        if (!mnorm) {
            z = applyPreconditioner(residual);
            rz_new = dot(residual, z);
            if (!(rz_new > 0.0) || !std::isfinite(rz_new)) {
                result.status = "preconditioned residual lost positive definiteness";
                break;
            }
        }

        const double beta = rz_new / rz;
        logRow(k, alpha, beta, residual, rz_new, curv_ratio, "");
        if (mnorm) {
            sMp = beta * (sMp + alpha * pMp);
            pMp = rz_new + beta * beta * pMp;
        }
        direction = -z + beta * direction;
        rz = rz_new;
    }

    if (result.status.empty()) {
        result.hit_iteration_limit = true;
        result.status = "maximum pTCG iterations reached";
    }
    logRow(-1, last_alpha, 0.0, residual, rz, 0.0, result.status.c_str());

    result.step_norm = mnorm ? std::sqrt(std::max(0.0, sMs)) : result.step.norm();

    const double model_change =
        gradient.dot(result.step) + 0.5 * result.step.dot(Hstep);

    result.predicted_reduction = -model_change;

    return result;
}

}  // namespace cora_symforce
