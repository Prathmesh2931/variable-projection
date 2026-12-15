#include "cora_symforce/sparser_varpro_se3_reduced.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>  // accel-setup-v9
#include <iostream>
#include <cmath>
#include <stdexcept>
#include <string>

#include <Eigen/SparseCholesky>

namespace cora_symforce {

namespace {
// accel-setup-v9: small helpers for the setup timers and switches
bool setupEnvFlag(const char* name, bool default_value) {
    const char* s = std::getenv(name);
    if (s == nullptr || *s == '\0') return default_value;
    return std::atoi(s) != 0;
}

// Prints how long each setup step took (only with ACCEL_VARPRO_PROFILE=1).
// lap() prints the time since the previous lap.
struct SetupLapTimer {
    const char* tag;
    bool on;
    std::chrono::steady_clock::time_point last;

    explicit SetupLapTimer(const char* t)
        : tag(t),
          on(setupEnvFlag("ACCEL_VARPRO_PROFILE", false)),
          last(std::chrono::steady_clock::now()) {}

    void lap(const char* what) {
        const auto now = std::chrono::steady_clock::now();
        if (on) {
            std::cout << "[setup:" << tag << "] " << what << " "
                      << std::chrono::duration<double, std::milli>(now - last).count()
                      << " ms" << std::endl;
        }
        last = now;
    }
};
}  // namespace
namespace {
thread_local SparserSE3ProfileStats* g_active_profile_stats = nullptr;
}  // namespace

void setActiveSparserSE3ProfileStats(SparserSE3ProfileStats* stats) {
    g_active_profile_stats = stats;
}

SparserSE3ProfileStats* getActiveSparserSE3ProfileStats() {
    return g_active_profile_stats;
}

namespace {

void validateReducedProblem(
    const SparserSE3ReducedProblem& problem) {

    const auto& translation = problem.translation;

    const Eigen::Index nfree =
        translation.num_free_translation_poses;

    const Eigen::Index translation_dimension = 3 * nfree;

    if (problem.Ac.rows() != problem.num_residual_rows ||
        problem.Ac.cols() != problem.num_rotation_variables) {
        throw std::invalid_argument(
            "SE3 reduced problem: inconsistent Ac dimensions.");
    }

    if (problem.Qc.rows() != problem.num_rotation_variables ||
        problem.Qc.cols() != problem.num_rotation_variables) {
        throw std::invalid_argument(
            "SE3 reduced problem: inconsistent Qc dimensions.");
    }

    if (problem.B.rows() != problem.num_rotation_variables ||
        problem.B.cols() != translation_dimension) {
        throw std::invalid_argument(
            "SE3 reduced problem: inconsistent B dimensions.");
    }

    if (translation.C.rows() != problem.num_residual_rows ||
        translation.C.cols() != translation_dimension ||
        translation.D.rows() != translation.num_edges ||
        translation.D.cols() != nfree ||
        translation.G_scalar.rows() != nfree ||
        translation.G_scalar.cols() != nfree) {
        throw std::invalid_argument(
            "SE3 reduced problem: inconsistent translation dimensions.");
    }

    if (nfree > 0 &&
        (!translation.cholesky_computed ||
         translation.L_scalar.rows() != nfree ||
         translation.L_scalar.cols() != nfree ||
         translation.permutationP.size() != nfree)) {
        throw std::invalid_argument(
            "SE3 reduced problem: missing scalar Cholesky factors.");
    }
}

void validateRotationVector(
    const SparserSE3ReducedProblem& problem,
    const Eigen::VectorXd& vector,
    const char* operation) {

    if (vector.size() != problem.num_rotation_variables) {
        throw std::invalid_argument(
            std::string("SE3 reduced problem: invalid vector size in ") +
            operation + ".");
    }

    if (!vector.allFinite()) {
        throw std::invalid_argument(
            std::string("SE3 reduced problem: non-finite vector in ") +
            operation + ".");
    }
}

}  // namespace

SparserSE3ReducedProblem buildSparserSE3ReducedProblem(
    const SparserSE3GraphAssembly& assembly,
    const SparserSE3TranslationFactorization& translation) {

    if (assembly.num_poses < 0 || assembly.num_edges < 0 ||
        translation.num_poses != assembly.num_poses ||
        translation.num_edges != assembly.num_edges) {
        throw std::invalid_argument(
            "SE3 reduced problem: graph and translation metadata mismatch.");
    }

    const int expected_rows = 12 * assembly.num_edges;
    const int expected_rotation_columns = 9 * assembly.num_poses;

    const int nfree =
        translation.num_free_translation_poses;

    if (assembly.Ac.rows() != expected_rows ||
        assembly.Ac.cols() != expected_rotation_columns ||
        translation.C.rows() != expected_rows ||
        translation.C.cols() != 3 * nfree ||
        translation.D.rows() != assembly.num_edges ||
        translation.D.cols() != nfree ||
        translation.G_scalar.rows() != nfree ||
        translation.G_scalar.cols() != nfree) {
        throw std::invalid_argument(
            "SE3 reduced problem: invalid input matrix dimensions.");
    }

    if (!std::isfinite(translation.factorization_relative_error) ||
        !std::isfinite(translation.kronecker_structure_relative_error)) {
        throw std::invalid_argument(
            "SE3 reduced problem: invalid translation factorization error.");
    }

    if (nfree > 0 &&
        (!translation.cholesky_computed ||
         translation.L_scalar.rows() != nfree ||
         translation.L_scalar.cols() != nfree ||
         translation.permutationP.size() != nfree)) {
        throw std::invalid_argument(
            "SE3 reduced problem: missing or inconsistent scalar Cholesky factors.");
    }

    SparserSE3ReducedProblem problem;
    SetupLapTimer timer("reduced");

    problem.Ac = assembly.Ac;
    problem.Ac.makeCompressed();

    problem.translation = translation;
    timer.lap("copy Ac + translation factor");

    problem.num_rotation_variables = expected_rotation_columns;
    problem.num_residual_rows = expected_rows;

    // Qc = Ac^T Ac.
    problem.Qc = problem.Ac.transpose() * problem.Ac;
    problem.Qc.makeCompressed();
    timer.lap("Qc = Ac^T Ac (9N x 9N)");

    // B = Ac^T C.
    problem.B = problem.Ac.transpose() * problem.translation.C;
    problem.B.makeCompressed();
    timer.lap("B = Ac^T C");

    // Extract single-axis row-grouped matrices Qc_bar (3N x 3N)
    // and B_bar (3N x nfree) and verify exact Kronecker symmetry.
    const int n = translation.num_poses;
    const int n3 = 3 * n;
    using Triplet = Eigen::Triplet<double, int>;

    problem.Qc_bar.resize(n3, n3);
    std::vector<Triplet> qc_bar_triplets;
    qc_bar_triplets.reserve(static_cast<std::size_t>(problem.Qc.nonZeros() / 3 + 1));

    double max_qc_diff = 0.0;
    double max_qc_val = 0.0;
    for (int col_bar = 0; col_bar < n3; ++col_bar) {
        const int col0 = 3 * col_bar;
        for (SparserSE3SparseMatrix::InnerIterator it(problem.Qc, col0); it; ++it) {
            const int row_full = it.row();
            max_qc_val = std::max(max_qc_val, std::abs(it.value()));
            if (row_full % 3 != 0) {
                max_qc_diff = std::max(max_qc_diff, std::abs(it.value()));
                continue;
            }
            const int row_bar = row_full / 3;
            const double v0 = it.value();
            const double v1 = problem.Qc.coeff(row_full + 1, col0 + 1);
            const double v2 = problem.Qc.coeff(row_full + 2, col0 + 2);
            max_qc_diff = std::max(max_qc_diff, std::max(std::abs(v1 - v0), std::abs(v2 - v0)));
            qc_bar_triplets.emplace_back(row_bar, col_bar, v0);
        }
    }
    problem.Qc_bar.setFromTriplets(qc_bar_triplets.begin(), qc_bar_triplets.end());
    problem.Qc_bar.makeCompressed();

    problem.B_bar.resize(n3, nfree);
    std::vector<Triplet> b_bar_triplets;
    b_bar_triplets.reserve(static_cast<std::size_t>(problem.B.nonZeros() / 3 + 1));

    double max_b_diff = 0.0;
    double max_b_val = 0.0;
    for (int p = 0; p < nfree; ++p) {
        const int col0 = 3 * p;
        for (SparserSE3SparseMatrix::InnerIterator it(problem.B, col0); it; ++it) {
            const int row_full = it.row();
            max_b_val = std::max(max_b_val, std::abs(it.value()));
            if (row_full % 3 != 0) {
                max_b_diff = std::max(max_b_diff, std::abs(it.value()));
                continue;
            }
            const int row_bar = row_full / 3;
            const double v0 = it.value();
            const double v1 = problem.B.coeff(row_full + 1, col0 + 1);
            const double v2 = problem.B.coeff(row_full + 2, col0 + 2);
            max_b_diff = std::max(max_b_diff, std::max(std::abs(v1 - v0), std::abs(v2 - v0)));
            b_bar_triplets.emplace_back(row_bar, p, v0);
        }
    }
    problem.B_bar.setFromTriplets(b_bar_triplets.begin(), b_bar_triplets.end());
    problem.B_bar.makeCompressed();
    timer.lap("Qc_bar, B_bar + Kronecker check");

    const double qc_rel_err = max_qc_diff / std::max(1.0, max_qc_val);
    const double b_rel_err = max_b_diff / std::max(1.0, max_b_val);
    problem.row_grouped_operator_relative_error = std::max(qc_rel_err, b_rel_err);

    if (problem.row_grouped_operator_relative_error > 1e-11) {
        throw std::invalid_argument(
            "SE3 reduced problem: operator violates scalar-weight Kronecker symmetry.");
    }

    validateReducedProblem(problem);
    timer.lap("validate");

    return problem;
}

Eigen::VectorXd solveSparserSE3TranslationMetric(
    const SparserSE3TranslationFactorization& translation,
    const Eigen::VectorXd& rhs) {

    const Eigen::Index nfree =
        translation.num_free_translation_poses;

    const Eigen::Index dimension = 3 * nfree;

    if (translation.D.cols() != nfree ||
        translation.G_scalar.rows() != nfree ||
        translation.G_scalar.cols() != nfree ||
        translation.L_scalar.rows() != nfree ||
        translation.L_scalar.cols() != nfree) {
        throw std::invalid_argument(
            "SE3 translation solve: inconsistent scalar factor dimensions.");
    }

    if (rhs.size() != dimension) {
        throw std::invalid_argument(
            "SE3 translation solve: right-hand-side dimension mismatch.");
    }

    if (!rhs.allFinite()) {
        throw std::invalid_argument(
            "SE3 translation solve: non-finite right-hand side.");
    }

    if (nfree == 0) {
        return Eigen::VectorXd(0);
    }

    if (!translation.cholesky_computed ||
        translation.permutationP.size() != nfree) {
        throw std::logic_error(
            "SE3 translation solve: scalar Cholesky factors unavailable.");
    }

    // Convert pose-major RHS:
    //
    //   [bx0, by0, bz0, bx1, by1, bz1, ...]
    //
    // into an nfree x 3 matrix with one coordinate per column.

    Eigen::MatrixXd rhs_matrix(nfree, 3);

    for (Eigen::Index pose = 0; pose < nfree; ++pose) {
        rhs_matrix.row(pose) =
            rhs.segment<3>(3 * pose).transpose();
    }

    // P G_scalar P^T = L_scalar L_scalar^T.
    // All three coordinate systems share this factorization.

    const Eigen::MatrixXd permuted_rhs =
        translation.permutationP * rhs_matrix;

    const Eigen::MatrixXd forward =
        translation.L_scalar
            .triangularView<Eigen::Lower>()
            .solve(permuted_rhs);

    const Eigen::MatrixXd backward =
        translation.L_scalar.transpose()
            .triangularView<Eigen::Upper>()
            .solve(forward);

    const Eigen::MatrixXd solution_matrix =
        translation.permutationP.transpose() * backward;

    Eigen::VectorXd solution(dimension);

    for (Eigen::Index pose = 0; pose < nfree; ++pose) {
        solution.segment<3>(3 * pose) =
            solution_matrix.row(pose).transpose();
    }

    if (!solution.allFinite()) {
        throw std::runtime_error(
            "SE3 translation solve: non-finite solution.");
    }

    return solution;
}


Eigen::VectorXd applySparserSE3ReducedNormalOperator(
    const SparserSE3ReducedProblem& problem,
    const Eigen::VectorXd& v) {

    validateReducedProblem(problem);
    validateRotationVector(problem, v, "reduced normal operator");

    auto* prof = getActiveSparserSE3ProfileStats();
    if (!prof) {
        // Qs v = Qc v - B G_scalar^{-1} B^T v.
        const Eigen::VectorXd qcv = problem.Qc * v;
        const Eigen::VectorXd rhs = problem.B.transpose() * v;
        const Eigen::VectorXd z =
            solveSparserSE3TranslationMetric(problem.translation, rhs);
        return qcv - problem.B * z;
    }

    using Clock = std::chrono::steady_clock;
    const auto t0 = Clock::now();
    const Eigen::VectorXd qcv = problem.Qc * v;
    const auto t1 = Clock::now();
    const Eigen::VectorXd rhs = problem.B.transpose() * v;
    const auto t2 = Clock::now();
    const Eigen::VectorXd z =
        solveSparserSE3TranslationMetric(problem.translation, rhs);
    const auto t3 = Clock::now();
    Eigen::VectorXd out = qcv - problem.B * z;
    const auto t4 = Clock::now();

    ++prof->qcv_calls;
    prof->qcv_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
    ++prof->btv_calls;
    prof->btv_us += std::chrono::duration<double, std::micro>(t2 - t1).count();
    ++prof->trans_solve_calls;
    prof->trans_solve_us += std::chrono::duration<double, std::micro>(t3 - t2).count();
    ++prof->bz_calls;
    prof->bz_us += std::chrono::duration<double, std::micro>(t4 - t3).count();
    return out;
}

namespace {

inline void solveLowerScalarRowMajor3(
    const SparserSE3SparseMatrix& L,
    Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>& X) {
    const int n = static_cast<int>(L.cols());
    double* x_ptr = X.data();
    for (int j = 0; j < n; ++j) {
        double* xj = x_ptr + 3 * j;
        SparserSE3SparseMatrix::InnerIterator it(L, j);
        double diag = 0.0;
        if (it && it.row() == j) {
            diag = it.value();
            ++it;
        } else {
            for (SparserSE3SparseMatrix::InnerIterator scan(L, j); scan; ++scan) {
                if (scan.row() == j) {
                    diag = scan.value();
                    break;
                }
            }
        }
        const double inv_diag = 1.0 / diag;
        const double xj0 = xj[0] * inv_diag;
        const double xj1 = xj[1] * inv_diag;
        const double xj2 = xj[2] * inv_diag;
        xj[0] = xj0;
        xj[1] = xj1;
        xj[2] = xj2;

        for (; it; ++it) {
            const int i = it.row();
            if (i == j) continue;
            const double v = it.value();
            double* xi = x_ptr + 3 * i;
            xi[0] -= v * xj0;
            xi[1] -= v * xj1;
            xi[2] -= v * xj2;
        }
    }
}

inline void solveUpperScalarRowMajor3(
    const SparserSE3SparseMatrix& L,
    Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>& X) {
    const int n = static_cast<int>(L.cols());
    double* x_ptr = X.data();
    for (int j = n - 1; j >= 0; --j) {
        double* xj = x_ptr + 3 * j;
        double s0 = xj[0];
        double s1 = xj[1];
        double s2 = xj[2];
        double diag = 0.0;
        SparserSE3SparseMatrix::InnerIterator it(L, j);
        if (it && it.row() == j) {
            diag = it.value();
            ++it;
        }
        for (; it; ++it) {
            const int i = it.row();
            const double v = it.value();
            if (i == j) {
                diag = v;
            } else {
                const double* xi = x_ptr + 3 * i;
                s0 -= v * xi[0];
                s1 -= v * xi[1];
                s2 -= v * xi[2];
            }
        }
        const double inv_diag = 1.0 / diag;
        xj[0] = s0 * inv_diag;
        xj[1] = s1 * inv_diag;
        xj[2] = s2 * inv_diag;
    }
}

}  // namespace

Eigen::VectorXd applySparserSE3ReducedNormalOperatorRowGrouped(
    const SparserSE3ReducedProblem& problem,
    const Eigen::VectorXd& v) {

    using RowMatrix3 = Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>;

    validateReducedProblem(problem);
    validateRotationVector(problem, v, "row-grouped reduced normal operator");

    const auto& translation = problem.translation;
    const Eigen::Index n = translation.num_poses;
    const Eigen::Index n3 = 3 * n;
    const Eigen::Index nfree = translation.num_free_translation_poses;

    if (problem.Qc_bar.rows() != n3 || problem.Qc_bar.cols() != n3 ||
        problem.B_bar.rows() != n3 || problem.B_bar.cols() != nfree) {
        throw std::invalid_argument(
            "SE3 reduced problem: inconsistent row-grouped operator dimensions.");
    }

    // Zero-copy RowMajor views directly over v and out.
    Eigen::Map<const RowMatrix3> V_bar(v.data(), n3, 3);
    Eigen::VectorXd out(9 * n);
    Eigen::Map<RowMatrix3> qcv_bar(out.data(), n3, 3);

    auto* prof = getActiveSparserSE3ProfileStats();
    using Clock = std::chrono::steady_clock;

    if (!prof) {
        qcv_bar.noalias() = problem.Qc_bar * V_bar;
        if (nfree > 0) {
            RowMatrix3 rhs_bar(nfree, 3);
            rhs_bar.noalias() = problem.B_bar.transpose() * V_bar;

            RowMatrix3 work = translation.permutationP * rhs_bar;
            solveLowerScalarRowMajor3(translation.L_scalar, work);
            solveUpperScalarRowMajor3(translation.L_scalar, work);
            const RowMatrix3 z_bar = translation.permutationP.transpose() * work;

            qcv_bar.noalias() -= problem.B_bar * z_bar;
        }
        return out;
    }

    const auto t0 = Clock::now();
    qcv_bar.noalias() = problem.Qc_bar * V_bar;
    const auto t1 = Clock::now();

    ++prof->qcv_calls;
    prof->qcv_us += std::chrono::duration<double, std::micro>(t1 - t0).count();

    if (nfree > 0) {
        RowMatrix3 rhs_bar(nfree, 3);
        rhs_bar.noalias() = problem.B_bar.transpose() * V_bar;
        const auto t2 = Clock::now();

        RowMatrix3 work = translation.permutationP * rhs_bar;
        solveLowerScalarRowMajor3(translation.L_scalar, work);
        solveUpperScalarRowMajor3(translation.L_scalar, work);
        const RowMatrix3 z_bar = translation.permutationP.transpose() * work;
        const auto t3 = Clock::now();

        qcv_bar.noalias() -= problem.B_bar * z_bar;
        const auto t4 = Clock::now();

        ++prof->btv_calls;
        prof->btv_us += std::chrono::duration<double, std::micro>(t2 - t1).count();
        ++prof->trans_solve_calls;
        prof->trans_solve_us += std::chrono::duration<double, std::micro>(t3 - t2).count();
        ++prof->bz_calls;
        prof->bz_us += std::chrono::duration<double, std::micro>(t4 - t3).count();
    }

    return out;
}

double evaluateSparserSE3ReducedSquaredCost(
    const SparserSE3ReducedProblem& problem,
    const Eigen::VectorXd& Xc) {

    validateReducedProblem(problem);
    validateRotationVector(problem, Xc, "reduced cost");

    const Eigen::VectorXd rhs =
        problem.B.transpose() * Xc;

    const Eigen::VectorXd q =
        -solveSparserSE3TranslationMetric(
            problem.translation, rhs);

    const Eigen::VectorXd residual =
        problem.Ac * Xc +
        problem.translation.C * q;

    const double cost = residual.squaredNorm();

    if (!std::isfinite(cost)) {
        throw std::runtime_error(
            "SE3 reduced cost: non-finite objective.");
    }

    return cost;
}

Eigen::VectorXd evaluateSparserSE3ReducedGradient(
    const SparserSE3ReducedProblem& problem,
    const Eigen::VectorXd& Xc) {

    validateRotationVector(problem, Xc, "reduced gradient");

    return 2.0 *
        applySparserSE3ReducedNormalOperator(problem, Xc);
}

Eigen::VectorXd applySparserSE3ReducedHessian(
    const SparserSE3ReducedProblem& problem,
    const Eigen::VectorXd& v) {

    validateRotationVector(problem, v, "reduced Hessian");

    return 2.0 *
        applySparserSE3ReducedNormalOperator(problem, v);
}

Eigen::VectorXd applySparserSE3ReducedHessianRowGrouped(
    const SparserSE3ReducedProblem& problem,
    const Eigen::VectorXd& v) {

    validateRotationVector(problem, v, "row-grouped reduced Hessian");

    return 2.0 *
        applySparserSE3ReducedNormalOperatorRowGrouped(problem, v);
}

Eigen::VectorXd recoverSparserSE3AnchorFixedTranslations(
    const SparserSE3ReducedProblem& problem,
    const Eigen::VectorXd& Xc) {

    validateReducedProblem(problem);
    validateRotationVector(problem, Xc, "translation recovery");

    const auto& translation = problem.translation;

    const Eigen::VectorXd rhs =
        problem.B.transpose() * Xc;

    const Eigen::VectorXd q =
        -solveSparserSE3TranslationMetric(translation, rhs);

    Eigen::VectorXd Xf =
        Eigen::VectorXd::Zero(3 * translation.num_poses);

    for (int pose = 0; pose < translation.num_poses; ++pose) {
        const int reduced_base =
            translation.reduced_col_by_pose[
                static_cast<std::size_t>(pose)];

        if (reduced_base < 0) {
            continue;
        }

        Xf.segment<3>(3 * pose) =
            q.segment<3>(reduced_base);
    }

    return Xf;
}

namespace {

template <int D>
using ReducedRowMatrix = Eigen::Matrix<double, Eigen::Dynamic, D, Eigen::RowMajor>;

template <int D>
inline void solveLowerScalarRowMajorD(
    const SparserSE3SparseMatrix& L,
    ReducedRowMatrix<D>& X) {
    const int n = static_cast<int>(L.cols());
    double* x_ptr = X.data();
    for (int j = 0; j < n; ++j) {
        double* xj = x_ptr + D * j;
        SparserSE3SparseMatrix::InnerIterator it(L, j);
        double diag = 0.0;
        if (it && it.row() == j) {
            diag = it.value();
            ++it;
        } else {
            for (SparserSE3SparseMatrix::InnerIterator scan(L, j); scan; ++scan) {
                if (scan.row() == j) {
                    diag = scan.value();
                    break;
                }
            }
        }
        const double inv_diag = 1.0 / diag;
        for (int d = 0; d < D; ++d) {
            xj[d] *= inv_diag;
        }
        for (; it; ++it) {
            const int i = it.row();
            if (i == j) continue;
            const double v = it.value();
            double* xi = x_ptr + D * i;
            for (int d = 0; d < D; ++d) {
                xi[d] -= v * xj[d];
            }
        }
    }
}

template <int D>
inline void solveUpperScalarRowMajorD(
    const SparserSE3SparseMatrix& L,
    ReducedRowMatrix<D>& X) {
    const int n = static_cast<int>(L.cols());
    double* x_ptr = X.data();
    for (int j = n - 1; j >= 0; --j) {
        double* xj = x_ptr + D * j;
        double s[D];
        for (int d = 0; d < D; ++d) {
            s[d] = xj[d];
        }
        double diag = 0.0;
        SparserSE3SparseMatrix::InnerIterator it(L, j);
        if (it && it.row() == j) {
            diag = it.value();
            ++it;
        }
        for (; it; ++it) {
            const int i = it.row();
            const double v = it.value();
            if (i == j) {
                diag = v;
            } else {
                const double* xi = x_ptr + D * i;
                for (int d = 0; d < D; ++d) {
                    s[d] -= v * xi[d];
                }
            }
        }
        const double inv_diag = 1.0 / diag;
        for (int d = 0; d < D; ++d) {
            xj[d] = s[d] * inv_diag;
        }
    }
}

template <int D>
Eigen::VectorXd applyNormalOperatorRowGroupedImpl(
    const SparserSE3ReducedProblem& problem,
    const Eigen::VectorXd& v) {
    const int n = problem.translation.num_poses;
    const int n3 = 3 * n;
    const int nfree = problem.translation.num_free_translation_poses;

    Eigen::Map<const ReducedRowMatrix<D>> V_mat(v.data(), n3, D);

    auto* prof = getActiveSparserSE3ProfileStats();
    using Clock = std::chrono::steady_clock;

    const auto t0 = Clock::now();
    Eigen::VectorXd out(n3 * D);  // V1.5: write in place, no extra 3N*D copy
    Eigen::Map<ReducedRowMatrix<D>> out_mat(out.data(), n3, D);
    out_mat.noalias() = problem.Qc_bar * V_mat;
    const auto t1 = Clock::now();

    if (nfree > 0) {
        const ReducedRowMatrix<D> rhs = problem.B_bar.transpose() * V_mat;
        const auto t2 = Clock::now();

        ReducedRowMatrix<D> work = problem.translation.permutationP * rhs;
        solveLowerScalarRowMajorD<D>(problem.translation.L_scalar, work);
        solveUpperScalarRowMajorD<D>(problem.translation.L_scalar, work);
        const ReducedRowMatrix<D> z = problem.translation.permutationP.transpose() * work;
        const auto t3 = Clock::now();

        out_mat.noalias() -= problem.B_bar * z;
        const auto t4 = Clock::now();

        if (prof) {
            ++prof->qcv_calls;
            prof->qcv_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
            ++prof->btv_calls;
            prof->btv_us += std::chrono::duration<double, std::micro>(t2 - t1).count();
            ++prof->trans_solve_calls;
            prof->trans_solve_us += std::chrono::duration<double, std::micro>(t3 - t2).count();
            ++prof->bz_calls;
            prof->bz_us += std::chrono::duration<double, std::micro>(t4 - t3).count();
        }
    }

    return out;
}

}  // namespace

Eigen::VectorXd applySparserSE3ReducedNormalOperatorRowGroupedRankD(
    const SparserSE3ReducedProblem& problem,
    const Eigen::VectorXd& v,
    int stiefel_rank) {
    validateReducedProblem(problem);
    if (stiefel_rank < 3 || stiefel_rank > 5) {
        throw std::invalid_argument(
            "SE3 reduced normal operator RankD: stiefel_rank must be 3, 4, or 5.");
    }
    const Eigen::Index expected =
        3 * static_cast<Eigen::Index>(stiefel_rank) * problem.translation.num_poses;
    if (v.size() != expected || !v.allFinite()) {
        throw std::invalid_argument(
            "SE3 reduced normal operator RankD: invalid input vector.");
    }
    if (stiefel_rank == 3) {
        return applyNormalOperatorRowGroupedImpl<3>(problem, v);
    } else if (stiefel_rank == 4) {
        return applyNormalOperatorRowGroupedImpl<4>(problem, v);
    }
    return applyNormalOperatorRowGroupedImpl<5>(problem, v);
}

double evaluateSparserSE3ReducedSquaredCostRankD(
    const SparserSE3ReducedProblem& problem,
    const Eigen::VectorXd& Xc,
    int stiefel_rank) {
    const Eigen::VectorXd qsx =
        applySparserSE3ReducedNormalOperatorRowGroupedRankD(problem, Xc, stiefel_rank);
    const double cost = Xc.dot(qsx);
    if (!std::isfinite(cost)) {
        throw std::runtime_error("SE3 reduced cost RankD: non-finite objective.");
    }
    return cost;
}

Eigen::VectorXd evaluateSparserSE3ReducedGradientRankD(
    const SparserSE3ReducedProblem& problem,
    const Eigen::VectorXd& Xc,
    int stiefel_rank) {
    return 2.0 * applySparserSE3ReducedNormalOperatorRowGroupedRankD(
                     problem, Xc, stiefel_rank);
}

Eigen::VectorXd applySparserSE3ReducedHessianRowGroupedRankD(
    const SparserSE3ReducedProblem& problem,
    const Eigen::VectorXd& v,
    int stiefel_rank) {
    return 2.0 * applySparserSE3ReducedNormalOperatorRowGroupedRankD(
                     problem, v, stiefel_rank);
}

}  // namespace cora_symforce
