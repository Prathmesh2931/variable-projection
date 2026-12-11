#include "PrototypeGlue.h"

#include "cora_symforce/sparser_varpro_se3_coefficients.hpp"
#include "cora_symforce/sparser_varpro_se3_graph.hpp"
#include "cora_symforce/sparser_varpro_se3_preconditioner.hpp"
#include "cora_symforce/sparser_varpro_se3_reduced.hpp"
#include "cora_symforce/sparser_varpro_se3_state.hpp"
#include "cora_symforce/sparser_varpro_se3_translation.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace VarPro::accel::glue
{
  bool isWired() { return true; }

  std::shared_ptr<const cora_symforce::SparserSE3ReducedProblem>
  buildReducedProblem(const SE3Input &input)
  {
    std::vector<cora_symforce::Pose3State> poses(
        static_cast<std::size_t>(input.num_poses));

    std::vector<cora_symforce::RelativePoseMeasurement3> measurements;
    measurements.reserve(input.edges.size());
    for (const auto &e : input.edges)
    {
      cora_symforce::RelativePoseMeasurement3 m;
      m.i = static_cast<std::size_t>(e.i);
      m.j = static_cast<std::size_t>(e.j);
      m.R = e.R;
      m.t = e.t;
      m.kappa = e.kappa;
      m.tau = e.tau;
      measurements.push_back(m);
    }

    const auto assembly =
        cora_symforce::assembleSparserSE3Graph(poses, measurements);
    const auto translation =
        cora_symforce::factorizeSparserSE3Translations(assembly, measurements);
    return std::make_shared<cora_symforce::SparserSE3ReducedProblem>(
        cora_symforce::buildSparserSE3ReducedProblem(assembly, translation));
  }

  std::shared_ptr<const cora_symforce::SparserSE3RowGroupedCholeskyPreconditioner>
  buildRowGroupedPreconditioner(const cora_symforce::SparserSE3ReducedProblem &problem,
                                int /*rank*/, PreconditionerInfo *info)
  {
    const auto t0 = std::chrono::steady_clock::now();
    auto precon = std::make_shared<cora_symforce::SparserSE3RowGroupedCholeskyPreconditioner>(
        cora_symforce::buildSparserSE3RowGroupedCholeskyPreconditioner(
            problem,
            [&]() { const char* e = std::getenv("ACCEL_VARPRO_MAX_COND"); return (e && std::atof(e) > 0.0) ? std::atof(e) : 1e6; }(),
            cora_symforce::SparserSE3PreconditionerBackendMode::Auto,
            static_cast<long long>(VarPro::accel::accelEnvDouble("ACCEL_VARPRO_CHOLMOD_LNZ", 50000000.0)),
            1e-3));
    if (info)
    {
      info->setup_ms = std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - t0)
                           .count();
      info->backend = precon->uses_cholmod ? "cholmod_supernodal"
                    : precon->uses_ic0     ? "ic0"
                                           : "eigen_simplicial";
    }
    return precon;
  }

  Eigen::VectorXd packStiefel(const Eigen::MatrixXd &Y, int num_poses, int rank)
  {
    if (Y.rows() != 3 * num_poses || Y.cols() != rank)
    {
      throw std::invalid_argument("packStiefel: shape mismatch");
    }
    Eigen::VectorXd y(3 * num_poses * rank);
    Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
        y_row_major(y.data(), 3 * num_poses, rank);
    y_row_major = Y;
    return y;
  }

  Eigen::MatrixXd unpackStiefel(const Eigen::VectorXd &y, int num_poses, int rank)
  {
    if (y.size() != 3 * num_poses * rank)
    {
      throw std::invalid_argument("unpackStiefel: size mismatch");
    }
    Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
        y_row_major(y.data(), 3 * num_poses, rank);
    return Eigen::MatrixXd(y_row_major);
  }

  Eigen::MatrixXd recoverTranslations(const cora_symforce::SparserSE3ReducedProblem &problem,
                                      const Eigen::VectorXd &y, int rank)
  {
    const auto &tr = problem.translation;
    const int n = tr.num_poses;
    const int n_free = tr.num_free_translation_poses;

    Eigen::MatrixXd T = Eigen::MatrixXd::Zero(n, rank);
    if (n_free == 0)
    {
      return T;
    }

    const Eigen::MatrixXd Y = unpackStiefel(y, n, rank);
    const Eigen::MatrixXd rhs_all = problem.B_bar.transpose() * Y;

    for (int col_start = 0; col_start < rank; col_start += 3)
    {
      const int batch = std::min(3, rank - col_start);
      Eigen::VectorXd rhs_3 = Eigen::VectorXd::Zero(3 * n_free);
      for (int f = 0; f < n_free; ++f)
      {
        for (int b = 0; b < batch; ++b)
        {
          rhs_3[3 * f + b] = rhs_all(f, col_start + b);
        }
      }

      const Eigen::VectorXd q_3 =
          -cora_symforce::solveSparserSE3TranslationMetric(tr, rhs_3);

      for (int pose = 0; pose < n; ++pose)
      {
        const int reduced_base =
            tr.reduced_col_by_pose[static_cast<std::size_t>(pose)];
        if (reduced_base < 0)
        {
          continue;
        }
        for (int b = 0; b < batch; ++b)
        {
          T(pose, col_start + b) = q_3[reduced_base + b];
        }
      }
    }

    return T;
  }

} // namespace VarPro::accel::glue
