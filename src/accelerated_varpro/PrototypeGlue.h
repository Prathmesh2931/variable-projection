/**
 * @file PrototypeGlue.h
 * @brief The four calls into the vendored prototype whose exact APIs live in
 * headers that were not available when this adapter was written
 * (sparser_varpro_se3_{graph,reduced,translation,preconditioner,manifold}.hpp).
 *
 * Everything else in the adapter uses only APIs visible in
 * sparser_varpro_se3_rtr.hpp and sparser_varpro_se3_certificate.hpp.
 * PrototypeGlue.cpp implements these four functions; replace that one file
 * to finish the wiring.
 */
#pragma once

#include "AcceleratedVarProBridge.h"

#include "cora_symforce/sparser_varpro_se3_certificate.hpp"
#include "cora_symforce/sparser_varpro_se3_preconditioner.hpp"
#include "cora_symforce/sparser_varpro_se3_reduced.hpp"
#include "cora_symforce/sparser_varpro_se3_rtr.hpp"

#include <Eigen/Core>

#include <memory>
#include <string>

namespace VarPro::accel::glue
{

  /** True once this glue is wired to the real prototype builders. */
  bool isWired();

  /** (G1) Build the reduced problem (L_t Cholesky with t_0 = 0, Q_red pieces)
   * from the edge list. */
  std::shared_ptr<const cora_symforce::SparserSE3ReducedProblem>
  buildReducedProblem(const SE3Input &input);

  struct PreconditionerInfo
  {
    double setup_ms = 0.0;
    std::string backend; // e.g. "eigen_simplicial" / "cholmod_supernodal"
  };

  /** (G2) Factor the 4N x 4N Kronecker preconditioner M_bar_mu once
   * (Auto backend: CHOLMOD AMD symbolic probe -> METIS supernodal if
   * lnz >= 5e6). The same object is reused by RTR and by the certificate. */
  std::shared_ptr<const cora_symforce::SparserSE3RowGroupedCholeskyPreconditioner>
  buildRowGroupedPreconditioner(const cora_symforce::SparserSE3ReducedProblem &problem,
                                int rank, PreconditionerInfo *info);

  /** (G3) Convert between the 3N x p block-row matrix (rows 3i..3i+2 = Y_i)
   * and the prototype's flattened VectorXd Stiefel layout. */
  Eigen::VectorXd packStiefel(const Eigen::MatrixXd &Y, int num_poses, int rank);
  Eigen::MatrixXd unpackStiefel(const Eigen::VectorXd &y, int num_poses, int rank);

  /** (G4) t* = -L_t^{-1} B^T vec(Y) with t_0 = 0; returns N x p. */
  Eigen::MatrixXd recoverTranslations(const cora_symforce::SparserSE3ReducedProblem &problem,
                                      const Eigen::VectorXd &y, int rank);

} // namespace VarPro::accel::glue
