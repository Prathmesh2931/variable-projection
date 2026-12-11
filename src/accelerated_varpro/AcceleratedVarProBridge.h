/**
 * @file AcceleratedVarProBridge.h
 * @brief Library-neutral boundary between VarPro::Problem and the vendored
 * cora_symforce SPARSER-VarPro SE(3) solver. Nothing in here depends on
 * VarPro types, and nothing in AcceleratedVarPro.cpp depends on cora_symforce.
 */
#pragma once

#include <Eigen/Core>

#include <string>
#include <vector>

namespace VarPro::accel
{

  /** One relative-pose measurement  (R_ij, t_ij)  between pose i and pose j,
   * with the convention  R_j ~= R_i R_ij,  t_j ~= t_i + R_i t_ij  and the
   * prototype's isotropic precisions (objective kappa||.||^2 + tau||.||^2). */
  struct SE3Edge
  {
    int i = 0;
    int j = 0;
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t = Eigen::Vector3d::Zero();
    double kappa = 1.0;
    double tau = 1.0;
  };

  struct SE3Input
  {
    int num_poses = 0;
    int rank = 3; // Stiefel rank p (prototype supports 3, 4, 5)
    std::vector<SE3Edge> edges;
    /** 3N x p initial iterate; rows 3i..3i+2 are Y_i (3 x p, Y_i Y_i^T = I),
     * i.e. R_i^T when p = 3. Gauge-fixed so that Y_0 = [I_3, 0]. */
    Eigen::MatrixXd Y0;
  };

  struct BridgeOptions
  {
    double gradient_tolerance = 1e-6;
    int max_iterations = 500;
    bool run_certificate = true;
    int certificate_block_size = 4;
    bool recover_translations = true;
    bool verbose = false;
  };

  struct BridgeOutput
  {
    Eigen::MatrixXd Y; // 3N x p, same layout as SE3Input::Y0
    Eigen::MatrixXd T; // N x p translations (t_0 = 0); empty if not recovered

    std::string backend;
    std::string rtr_status;
    double setup_ms = 0.0, rtr_ms = 0.0, certificate_ms = 0.0, recovery_ms = 0.0;
    int iterations = 0, total_ptcg_iterations = 0;
    bool converged = false;
    double final_cost = 0.0, gradient_norm = 0.0;
    double preconditioner_regularization = 0.0, preconditioner_condition_bound = 0.0;
    double final_radius = 0.0;
    int accepted_steps = 0, rejected_steps = 0, negative_curvature_steps = 0;
    std::vector<double> cost_history, gradient_norm_history, iteration_elapsed_ms;

    bool certificate_ran = false;
    double lambda_min = 0.0, relative_lambda_min = 0.0, relative_rounding_gap = 0.0;
    int numerical_rank = 0, lobpcg_iterations = 0;
    bool certified_sdp_optimal = false, certified_so3_optimal = false;
  };

  /** Runs reduce -> factor -> RTR -> certificate -> translation recovery. */
  BridgeOutput runAcceleratedSE3(const SE3Input &input, const BridgeOptions &options);

  /** getenv + atof with a fallback; shared with PrototypeGlue.cpp so the
   * preconditioner it builds and the RTR options read the same knobs. */
  double accelEnvDouble(const char *name, double fallback);

  /** False while PrototypeGlue.cpp is the unwired stub. */
  bool prototypeGlueWired();

} // namespace VarPro::accel
