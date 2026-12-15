/**
 * @file VARPRO_problem.cpp
 * @author
 * @brief
 * @version 0.1
 * @date 2023-10-23
 *
 * @copyright Copyright (c) 2023
 *
 */

#include <VarPro/Problem.h>
#include <VarPro/Utils.h>
#include <Optimization/LinearAlgebra/LOBPCG.h>
#include <Eigen/Eigenvalues> // lean-tnt (leanRetract)
#include <Eigen/SVD>

#include <algorithm>
#include <chrono>
#include <iostream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace VarPro
{
  void Problem::addPoseVariable(const Symbol &pose_id)
  {
    if (pose_symbol_idxs_.find(pose_id) != pose_symbol_idxs_.end())
    {
      throw std::invalid_argument("Pose variable already exists");
    }
    pose_symbol_idxs_.insert(std::make_pair(pose_id, pose_symbol_idxs_.size()));
    problem_data_up_to_date_ = false;
    if (manifolds_.use_scaled_stiefel_)
    {
      manifolds_.scaled_stiefel_prod_manifold_.addNewFrame();
    }
    else
    {
      manifolds_.stiefel_prod_manifold_.addNewFrame();
    }
  }

  void Problem::addLandmarkVariable(const Symbol &landmark_id)
  {
    if (landmark_symbol_idxs_.find(landmark_id) != landmark_symbol_idxs_.end())
    {
      throw std::invalid_argument("Landmark variable already exists");
    }
    landmark_symbol_idxs_.insert(
        std::make_pair(landmark_id, landmark_symbol_idxs_.size()));
  }

  void Problem::addRangeMeasurement(const RangeMeasurement &range_measurement)
  {
    if (std::find(range_measurements_.begin(), range_measurements_.end(),
                  range_measurement) != range_measurements_.end())
    {
      std::cout << "Found duplicate measure: "
                << range_measurement.first_id.string() << " -> "
                << range_measurement.second_id.string() << std::endl;
      throw std::invalid_argument("Range measurement already exists");
    }
    range_measurements_.push_back(range_measurement);
    problem_data_up_to_date_ = false;
    manifolds_.oblique_manifold_.addNewSphere();
  }

  void Problem::addRelativePoseMeasurement(
      const RelativePoseMeasurement &rel_pose_measure)
  {
    // Parallel edges allowed; triplet assembly sums them.
    rel_pose_pose_measurements_.push_back(rel_pose_measure);
    problem_data_up_to_date_ = false;
  }

  void Problem::addRelativePoseLandmarkMeasurement(
      const RelativePoseLandmarkMeasurement &rel_pose_landmark_measure)
  {
    // 1) Compute bucket key from endpoints
    const std::uint64_t key = rplm_pair_key(rel_pose_landmark_measure.first_id,
                                            rel_pose_landmark_measure.second_id);

    // 2) Look up (or create) the small bucket for this pair
    auto &bucket = rplm_buckets_[key];

    // 3) Compare ONLY against prior entries with the same endpoints (very small k)
    for (size_t idx : bucket)
    {
      // Uses your existing operator== on RelativePoseLandmarkMeasurement
      if (rel_pose_landmark_measurements_[idx] == rel_pose_landmark_measure)
      {
        // Keep the same behavior (reject exact duplicate)
        throw std::invalid_argument("Relative pose landmark measurement already exists");
      }
    }

    // 4) Append and record index into the bucket
    rel_pose_landmark_measurements_.push_back(rel_pose_landmark_measure);
    bucket.push_back(rel_pose_landmark_measurements_.size() - 1);

    // 5) Mark dirty once per insert (unchanged)
    problem_data_up_to_date_ = false;
  }

  void Problem::reserveRelativePoseLandmarkMeasurements(size_t n)
  {
    rel_pose_landmark_measurements_.reserve(rel_pose_landmark_measurements_.size() + n);
    // Reserve buckets too; heuristic: assume ~1 measurement per pair initially.
    rplm_buckets_.reserve(rplm_buckets_.size() + n);
  }

  void Problem::addOriginPose()
  {
    std::cout << "WARNING - using symbol " << origin_symbol_.string()
              << " to make an 'origin'. Could cause name "
                 "collision."
              << std::endl;
    addPoseVariable(origin_symbol_.key());
  }

  void Problem::addPosePrior(const PosePrior &pose_prior)
  {
    if (std::find(pose_priors_.begin(), pose_priors_.end(), pose_prior) !=
        pose_priors_.end())
    {
      throw std::invalid_argument("Pose prior already exists");
    }
    pose_priors_.push_back(pose_prior);
    problem_data_up_to_date_ = false;

    if (!has_priors_)
    {
      has_priors_ = true;
      addOriginPose();
    }
  }

  void Problem::addLandmarkPrior(const LandmarkPrior &landmark_prior)
  {
    if (std::find(landmark_priors_.begin(), landmark_priors_.end(),
                  landmark_prior) != landmark_priors_.end())
    {
      throw std::invalid_argument("Landmark prior already exists");
    }
    landmark_priors_.push_back(landmark_prior);
    problem_data_up_to_date_ = false;
    if (!has_priors_)
    {
      has_priors_ = true;
      addOriginPose();
    }
  }

  void Problem::fillRangeSubmatrices()
  {
    // need to account for the fact that the indices will be offset by the
    // dimension of the rotation and the range variables that precede the
    // translations
    auto translation_offset = rotAndRangeMatrixSize();
    auto num_range_measurements = numRangeMeasurements();
    auto num_translations = numTranslationalStates();
    // initialize the submatrices to the correct sizes
    data_submatrices_.range_incidence_matrix =
        SparseMatrix(num_range_measurements, num_translations);
    data_submatrices_.range_dist_matrix =
        SparseMatrix(num_range_measurements, num_range_measurements);
    data_submatrices_.range_precision_matrix =
        SparseMatrix(num_range_measurements, num_range_measurements);

    // for diagonal matrices, get the diagonal vector and set the values
    for (int measure_idx = 0; measure_idx < range_measurements_.size();
         measure_idx++)
    {
      RangeMeasurement measure = range_measurements_[measure_idx];

      // update the diagonal matrices
      data_submatrices_.range_dist_matrix.insert(measure_idx, measure_idx) =
          measure.r;
      data_submatrices_.range_precision_matrix.insert(measure_idx, measure_idx) =
          measure.getPrecision();

      // update the incidence matrix
      auto id1 = getTranslationIdx(measure.first_id) - translation_offset;
      auto id2 = getTranslationIdx(measure.second_id) - translation_offset;
      data_submatrices_.range_incidence_matrix.insert(measure_idx, id1) = -1.0;
      data_submatrices_.range_incidence_matrix.insert(measure_idx, id2) = 1.0;
    }
  }

  void Problem::fillRelPoseSubmatrices()
  {
    fillRotConnLaplacian();
    auto num_pose_pose_measurements = numPosePoseMeasurements();
    data_submatrices_.rel_pose_rotation_precision_matrix =
        SparseMatrix(num_pose_pose_measurements, num_pose_pose_measurements);

    auto num_pose_landmark_measurements = numPoseLandmarkMeasurements();
    auto num_translations = numTranslationalStates();
    auto num_pose_measurements =
        num_pose_pose_measurements + num_pose_landmark_measurements;

    // priors will be implemented as measurements from the origin pose
    auto num_pose_priors = numPosePriors();
    auto num_landmark_priors = numLandmarkPriors();
    num_pose_measurements += num_pose_priors + num_landmark_priors;

    // if there are priors (landmark or pose), throw an error because we don't
    // support them yet
    if (pose_priors_.size() > 0 || landmark_priors_.size() > 0)
    {
      // throw std::runtime_error("Priors are not yet supported");
    }

    // need to account for the fact that the indices will be offset by the
    // dimension of the rotation and the range variables that precede the
    // translations
    auto translation_offset = rotAndRangeMatrixSize();

    // initialize the submatrices to the correct sizes
    data_submatrices_.rel_pose_incidence_matrix =
        SparseMatrix(num_pose_measurements, num_translations);
    data_submatrices_.rel_pose_translation_data_matrix =
        SparseMatrix(num_pose_measurements, numPosesDim());
    data_submatrices_.rel_pose_translation_precision_matrix =
        SparseMatrix(num_pose_measurements, num_pose_measurements);

    int measures_added = 0;

    // pose-pose measures
    for (int measure_idx = 0; measure_idx < num_pose_pose_measurements;
         measure_idx++)
    {
      RelativePoseMeasurement rpm = rel_pose_pose_measurements_[measure_idx];

      // fill in precision matrices
      data_submatrices_.rel_pose_translation_precision_matrix.insert(
          measure_idx, measure_idx) = rpm.getTransPrecision();
      data_submatrices_.rel_pose_rotation_precision_matrix.insert(
          measure_idx, measure_idx) = rpm.getRotPrecision();

      // fill in incidence matrix
      Index id1 = getTranslationIdx(rpm.first_id) - translation_offset;
      Index id2 = getTranslationIdx(rpm.second_id) - translation_offset;
      data_submatrices_.rel_pose_incidence_matrix.insert(measure_idx, id1) = -1.0;
      data_submatrices_.rel_pose_incidence_matrix.insert(measure_idx, id2) = 1.0;

      // fill in translation data matrix where the id1-th (1 x dim_) block is
      // -rpm.t and all other blocks are 0
      for (int k = 0; k < dim_; k++)
      {
        data_submatrices_.rel_pose_translation_data_matrix.insert(
            measure_idx, id1 * dim_ + k) = -rpm.t(k);
      }
    }
    measures_added += num_pose_pose_measurements;

    // pose priors
    for (int measure_idx = measures_added;
         measure_idx < measures_added + num_pose_priors; measure_idx++)
    {
      PosePrior pp = pose_priors_[measure_idx - measures_added];

      // fill in precision matrices
      data_submatrices_.rel_pose_translation_precision_matrix.insert(
          measure_idx, measure_idx) = pp.getTransPrecision();
      data_submatrices_.rel_pose_rotation_precision_matrix.insert(
          measure_idx, measure_idx) = pp.getRotPrecision();

      // fill in incidence matrix
      Index id1 = getTranslationIdx(origin_symbol_) - translation_offset;
      Index id2 = getTranslationIdx(pp.id) - translation_offset;
      data_submatrices_.rel_pose_incidence_matrix.insert(measure_idx, id1) = -1.0;
      data_submatrices_.rel_pose_incidence_matrix.insert(measure_idx, id2) = 1.0;

      // fill in translation data matrix where the id1-th (1 x dim_) block is
      // -pp.t and all other blocks are 0
      for (int k = 0; k < dim_; k++)
      {
        data_submatrices_.rel_pose_translation_data_matrix.insert(
            measure_idx, id1 * dim_ + k) = -pp.t(k);
      }
    }
    measures_added += num_pose_priors;

    // pose-landmark measures
    for (int measure_idx = measures_added;
         measure_idx < measures_added + num_pose_landmark_measurements;
         measure_idx++)
    {
      RelativePoseLandmarkMeasurement rplm =
          rel_pose_landmark_measurements_[measure_idx - measures_added];

      // fill in precision matrices
      data_submatrices_.rel_pose_translation_precision_matrix.insert(
          measure_idx, measure_idx) = rplm.getTransPrecision();

      // fill in incidence matrix
      Index id1 = getTranslationIdx(rplm.first_id) - translation_offset;
      Index id2 = getTranslationIdx(rplm.second_id) - translation_offset;
      data_submatrices_.rel_pose_incidence_matrix.insert(measure_idx, id1) = -1.0;
      data_submatrices_.rel_pose_incidence_matrix.insert(measure_idx, id2) = 1.0;

      // For ScaledStiefel, unit-normalise the bearing so that s_i absorbs
      // only depth (not bearing magnitude). Raw bearings are used for
      // standard Stiefel where depth is already encoded in the vector norm.
      Vector t_used = rplm.t;
      if (manifolds_.use_scaled_stiefel_)
      {
        double n = t_used.norm();
        if (n > 1e-10)
          t_used /= n;
      }

      // fill in translation data matrix where the id1-th (1 x dim_) block is
      // -t_used and all other blocks are 0
      for (int k = 0; k < dim_; k++)
      {
        data_submatrices_.rel_pose_translation_data_matrix.insert(
            measure_idx, id1 * dim_ + k) = -t_used(k);
      }
    }
    measures_added += num_pose_landmark_measurements;

    // landmark priors
    for (int measure_idx = measures_added;
         measure_idx < measures_added + num_landmark_priors; measure_idx++)
    {
      LandmarkPrior lp = landmark_priors_[measure_idx - measures_added];

      // fill in precision matrices
      data_submatrices_.rel_pose_translation_precision_matrix.insert(
          measure_idx, measure_idx) = lp.getTransPrecision();

      // fill in incidence matrix
      Index id1 = getTranslationIdx(origin_symbol_) - translation_offset;
      Index id2 = getTranslationIdx(lp.id) - translation_offset;
      data_submatrices_.rel_pose_incidence_matrix.insert(measure_idx, id1) = -1.0;
      data_submatrices_.rel_pose_incidence_matrix.insert(measure_idx, id2) = 1.0;

      // fill in translation data matrix where the id1-th (1 x dim_) block is
      // -lp.t and all other blocks are 0
      for (int k = 0; k < dim_; k++)
      {
        data_submatrices_.rel_pose_translation_data_matrix.insert(
            measure_idx, id1 * dim_ + k) = -lp.p(k);
      }
    }
    measures_added += num_landmark_priors;
  }

  void Problem::fillRotConnLaplacian()
  {
    auto d{dim_};

    // Each measurement contributes 2*d elements along the diagonal of the
    // connection Laplacian, and 2*d^2 elements on a pair of symmetric
    // off-diagonal blocks

    size_t measurement_stride = 2 * (d + d * d);

    std::vector<Eigen::Triplet<Scalar>> triplets;
    auto num_pose_pose_measures = numPosePoseMeasurements();
    auto num_pose_priors = numPosePriors();
    auto num_measurements = num_pose_pose_measures + num_pose_priors;

    triplets.reserve(measurement_stride * num_measurements);

    size_t i, j;
    for (const RelativePoseMeasurement &measurement :
         rel_pose_pose_measurements_)
    {
      i = getRotationIdx(measurement.first_id);
      j = getRotationIdx(measurement.second_id);

      // Elements of ith block-diagonal
      for (size_t k = 0; k < d; k++)
        triplets.emplace_back(d * i + k, d * i + k,
                              measurement.getRotPrecision());

      // Elements of jth block-diagonal
      for (size_t k = 0; k < d; k++)
        triplets.emplace_back(d * j + k, d * j + k,
                              measurement.getRotPrecision());

      // Elements of ij block
      for (Index r = 0; r < d; r++)
        for (Index c = 0; c < d; c++)
          triplets.emplace_back(i * d + r, j * d + c,
                                -measurement.getRotPrecision() *
                                    measurement.R(r, c));

      // Elements of ji block
      for (Index r = 0; r < d; r++)
        for (Index c = 0; c < d; c++)
          triplets.emplace_back(j * d + r, i * d + c,
                                -measurement.getRotPrecision() *
                                    measurement.R(c, r));
    }

    // pose priors
    for (const PosePrior &prior : pose_priors_)
    {
      i = getRotationIdx(origin_symbol_);
      j = getRotationIdx(prior.id);

      // Elements of ith block-diagonal
      for (size_t k = 0; k < d; k++)
      {
        triplets.emplace_back(d * i + k, d * i + k, prior.getRotPrecision());
      }

      // Elements of jth block-diagonal
      for (size_t k = 0; k < d; k++)
      {
        triplets.emplace_back(d * j + k, d * j + k, prior.getRotPrecision());
      }

      // Elements of ij block
      for (Index r = 0; r < d; r++)
        for (Index c = 0; c < d; c++)
          triplets.emplace_back(i * d + r, j * d + c,
                                -prior.getRotPrecision() * prior.R(r, c));

      // Elements of ji block
      for (Index r = 0; r < d; r++)
        for (Index c = 0; c < d; c++)
          triplets.emplace_back(j * d + r, i * d + c,
                                -prior.getRotPrecision() * prior.R(c, r));
    }

    // Construct and return a sparse matrix from these triplets
    data_submatrices_.rotation_conn_laplacian =
        SparseMatrix(numPosesDim(), numPosesDim());
    data_submatrices_.rotation_conn_laplacian.setFromTriplets(triplets.begin(),
                                                              triplets.end());
  }

  template <typename... Matrices>
  DiagonalMatrix diagMatrixMult(const DiagonalMatrix &first,
                                const Matrices &...matrices)
  {
    // Check dimensions
    const auto numRows = first.rows();
    auto checkDimensions = [numRows](const DiagonalMatrix &mat)
    {
      assert(mat.rows() == numRows);
    };
    (checkDimensions(matrices), ...);

    DiagonalMatrix result = first; // Start with the first matrix
    auto multiplyIntoResult = [&result](const DiagonalMatrix &mat)
    {
      for (int i = 0; i < result.rows(); i++)
      {
        result.diagonal()(i) *= mat.diagonal()(i);
      }
    };
    (multiplyIntoResult(matrices), ...);

    return result;
  }

  void Problem::printProblem() const
  {
    // print out all of the pose variables
    if (numPoses() > 0)
    {
      std::cout << "Pose variables:" << std::endl;
      for (const auto &[pose_sym, pose_idx] : pose_symbol_idxs_)
      {
        std::cout << pose_sym.string() << " -> " << pose_idx << std::endl;
      }
      std::cout << std::endl;
    }
    else
    {
      std::cout << "No pose variables" << std::endl;
    }

    // print out all of the landmark variables
    if (numLandmarks() > 0)
    {
      std::cout << "\nLandmark variables:" << std::endl;
      for (const auto &[landmark_sym, landmark_idx] : landmark_symbol_idxs_)
      {
        std::cout << landmark_sym.string() << " -> " << landmark_idx << std::endl;
      }
      std::cout << std::endl;
    }
    else
    {
      std::cout << "No landmark variables" << std::endl;
    }

    // print out all of the range measurements
    if (numRangeMeasurements() > 0)
    {
      std::cout << "\nRange measurements:" << std::endl;
      for (const auto &range_measurement : range_measurements_)
      {
        std::cout << range_measurement.first_id.string() << " -> "
                  << range_measurement.second_id.string() << " "
                  << range_measurement.r << " " << range_measurement.cov
                  << std::endl;
      }
      std::cout << std::endl;
    }
    else
    {
      std::cout << "No range measurements" << std::endl;
    }

    // print out all of the relative pose measurements
    if (numPosePoseMeasurements() > 0)
    {
      std::cout << "\nRelative pose measurements:" << std::endl;
      for (auto rel_pose_measurement : rel_pose_pose_measurements_)
      {
        std::cout << rel_pose_measurement.first_id.string() << " -> "
                  << rel_pose_measurement.second_id.string() << std::endl;
        std::cout << "Rot:\n"
                  << rel_pose_measurement.R << std::endl;
        std::cout << "Trans: " << rel_pose_measurement.t.transpose() << std::endl;
        std::cout << "Cov:\n"
                  << rel_pose_measurement.cov << std::endl;
      }
      std::cout << std::endl;
    }
    else
    {
      std::cout << "No relative pose measurements" << std::endl;
    }

    // print out all of the relative pose landmark measurements
    if (numPoseLandmarkMeasurements() > 0)
    {
      std::cout << "\nRelative pose landmark measurements:" << std::endl;
      for (auto rplm : rel_pose_landmark_measurements_)
      {
        std::cout << rplm.first_id.string() << " -> " << rplm.second_id.string()
                  << std::endl;
        std::cout << "Trans: " << rplm.t.transpose() << std::endl;
        std::cout << "Cov:\n"
                  << rplm.cov << std::endl;
      }
    }
    else
    {
      std::cout << "No relative pose landmark measurements" << std::endl;
    }

    // print out all of the pose priors
    if (!pose_priors_.empty())
    {
      std::cout << "\nPose priors:" << std::endl;
      for (const auto &pose_prior : pose_priors_)
      {
        std::cout << pose_prior.id.string() << std::endl;
        std::cout << pose_prior.R << std::endl;
        std::cout << pose_prior.t << std::endl;
        std::cout << pose_prior.cov << std::endl;
      }
      std::cout << std::endl;
    }
    else
    {
      std::cout << "No pose priors" << std::endl;
    }

    // print out all of the landmark priors
    if (!landmark_priors_.empty())
    {
      std::cout << "\nLandmark priors:" << std::endl;
      for (const auto &landmark_prior : landmark_priors_)
      {
        std::cout << landmark_prior.id.string() << std::endl;
        std::cout << landmark_prior.p << std::endl;
        std::cout << landmark_prior.cov << std::endl;
        std::cout << std::endl;
      }
    }
    else
    {
      std::cout << "No landmark priors" << std::endl;
    }
  }

  SparseMatrix Problem::getDataMatrix()
  {
    if (data_matrix_.nonZeros() == 0 || !problem_data_up_to_date_)
    {
      updateProblemData();
    }
    return data_matrix_;
  }

  void Problem::updateProblemData()
  {
    // update the relevant submatrices
    fillRangeSubmatrices();
    fillRelPoseSubmatrices();
    fillDataMatrix();
    updatePreconditioner();
    {
      auto t0 = std::chrono::high_resolution_clock::now();
      fillImplicitFormulationMatrices();
      auto t1 = std::chrono::high_resolution_clock::now();
      implicit_precompute_time_s_ =
          std::chrono::duration<double>(t1 - t0).count();
    }
    problem_data_up_to_date_ = true;

    // Any previously-formed dense Schur complement is now stale (the weights,
    // and hence Qmain_/TransOffDiagRed_/LtransCholRed_, may have changed --
    // this is exactly what happens on every IRLS outer iteration). Rebuild it
    // if and only if the Dense formulation is currently selected.
    dense_schur_up_to_date_ = false;
    if (formulation_ == Formulation::Dense && host_dense_schur_enabled_)
    {
      fillDenseSchurMatrix();
    }
    else
    {
      Qsc_dense_.resize(0, 0);
      dense_precompute_time_s_ = 0.0;
    }
  }

  void Problem::updatePreconditioner()
  {
    if (preconditioner_ == Preconditioner::BlockCholesky)
    {
      // blocks are rots: n*d, ranges: r, and translations: n + l
      std::vector<int> block_size_vec = {numPosesDim(), numRangeMeasurements(),
                                         numPoses() + numLandmarks()};
      // drop any values that are 0
      block_size_vec.erase(
          std::remove(block_size_vec.begin(), block_size_vec.end(), 0),
          block_size_vec.end());

      // convert to VectorXi
      VectorXi block_sizes(block_size_vec.size());
      for (int i = 0; i < block_size_vec.size(); i++)
      {
        block_sizes(i) = block_size_vec[i];
      }

      SparseMatrix epsilonPosDefUpdate =
          SparseMatrix(data_matrix_.rows(), data_matrix_.cols());
      epsilonPosDefUpdate.setIdentity();
      epsilonPosDefUpdate *= 1e-3;
      SparseMatrix regularized_data_matrix = data_matrix_ + epsilonPosDefUpdate;
      if (pin_last_translation_)
      {
        block_sizes(block_sizes.size() - 1) -= 1; // v8-ablation: pinned translation row removed
        preconditioner_matrices_.block_chol_factor_ptrs_ =
            getBlockCholeskyFactorization(
                regularized_data_matrix.block(0, 0,
                                              regularized_data_matrix.rows() - 1,
                                              regularized_data_matrix.cols() - 1),
                block_sizes);
      }
      else
      {
        preconditioner_matrices_.block_chol_factor_ptrs_ =
            getBlockCholeskyFactorization(regularized_data_matrix, block_sizes);
      }
    }
    else if (preconditioner_ == Preconditioner::RegularizedCholesky)
    {
      // add a small value to the diagonal of the data matrix to ensure that it is
      // positive definite

      /// Next, we must estimate the spectral norm of D in order to determine
      /// the value of the regularization constant lambda_reg necessary to
      /// guarantee that the upper bound for the desired condition number of the
      /// preconditioner P is achieved

      // Here we use the fact that D >= 0, so that
      // ||D||_2 = lambda_max(D) = - lambda_min(-D)

      VarPro::SparseMatrix D = data_matrix_;
      Optimization::LinearAlgebra::SymmetricLinearOperator<Matrix> neg_D_op =
          [&D](const Matrix &X) -> Matrix
      { return -(D * X); };

      // Estimate the algebraically-smallest eigenvalue of -D using LOBPCG

      size_t num_iters;
      size_t nc;
      Vector theta;
      Matrix X;
      size_t block_size = std::min(4, static_cast<int>(data_matrix_.rows()));
      std::tie(theta, X) = Optimization::LinearAlgebra::LOBPCG<Vector, Matrix>(
          neg_D_op,
          std::optional<
              Optimization::LinearAlgebra::SymmetricLinearOperator<Matrix>>(
              std::nullopt),
          std::optional<
              Optimization::LinearAlgebra::SymmetricLinearOperator<Matrix>>(
              std::nullopt),
          data_matrix_.rows(), block_size, 1, 100, num_iters, nc, 1e-2);

      // Extract estimated norm of M
      Scalar Dnorm = -theta(0);

      // load a scalar from an environment variable
      Scalar reg_Chol_precon_max_cond_ = 1e6;
      char *env_var = std::getenv("VARPRO_REG_CHOLESKY_MAX_COND");
      if (env_var != NULL)
      {
        reg_Chol_precon_max_cond_ = std::stod(env_var);
        std::cout << "Loaded VARPRO_REG_CHOLESKY_MAX_COND from environment "
                     "variable: "
                  << reg_Chol_precon_max_cond_ << std::endl;
      }

      // Compute the required value of the regularization parameter lambda_reg
      Scalar lambda_reg = Dnorm / (reg_Chol_precon_max_cond_ - 1);
      lambda_reg = std::max(lambda_reg, static_cast<Scalar>(1e-4));

      SparseMatrix epsilonPosDefUpdate =
          SparseMatrix(data_matrix_.rows(), data_matrix_.cols());
      epsilonPosDefUpdate.setIdentity();
      epsilonPosDefUpdate *= lambda_reg;

      VectorXi block_sizes(1);

      SparseMatrix regularized_data_matrix = data_matrix_ + epsilonPosDefUpdate;

      int num_rows = regularized_data_matrix.rows();
      if (pin_last_translation_)
      {
        num_rows -= 1;
        block_sizes(0) = data_matrix_.rows() - 1;
      }

      bool good_factorization = false;
      while (!good_factorization)
      {
        precon_matrix_ =
            regularized_data_matrix.block(0, 0, num_rows, num_rows);
        preconditioner_matrices_.block_chol_factor_ptrs_ =
            getBlockCholeskyFactorization(precon_matrix_, block_sizes);
        CholInfo info = cholFactorStatus(
            preconditioner_matrices_.block_chol_factor_ptrs_);

        if (info == CholInfo::Success)
        {
          std::cout << "Regularized Cholesky preconditioner with lambda_reg = "
                    << lambda_reg << " constructed successfully."
                    << std::endl;
          good_factorization = true;
        }
        else
        {
          int scaling_factor = 2;
          lambda_reg *= scaling_factor;
          std::cout << "Warning: Cholesky factorization failed with info "
                       "code "
                    << info << ". Increasing regularization to "
                    << lambda_reg << " and trying again." << std::endl;
          epsilonPosDefUpdate.setIdentity();
          epsilonPosDefUpdate *= scaling_factor;
          regularized_data_matrix = data_matrix_ + epsilonPosDefUpdate;
        }
      }

      // // temp code to write the regularized data matrix to a file
      // std::string data_matrix_fpath = "/tmp/regularized_data_matrix.mtx";
      // saveSparseMatrixToFile(regularized_data_matrix, data_matrix_fpath);
      // std::cout << "Wrote regularized data matrix to " << data_matrix_fpath
      //           << std::endl;
    }
    else if (preconditioner_ == Preconditioner::Jacobi)
    {
      preconditioner_matrices_.jacobi_preconditioner_ =
          data_matrix_.diagonal().cwiseInverse().asDiagonal();
    }
    else
    {
      throw std::invalid_argument("The desired preconditioner is not "
                                  "implemented");
    }
  }

  void Problem::fillDataMatrix()
  {
    auto data_matrix_size = getDataMatrixSize();
    data_matrix_ = SparseMatrix(data_matrix_size, data_matrix_size);

    /**
     * @brief From here we form the sub blocks of the data matrix Q
     * and then assemble them into the full data matrix by adding the
     * triplets together.
     */

    // Q11
    // upper-left dn x dn block is:
    // rotation connection Laplacian + T^T * Omega_t * T
    // print the size of a, b, and c
    SparseMatrix Q11 =
        data_submatrices_.rotation_conn_laplacian +
        data_submatrices_.rel_pose_translation_data_matrix.transpose() *
            data_submatrices_.rel_pose_translation_precision_matrix *
            data_submatrices_.rel_pose_translation_data_matrix;

    // Q12 is all zeros

    // Q13
    // upper-right dn x (n+l) block is: T^T * Omega_t * A_t
    SparseMatrix Q13 =
        data_submatrices_.rel_pose_translation_data_matrix.transpose() *
        data_submatrices_.rel_pose_translation_precision_matrix *
        data_submatrices_.rel_pose_incidence_matrix;

    // Q22
    // the next (r x r) block on the diagonal is: Omega_r * D * D
    SparseMatrix OmegaRD = data_submatrices_.range_precision_matrix *
                           data_submatrices_.range_dist_matrix;
    SparseMatrix Q22 = OmegaRD * data_submatrices_.range_dist_matrix;

    // Q23
    // the next (r x (n+l)) block to the right of the (r x r) block on the
    // diagonal is D * Omega_r * A_r
    SparseMatrix Q23 = OmegaRD * data_submatrices_.range_incidence_matrix;

    // Q33
    // the bottom-right block on the diagonal is: L_r + L_t
    SparseMatrix Q33 = (data_submatrices_.rel_pose_incidence_matrix.transpose() *
                        data_submatrices_.rel_pose_translation_precision_matrix *
                        data_submatrices_.rel_pose_incidence_matrix) +
                       (data_submatrices_.range_incidence_matrix.transpose() *
                        data_submatrices_.range_precision_matrix *
                        data_submatrices_.range_incidence_matrix);

    /**
     * @brief Now we join all of the triplets together, properly offsetting the
     * indices of the triplets to account for the fact that the submatrices are
     * located in different parts of the data matrix.
     */
    std::vector<Eigen::Triplet<Scalar>> combined_triplets;
    combined_triplets.reserve(Q11.nonZeros() + 2 * Q13.nonZeros() +
                              Q22.nonZeros() + 2 * Q23.nonZeros() +
                              Q33.nonZeros());

    // lambda function to add triplets to the combined triplets vector
    auto addTriplets = [&combined_triplets](const SparseMatrix &matrix,
                                            size_t row_offset,
                                            size_t col_offset)
    {
      for (int k = 0; k < matrix.outerSize(); ++k)
      {
        for (SparseMatrix::InnerIterator it(matrix, k); it; ++it)
        {
          combined_triplets.emplace_back(it.row() + row_offset,
                                         it.col() + col_offset, it.value());
        }
      }
    };

    auto rot_mat_sz = numPosesDim();
    auto rot_range_mat_sz = rotAndRangeMatrixSize();
    // Q11, Q13, Q22, Q23, Q33
    addTriplets(Q11, 0, 0);
    addTriplets(Q13, 0, rot_range_mat_sz);
    addTriplets(Q22, rot_mat_sz, rot_mat_sz);
    addTriplets(Q23, rot_mat_sz, rot_range_mat_sz);
    addTriplets(Q33, rot_range_mat_sz, rot_range_mat_sz);

    // also add Q13 and Q23 transposed to the triplets
    addTriplets(Q13.transpose(), rot_range_mat_sz, 0);
    addTriplets(Q23.transpose(), rot_range_mat_sz, rot_mat_sz);

    // construct the data matrix
    data_matrix_.setFromTriplets(combined_triplets.begin(),
                                 combined_triplets.end());
  }

  void Problem::fillImplicitFormulationMatrices()
  {

    // Qmain_ is the upper-left (dn + r) x (dn + r) block of Q
    // Qmain_ = [Q11 0; 0 Q22]
    Qmain_ = data_matrix_.block(0, 0, rotAndRangeMatrixSize(),
                                rotAndRangeMatrixSize());

    // Translational off-diagonal blocks (reduced by ignoring the last column)
    // TransOffDiag = [Q13; Q23]
    // TransOffDiagRed_ = TransOffDiag(:, 1:end-1)
    TransOffDiagRed_ =
        data_matrix_.block(0, rotAndRangeMatrixSize(), rotAndRangeMatrixSize(),
                           numTranslationalStates() - 1);

    // Want to be able to apply the inverse of the bottom-right block of Q (via a
    // Cholesky solve)
    // Ltrans = Q33;
    // LtransCholRed_ = chol(Ltrans(1:end-1, 1:end-1), 'lower');
    {
      int n = numTranslationalStates() - 1;
      // Keep M = Q33_red itself, not only its Cholesky factor: the GPU path
      // builds its own on-device sparse direct solver from the matrix, and
      // CHOLMOD's internal factor is not portable to the device.
      LtransBlockRed_ = data_matrix_.block(
          rotAndRangeMatrixSize(), rotAndRangeMatrixSize(), n, n);
      refreshLtransFactorization();
    }

    // // save the block used for LtransCholRed_ for debugging
    // std::string LtransCholRed_fpath = "/tmp/LtransCholRed_.mtx";
    // SparseMatrix block = data_matrix_.block(
    //     rotAndRangeMatrixSize(), rotAndRangeMatrixSize(),
    //     numTranslationalStates() , numTranslationalStates() );
    // saveSparseMatrixToFile(block, LtransCholRed_fpath);
    // std::cout << "Wrote LtransCholRed_ to " << LtransCholRed_fpath << std::endl;
  }

  // Algorithm 2, line 2: the symbolic Cholesky of M = C^T Omega C depends only
  // on M's sparsity pattern, which IRLS never changes -- reweighting rescales
  // measurement precisions, so entries change value but never appear or vanish.
  bool Problem::ltransPatternMatches(const SparseMatrix &M) const
  {
    if (ltrans_pattern_outer_.empty()) return false;
    const auto outer_len = static_cast<std::size_t>(M.outerSize()) + 1;
    const auto nnz = static_cast<std::size_t>(M.nonZeros());
    if (ltrans_pattern_outer_.size() != outer_len) return false;
    if (ltrans_pattern_inner_.size() != nnz) return false;
    return std::equal(ltrans_pattern_outer_.begin(), ltrans_pattern_outer_.end(),
                      M.outerIndexPtr()) &&
           std::equal(ltrans_pattern_inner_.begin(), ltrans_pattern_inner_.end(),
                      M.innerIndexPtr());
  }

  // Algorithm 2, line 5: NumericCholesky(C^T Omega~ C, P) -- reuse the cached
  // ordering + symbolic factorization P whenever the pattern is unchanged, and
  // redo only the numeric factorization. Falls back to a full analyse+factorise
  // the first time, or if the pattern ever does change.
  void Problem::refreshLtransFactorization()
  {
    const bool reuse = LtransCholRed_ && ltransPatternMatches(LtransBlockRed_);
    if (!reuse)
    {
      LtransCholRed_ = std::make_shared<CholeskyFactorization>();
      LtransCholRed_->analyzePattern(LtransBlockRed_);
      const auto outer_len = static_cast<std::size_t>(LtransBlockRed_.outerSize()) + 1;
      const auto nnz = static_cast<std::size_t>(LtransBlockRed_.nonZeros());
      ltrans_pattern_outer_.assign(LtransBlockRed_.outerIndexPtr(),
                                    LtransBlockRed_.outerIndexPtr() + outer_len);
      ltrans_pattern_inner_.assign(LtransBlockRed_.innerIndexPtr(),
                                    LtransBlockRed_.innerIndexPtr() + nnz);
    }
    LtransCholRed_->factorize(LtransBlockRed_);
    if (LtransCholRed_->info() != Eigen::Success)
      throw std::runtime_error(
          "Problem::refreshLtransFactorization: Cholesky of the translation "
          "block failed");
  }

  void Problem::fillDenseSchurMatrix()
  {
    const auto t0 = std::chrono::high_resolution_clock::now();

    const int p = rotAndRangeMatrixSize();

    // Q_sc = Qmain - B * M^{-1} * B^T,  with B = TransOffDiagRed_ (p x m) and
    // M^{-1} applied via the Cholesky factor LtransCholRed_.
    //
    // The obvious one-liner materializes both B (p x m dense) and
    // M^{-1} B^T (m x p dense) alongside the p x p result. For PGO
    // (m ~ p/dim) that is ~2x the peak of the result itself, which matters
    // precisely on the problems where this formulation is interesting. So we
    // build Q_sc a column-block at a time, keeping B sparse throughout: peak
    // extra storage is then O(p * kColBlock) rather than O(p * m).
    //
    // Q_sc is symmetric, so a packed-triangular variant would halve the
    // storage at the same flop count. We keep the full square because that is
    // what the operator application (a plain GEMM) wants, and because the
    // quadratic-vs-linear memory story this baseline exists to tell is not
    // changed by a factor of two.
    constexpr int kColBlock = 512;

    Qsc_dense_ = Matrix(Qmain_);
    for (int c0 = 0; c0 < p; c0 += kColBlock)
    {
      const int nc = std::min(kColBlock, p - c0);
      // rhs = B(c0:c0+nc, :)^T   (m x nc)
      Matrix rhs = Matrix(SparseMatrix(TransOffDiagRed_.middleRows(c0, nc))
                              .transpose());
      Matrix sol = LtransCholRed_->solve(rhs);   // m x nc
      Matrix upd = TransOffDiagRed_ * sol;       // p x nc
      Qsc_dense_.middleCols(c0, nc) -= upd;
    }

    dense_schur_up_to_date_ = true;

    const auto t1 = std::chrono::high_resolution_clock::now();
    dense_precompute_time_s_ = std::chrono::duration<double>(t1 - t0).count();
  }

  void Problem::setFormulation(Formulation formulation)
  {
    formulation_ = formulation;
    if (formulation_ == Formulation::Dense)
    {
      // Only buildable once the submatrices exist; otherwise this is deferred
      // to the updateProblemData() call that the caller still owes us.
      if (problem_data_up_to_date_ && !dense_schur_up_to_date_ &&
          host_dense_schur_enabled_)
      {
        fillDenseSchurMatrix();
      }
    }
    else if (dense_schur_up_to_date_ || Qsc_dense_.size() > 0)
    {
      // Release the O(p^2) allocation as soon as we leave the Dense path.
      Qsc_dense_.resize(0, 0);
      dense_schur_up_to_date_ = false;
    }
  }

  Matrix Problem::dataMatrixProduct(const Matrix &Y) const
  {
    checkMatrixShape("Problem::dataMatrixProduct::Y", getExpectedVariableSize(),
                     Y.cols(), Y.rows(), Y.cols());
    if (formulation_ == Formulation::Explicit || formulation_ == Formulation::ExplicitVarPro)
    {
      return data_matrix_ * Y;
    }
    else if (formulation_ == Formulation::Implicit ||
             formulation_ == Formulation::AcceleratedVarPro)
    {
      Matrix QY = (Qmain_ * Y);
      Matrix P1 = TransOffDiagRed_.transpose() * Y;
      Matrix P2 = LtransCholRed_->solve(P1);
      Matrix P3 = TransOffDiagRed_ * P2;

      return QY - P3;
    }
    else if (formulation_ == Formulation::Dense)
    {
      if (!dense_schur_up_to_date_)
      {
        throw std::runtime_error(
            "Problem::dataMatrixProduct: the Dense formulation was selected "
            "but the explicit Schur complement has not been formed. Call "
            "updateProblemData() before setFormulation(Formulation::Dense) -- "
            "or, if host formation was disabled via "
            "setHostDenseSchurEnabled(false), note that the device-resident "
            "Q_sc is not visible to host-side products.");
      }
      return Qsc_dense_ * Y;
    }
    else
    {
      throw std::invalid_argument("Unknown formulation");
    }
  }

  Scalar Problem::evaluateObjective(const Matrix &Y) const
  {
    checkUpToDate();
    Scalar cost = 0.5 * (Y.transpose() * dataMatrixProduct(Y)).trace();
    if (manifolds_.use_scaled_stiefel_ && scale_reg_weight_ > 0)
    {
      // Add -lambda * sum_i log(s_i), where s_i = ||Y_i||_F / sqrt(dim_).
      // Equivalent to -lambda/2 * sum_i log(||Y_i||_F^2 / dim_).
      const int d = dim_;
      const int r = relaxation_rank_;
      const int n = numPoses();
      for (int i = 0; i < n; ++i)
      {
        Scalar norm_sq = Y.block(i * d, 0, d, r).squaredNorm();
        // log(s_i) = 0.5*(log(norm_sq) - log(d))
        cost -= scale_reg_weight_ * 0.5 * std::log(norm_sq / static_cast<Scalar>(d));
      }
    }
    return cost;
  }

  Matrix Problem::Euclidean_gradient(const Matrix &Y) const
  {
    checkUpToDate();
    Matrix egrad = dataMatrixProduct(Y);
    if (manifolds_.use_scaled_stiefel_ && scale_reg_weight_ > 0)
    {
      // Gradient of -lambda * sum_i log(s_i) w.r.t. Y_block_i:
      //   d/dY_i [-lambda * log(||Y_i||_F/sqrt(d))] = -lambda * Y_i / ||Y_i||_F^2
      const int d = dim_;
      const int r = relaxation_rank_;
      const int n = numPoses();
      for (int i = 0; i < n; ++i)
      {
        Scalar norm_sq = Y.block(i * d, 0, d, r).squaredNorm();
        egrad.block(i * d, 0, d, r) -= scale_reg_weight_ * Y.block(i * d, 0, d, r) / norm_sq;
      }
    }
    checkMatrixShape("Problem::Euclidean_gradient", Y.rows(), Y.cols(),
                     egrad.rows(), egrad.cols());
    return egrad;
  }

  Matrix Problem::Riemannian_gradient(const Matrix &Y) const
  {
    return Riemannian_gradient(Y, Euclidean_gradient(Y));
  }

  Matrix Problem::Riemannian_gradient(const Matrix &Y,
                                      const Matrix &NablaF_Y) const
  {
    checkUpToDate();
    return tangent_space_projection(Y, NablaF_Y);
  }

  Matrix Problem::tangent_space_projection(const Matrix &Y,
                                           const Matrix &Ydot) const
  {
    // similar to projectToManifold, we treat this projection block-wise. The
    // first n*d columns are Stiefel elements, and thus use the Stiefel
    // projection. The next r columns are range measurements, and thus use the
    // oblique projection. The remaining columns are translational variables, and
    // thus belong to the Euclidean manifold and do not need projection.

    // check that Y and Ydot have the correct dimensions
    checkMatrixShape("Problem::tangent_space_projection::Y",
                     getExpectedVariableSize(), relaxation_rank_, Y.rows(),
                     Y.cols());
    checkMatrixShape("Problem::tangent_space_projection::Ydot",
                     getExpectedVariableSize(), relaxation_rank_, Ydot.rows(),
                     Ydot.cols());

    Matrix result = Ydot;

    // Stiefel / ScaledStiefel component
    auto rot_mat_sz = numPosesDim();
    if (manifolds_.use_scaled_stiefel_)
    {
      result.block(0, 0, rot_mat_sz, relaxation_rank_) =
          manifolds_.scaled_stiefel_prod_manifold_
              .projectToTangentSpace(
                  Y.block(0, 0, rot_mat_sz, relaxation_rank_).transpose(),
                  result.block(0, 0, rot_mat_sz, relaxation_rank_).transpose())
              .transpose();
    }
    else
    {
      result.block(0, 0, rot_mat_sz, relaxation_rank_) =
          manifolds_.stiefel_prod_manifold_
              .projectToTangentSpace(
                  Y.block(0, 0, rot_mat_sz, relaxation_rank_).transpose(),
                  result.block(0, 0, rot_mat_sz, relaxation_rank_).transpose())
              .transpose();
    }

    // Oblique component
    int r = numRangeMeasurements();
    result.block(rot_mat_sz, 0, r, relaxation_rank_) =
        manifolds_.oblique_manifold_
            .projectToTangentSpace(
                Y.block(rot_mat_sz, 0, r, relaxation_rank_).transpose(),
                result.block(rot_mat_sz, 0, r, relaxation_rank_).transpose())
            .transpose();

    // remaining component is untouched
    return result;
  }

  Matrix Problem::Riemannian_Hessian_vector_product(const Matrix &Y,
                                                    const Matrix &nablaF_Y,
                                                    const Matrix &dotY) const
  {
    checkMatrixShape("Problem::Riemannian_Hessian_vector_product::Y",
                     getExpectedVariableSize(), relaxation_rank_, Y.rows(),
                     Y.cols());
    checkMatrixShape("Problem::Riemannian_Hessian_vector_product::nablaF_Y",
                     getExpectedVariableSize(), relaxation_rank_, nablaF_Y.rows(),
                     nablaF_Y.cols());
    checkMatrixShape("Problem::Riemannian_Hessian_vector_product::dotY",
                     getExpectedVariableSize(), relaxation_rank_, dotY.rows(),
                     dotY.cols());

    Matrix H_dotY = dataMatrixProduct(dotY);

    auto rot_mat_sz = numPosesDim();
    // Stiefel / ScaledStiefel component
    if (manifolds_.use_scaled_stiefel_)
    {
      if (scale_reg_weight_ > 0)
      {
        // Add Euclidean Hessian of -lambda*sum_i log(s_i) applied to dotY.
        // At block i: H_reg[V_i] = -lambda*(V_i/n_i^2 - 2*Y_i*<Y_i,V_i>/n_i^4)
        const int d = dim_;
        const int r = relaxation_rank_;
        const int n = numPoses();
        for (int i = 0; i < n; ++i)
        {
          auto Y_i   = Y.block(i * d, 0, d, r);
          auto V_i   = dotY.block(i * d, 0, d, r);
          Scalar n_sq = Y_i.squaredNorm();
          Scalar inner = (Y_i.array() * V_i.array()).sum();
          H_dotY.block(i * d, 0, d, r) -=
              scale_reg_weight_ * (V_i / n_sq - 2.0 * Y_i * inner / (n_sq * n_sq));
        }
      }
      H_dotY.block(0, 0, rot_mat_sz, relaxation_rank_) =
          manifolds_.scaled_stiefel_prod_manifold_
              .projectToTangentSpace(
                  Y.block(0, 0, rot_mat_sz, relaxation_rank_).transpose(),
                  H_dotY.block(0, 0, rot_mat_sz, relaxation_rank_).transpose() -
                      manifolds_.scaled_stiefel_prod_manifold_
                          .SymBlockDiagProduct_aniso(
                              dotY.block(0, 0, rot_mat_sz, relaxation_rank_)
                                  .transpose(),
                              Y.block(0, 0, rot_mat_sz, relaxation_rank_),
                              nablaF_Y.block(0, 0, rot_mat_sz, relaxation_rank_)
                                  .transpose()))
              .transpose();
    }
    else
    {
      H_dotY.block(0, 0, rot_mat_sz, relaxation_rank_) =
          manifolds_.stiefel_prod_manifold_
              .projectToTangentSpace(
                  Y.block(0, 0, rot_mat_sz, relaxation_rank_).transpose(),
                  H_dotY.block(0, 0, rot_mat_sz, relaxation_rank_).transpose() -
                      manifolds_.stiefel_prod_manifold_.SymBlockDiagProduct(
                          dotY.block(0, 0, rot_mat_sz, relaxation_rank_)
                              .transpose(),
                          Y.block(0, 0, rot_mat_sz, relaxation_rank_),
                          nablaF_Y.block(0, 0, rot_mat_sz, relaxation_rank_)
                              .transpose()))
              .transpose();
    }

    // Oblique component
    int r = numRangeMeasurements();
    Vector diagQXXT = (nablaF_Y.array() * Y.array()).rowwise().sum();
    // weight the rows of dotY by the diagonal of QXXT (which is a vector)
    Matrix weightedDotY = dotY.array().colwise() * diagQXXT.array();
    Matrix euclidean_hessian = H_dotY.block(rot_mat_sz, 0, r, relaxation_rank_) =
        manifolds_.oblique_manifold_
            .projectToTangentSpace(
                Y.block(rot_mat_sz, 0, r, relaxation_rank_).transpose(),
                (H_dotY.block(rot_mat_sz, 0, r, relaxation_rank_) -
                 weightedDotY.block(rot_mat_sz, 0, r, relaxation_rank_))
                    .transpose())
            .transpose();

    return H_dotY;
  }

  Matrix Problem::precondition(const Matrix &V) const
  {
    checkMatrixShape("Problem::precondition::input", getExpectedVariableSize(),
                     relaxation_rank_, V.rows(), V.cols());
    Matrix res;
    if (preconditioner_ == Preconditioner::BlockCholesky ||
        preconditioner_ == Preconditioner::RegularizedCholesky)
    {
      if (formulation_ == Formulation::Explicit ||
          formulation_ == Formulation::ExplicitVarPro)
      {
        res = blockCholeskySolve(preconditioner_matrices_.block_chol_factor_ptrs_,
                                 V);
      }
      else if (isMarginalized(formulation_))
      {
        Matrix V_lift = Matrix::Zero(getDataMatrixSize(), relaxation_rank_);
        // the upper block of V_lift is V
        V_lift.topRows(rotAndRangeMatrixSize()) = V;
        Matrix res_lift = blockCholeskySolve(
            preconditioner_matrices_.block_chol_factor_ptrs_, V_lift);
        res = res_lift.topRows(rotAndRangeMatrixSize());
      }
      else
      {
        throw std::invalid_argument("Unknown formulation");
      }
    }
    else if (preconditioner_ == Preconditioner::Jacobi)
    {
      res = preconditioner_matrices_.jacobi_preconditioner_ * V;
    }
    else
    {
      throw std::invalid_argument("The desired preconditioner is not "
                                  "implemented");
    }
    checkMatrixShape("Problem::precondition::result", getExpectedVariableSize(),
                     relaxation_rank_, res.rows(), res.cols());

    // check for NaNs in res
    if (res.hasNaN())
    {
      // std::cout << "NaNs in preconditioned vector:\n"
      //           << res << std::endl;
      throw std::runtime_error("NaNs in preconditioned vector");
    }
    return res;
  }

  Matrix Problem::projectToManifold(const Matrix &A) const
  {
    checkMatrixShape("Problem::projectToManifold", getExpectedVariableSize(),
                     relaxation_rank_, A.rows(), A.cols());

    Matrix result = A;

    // the first n*d rows are obtained from
    // manifolds_.stiefel_prod.projectToManifoldresult(1:n*d, :))

    auto rot_mat_sz = numPosesDim();
    if (manifolds_.use_scaled_stiefel_)
    {
      result.block(0, 0, rot_mat_sz, relaxation_rank_) =
          manifolds_.scaled_stiefel_prod_manifold_
              .projectToManifold(
                  result.block(0, 0, rot_mat_sz, relaxation_rank_).transpose())
              .transpose();
    }
    else
    {
      result.block(0, 0, rot_mat_sz, relaxation_rank_) =
          manifolds_.stiefel_prod_manifold_
              .projectToManifold(
                  result.block(0, 0, rot_mat_sz, relaxation_rank_).transpose())
              .transpose();
    }

    // the next r rows are obtained from
    // manifolds_.oblique_manifold.retract(Y(n*d+1:n*d+r, :), V(n*d+1:n*d+r, :))
    int r = numRangeMeasurements();
    result.block(rot_mat_sz, 0, r, relaxation_rank_) =
        manifolds_.oblique_manifold_
            .projectToManifold(
                result.block(rot_mat_sz, 0, r, relaxation_rank_).transpose())
            .transpose();

    // if there are remaining rows, they should be translational variables and
    // thus belong to the Euclidean manifold and do not need rounding.

    return result;
  }

  Matrix Problem::retract(const Matrix &Y, const Matrix &V) const
  {
    return projectToManifold(Y + V);
  }

  // ---------------------------------------------------------------------------
  // lean-tnt kernels
  //
  // In the solver the variable is stored as (d*n) x p, so pose i is the d x p
  // row block Y_i = Y.middleRows(i*d, d). The StiefelProduct class works on the
  // transposed p x (d*n) layout, which is why the normal code transposes
  // everything before and after. Here we just work on the row blocks.

  // small fixed-max-size matrix so the per-pose temporaries live on the stack
  using SmallMat = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic, 0, 3, 3>;

  bool Problem::canUseLeanKernels() const
  {
    return !manifolds_.use_scaled_stiefel_ && numRangeMeasurements() == 0;
  }

  Scalar Problem::leanObjective(const Matrix &Y, Matrix &QY) const
  {
    checkUpToDate();
    QY = dataMatrixProduct(Y);
    // 0.5 * trace(Y^T Q Y) without making the p x p matrix
    return 0.5 * Y.cwiseProduct(QY).sum();
  }

  Matrix Problem::leanHessianVectorProduct(const Matrix &Y,
                                           const Matrix &NablaF_Y,
                                           const Matrix &Ydot) const
  {
    if (!canUseLeanKernels())
      return Riemannian_Hessian_vector_product(Y, NablaF_Y, Ydot);

    Matrix H = dataMatrixProduct(Ydot);

    // Same formula as Riemannian_Hessian_vector_product, written per row block.
    // With G = NablaF_Y and V = Ydot, for every pose i:
    //   S_i   = sym(Y_i G_i^T)                (d x d)
    //   W_i   = (Q V)_i - S_i V_i
    //   out_i = W_i - sym(W_i Y_i^T) Y_i      (projection onto the tangent space)
    // Rows after the rotations (translations in Explicit) are left as they are,
    // like in the original function.
    const int d = dim_;
    SmallMat S(d, d), T(d, d);
    for (int i = 0; i < numPoses(); ++i)
    {
      const auto Yi = Y.middleRows(i * d, d);
      auto Hi = H.middleRows(i * d, d);

      S.noalias() = Yi * NablaF_Y.middleRows(i * d, d).transpose();
      S = (0.5 * (S + S.transpose())).eval();
      Hi.noalias() -= S * Ydot.middleRows(i * d, d);

      T.noalias() = Hi * Yi.transpose();
      T = (0.5 * (T + T.transpose())).eval();
      Hi.noalias() -= T * Yi;
    }
    return H;
  }

  Matrix Problem::leanRetract(const Matrix &Y, const Matrix &V) const
  {
    if (!canUseLeanKernels())
      return retract(Y, V);

    Matrix X = Y + V;

    // Closest point on St(d, p) to a d x p block A is (A A^T)^(-1/2) A.
    // This is exactly U V^T from the thin SVD A = U S V^T, but we only need the
    // eigen-decomposition of the d x d matrix A A^T.
    // After a retraction step A A^T = I + V_i V_i^T, so it is never close to
    // singular. We still keep the SVD as a backup just in case.
    const int d = dim_;
    SmallMat AAt(d, d), W(d, d);
    Eigen::SelfAdjointEigenSolver<SmallMat> eig(d);
    for (int i = 0; i < numPoses(); ++i)
    {
      auto Ai = X.middleRows(i * d, d);
      AAt.noalias() = Ai * Ai.transpose();
      eig.compute(AAt);
      const auto &lam = eig.eigenvalues();

      if (eig.info() != Eigen::Success || lam.minCoeff() <= 1e-10 * lam.maxCoeff())
      {
        Eigen::JacobiSVD<Matrix> svd(Matrix(Ai), Eigen::ComputeThinU | Eigen::ComputeThinV);
        Ai = svd.matrixU() * svd.matrixV().transpose();
        continue;
      }

      W.noalias() = eig.eigenvectors() * lam.cwiseSqrt().cwiseInverse().asDiagonal() *
                    eig.eigenvectors().transpose();
      Ai = (W * Ai).eval();
    }
    return X;
  }

  int Problem::getDataMatrixSize() const
  {
    return (numPoses() * (dim_ + 1)) + numLandmarks() + numRangeMeasurements();
  }

  int Problem::getExpectedVariableSize() const
  {
    if (formulation_ == Formulation::Explicit || formulation_ == Formulation::ExplicitVarPro)
    {
      return getDataMatrixSize();
    }
    else if (isMarginalized(formulation_))
    {
      return rotAndRangeMatrixSize();
    }
    else
    {
      throw std::invalid_argument("Unknown formulation");
    }
  }

  std::vector<Symbol> Problem::getPoseSymbols(unsigned char chr) const
  {
    std::vector<Symbol> pose_symbols;
    for (const auto &[pose_sym, pose_idx] : pose_symbol_idxs_)
    {
      if (pose_sym.chr() == chr)
      {
        pose_symbols.push_back(pose_sym);
      }
    }
    return pose_symbols;
  }

  Index Problem::getRotationIdx(const Symbol &pose_symbol) const
  {
    auto rotation_search_it = pose_symbol_idxs_.find(pose_symbol);
    if (rotation_search_it != pose_symbol_idxs_.end())
    {
      return rotation_search_it->second;
    }

    // if we get here, we didn't find the pose symbol
    throw std::invalid_argument("Unknown pose symbol:"
                                " " +
                                pose_symbol.string());
  }

  Index Problem::getRangeIdx(const SymbolPair &range_symbol_pair) const
  {
    // all range measurements come after the rotations
    auto rot_offset = numPosesDim();

    // search for the range symbol
    auto range_search_it = std::find_if(
        range_measurements_.begin(), range_measurements_.end(),
        [&range_symbol_pair](const RangeMeasurement &rangeMeasurement)
        {
          return rangeMeasurement.hasSymbolPair(range_symbol_pair);
        });

    // if we found the range symbol, return the index of the symbol in
    // range_measurements_ plus the offset
    if (range_search_it != range_measurements_.end())
    {
      return std::distance(range_measurements_.begin(), range_search_it) +
             rot_offset;
    }

    // if we get here, we didn't find the range symbol
    throw std::invalid_argument("Unknown range symbol");
  }

  Index Problem::getTranslationIdx(const Symbol &trans_symbol) const
  {
    // all translations come after the rotations and range measurement variables
    // (unit spheres) so we need to offset by the dimension of the rotations and
    // the number of range measurements
    size_t idx_offset = rotAndRangeMatrixSize();

    // is a pose translation
    auto pose_search_it = pose_symbol_idxs_.find(trans_symbol);
    if (pose_search_it != pose_symbol_idxs_.end())
    {
      return static_cast<Index>(pose_search_it->second + idx_offset);
    }

    // is a landmark translation
    auto landmark_search_it = landmark_symbol_idxs_.find(trans_symbol);
    if (landmark_search_it != landmark_symbol_idxs_.end())
    {
      // need to offset by the number of poses because the landmark variables
      // come after the pose translations
      return static_cast<Index>(landmark_search_it->second + idx_offset +
                                numPoses());
    }

    // if we get here, we didn't find the translation symbol
    throw std::invalid_argument("Unknown translation symbol: " + trans_symbol.string());
  }

  Matrix Problem::getRotationFromSymbol(const Matrix &Y,
                                        const Symbol &pose_symbol) const
  {
    Index pose_idx = getRotationIdx(pose_symbol);
    return Y.block(pose_idx * dim_, 0, dim_, relaxation_rank_).transpose();
  }

  Matrix Problem::getTranslationFromSymbol(const Matrix &Y,
                                           const Symbol &pose_symbol) const
  {
    Index trans_idx = getTranslationIdx(pose_symbol);
    return Y.block(trans_idx, 0, 1, relaxation_rank_).transpose();
  }

  Matrix Problem::getBearingFromRangeSymbolPair(const Matrix &Y,
                                                const SymbolPair &range_symbol_pair) const
  {
    Index range_idx = getRangeIdx(range_symbol_pair);
    return Y.block(range_idx, 0, 1, relaxation_rank_).transpose();
  }

  Matrix Problem::getRandomInitialGuess() const
  {
    // assert that the problem data must be up to date
    assert(problem_data_up_to_date_);
    Matrix x0 = Matrix::Random(getExpectedVariableSize(), relaxation_rank_);
    return projectToManifold(x0);
  }

  void Problem::separableStructureUpdate(Matrix &Y) const
  {
    checkMatrixShape("Problem::separableStructureUpdate", getExpectedVariableSize(),
                     relaxation_rank_, Y.rows(), Y.cols());
    if (formulation_ == Formulation::ExplicitVarPro)
    {
      Matrix Ymain = Y.block(0, 0, rotAndRangeMatrixSize(), relaxation_rank_);
      // Matrix P1 = TransOffDiagRed_.transpose() * Ymain;
      Y.block(rotAndRangeMatrixSize(), 0, numTranslationalStates() - 1,
              relaxation_rank_) = -LtransCholRed_->solve(TransOffDiagRed_.transpose() * Ymain);
      // set the last row to zero since this is the pinned translation
      Y.row(Y.rows() - 1).setZero();
    }
    else
    {
      throw std::invalid_argument("Invalid formulation for separableStructureUpdate");
    }
  }

  Matrix Problem::getTranslationExplicitSolution(const Matrix &Y) const
  {
    // the matrix Y should be a point in the translation-implicit form of the
    // problem, so we need to convert it to the translation-explicit form
    checkMatrixShape("Problem::getTranslationExplicitSolution::Y",
                     rotAndRangeMatrixSize(), Y.cols(), Y.rows(), Y.cols());

    // function Xfull = extract_translations_from_marginalized_solution(X,
    // problem)
    //     % t* = - (X*)' * Qxy * Qyy^{-1};
    //     translations = - (X' * problem.LeftOperator) / problem.Ltrans;
    //     Xfull = [X; translations'];
    // end

    // t = - [LtransCholRed \ (TransOffDiagRed' * Y); zeros(1, size(Y, 2))];
    Matrix t_pinned = -LtransCholRed_->solve(TransOffDiagRed_.transpose() * Y);
    checkMatrixShape("Problem::getTranslationExplicitSolution::t_pinned",
                     numTranslationalStates() - 1, Y.cols(), t_pinned.rows(),
                     t_pinned.cols());

    // we are solving with the last translation variable pinned to zero so
    // we will leave the last row as zeros
    Matrix Xfull = Matrix::Zero(getDataMatrixSize(), Y.cols());
    Xfull.block(0, 0, rotAndRangeMatrixSize(), Y.cols()) = Y;
    Xfull.block(rotAndRangeMatrixSize(), 0, numTranslationalStates() - 1,
                Y.cols()) = t_pinned;

    checkVariablesAreValid(Xfull);

    return Xfull;
  }

  void Problem::checkVariablesAreValid(const Matrix &Y) const
  {
    // lets make sure all of the variables are valid (i.e. on the manifold)

    // check all of the rotations
    for (int i = 0; i < numPoses(); ++i)
    {
      Matrix rot_block = Y.block(i * dim_, 0, dim_, Y.cols());
      // check R * R^T = I
      Matrix rot_prod = rot_block * rot_block.transpose();
      if (!rot_prod.isApprox(Matrix::Identity(dim_, dim_)))
      {
        std::cout << "R^T R for pose " << i << " is not the identity"
                  << std::endl;
        throw std::runtime_error("Pose is not a valid rotation matrix");
      }
      // check det(R) = 1
      if (Y.cols() == dim_ && std::abs(rot_block.determinant() - 1) > 1e-6)
      {
        std::cout << "Pose " << i << " has determinant "
                  << rot_block.determinant() << std::endl;
        throw std::runtime_error("Pose does not have determinant 1");
      }
    }

    // check all of the range measurements
    for (int i = 0; i < numRangeMeasurements(); ++i)
    {
      Vector range_block = Y.row(numPosesDim() + i);
      // check ||r|| = 1
      if (!range_block.isApprox(range_block.normalized()))
      {
        std::cout << "Range " << i << " has norm " << range_block.norm()
                  << std::endl;
        throw std::runtime_error("Range is not a unit vector");
      }
    }

    // print the last translation variable
    // std::cout << "Last translation: " << Y.bottomRows(1)
    //           << std::endl;
  }

  Matrix Problem::alignEstimateToOrigin(const Matrix &Y) const
  {
    // checkMatrixShape("Problem::alignEstimateToOrigin::Y",
    //                  getExpectedVariableSize(), dim_, Y.rows(), Y.cols());

    checkVariablesAreValid(Y);

    // start by rotating everything such that the first dxd block is the identity
    // of course, only do this if we have poses
    Matrix Y_aligned = Y;
    if (numPoses() > 0)
    {
      Matrix first_rot = Y.block(0, 0, dim_, dim_);
      Y_aligned = Y * first_rot.transpose();
    }

    if (isMarginalized(formulation_))
    {
      Y_aligned = getTranslationExplicitSolution(Y_aligned);
    }

    checkVariablesAreValid(Y_aligned);

    // now uniformly translate all of the translation variables such that the
    // first translation variable is the origin
    auto trans_offset = rotAndRangeMatrixSize();

    // if the last row is not approximately zeros, then we need to subtract the
    // last translation variable from all of the translation variables to pin the
    // last translation variable to the origin
    // if (!Y_aligned.bottomRows(1).isApprox(Matrix::Zero(1, Y_aligned.cols()))) {
    //   Vector last_translation = Y_aligned.bottomRows(1);
    //   std::cout << "Last translation vec size: " << last_translation.size()
    //             << std::endl;
    //   std::cout << "Last translation (before): " <<
    //   last_translation.transpose()
    //             << std::endl;

    //   Y_aligned.block(trans_offset, 0, numTranslationalStates(), dim_) =
    //       Y_aligned.block(trans_offset, 0, numTranslationalStates(), dim_)
    //           .rowwise() -
    //       last_translation.transpose();
    // }

    // get the average of all of the translations and subtract it from all of the
    // translations
    Vector avg_translation =
        Y_aligned
            .block(trans_offset, 0, numTranslationalStates(), Y_aligned.cols())
            .colwise()
            .mean();

    // make sure avg translation has same length as cols of Y_aligned
    if (avg_translation.size() != dim_)
    {
      std::cout << "Avg translation size: " << avg_translation.size()
                << std::endl;
      std::cout << "Dim: " << dim_ << std::endl;
      throw std::runtime_error("Average translation has different length than "
                               "number of columns of Y_aligned");
    }

    Y_aligned.block(trans_offset, 0, numTranslationalStates(), Y_aligned.cols())
        .rowwise() -= avg_translation.transpose();

    // check that the last row is now (approximately) zeros
    // if (!Y_aligned.bottomRows(1).isApprox(Matrix::Zero(1, Y_aligned.cols()))) {
    //   std::cout << "Last translation is not zeros" << std::endl;
    //   throw std::runtime_error("Last translation is not zeros");
    // }

    checkVariablesAreValid(Y_aligned);

    return Y_aligned;
  }

} // namespace VarPro
