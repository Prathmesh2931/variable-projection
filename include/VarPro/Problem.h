/**
 * @file VARPRO_problem.h
 * @author
 * @brief
 * @version 0.1
 * @date 2023-10-23
 *
 * @copyright Copyright (c) 2023
 *
 */

#pragma once

#include <VarPro/Preconditioners.h>
#include <VarPro/Types.h>
#include <VarPro/Measurements.h>
#include <VarPro/ObliqueManifold.h>
#include <VarPro/StiefelProduct.h>
#include <VarPro/ScaledStiefelProduct.h>
#include <VarPro/Symbol.h>
#include <map>
#include <unordered_map>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace VarPro
{

  /**
   * @brief the submatrices that are used to construct the data matrix.
   * All of these matrices are sparse and most have sparsity structures
   * relating to the underlying graph structure of the problem.
   */
  struct CoraDataSubmatrices
  {
    SparseMatrix range_incidence_matrix;
    SparseMatrix range_precision_matrix;
    SparseMatrix range_dist_matrix;
    SparseMatrix rel_pose_incidence_matrix;
    SparseMatrix rel_pose_translation_data_matrix;
    SparseMatrix rotation_conn_laplacian;
    SparseMatrix rel_pose_translation_precision_matrix;
    SparseMatrix rel_pose_rotation_precision_matrix;
    SparseMatrix pose_prior_precision_matrix;
    SparseMatrix landmark_prior_precision_matrix;

    CoraDataSubmatrices() = default;
  };

  struct PreconditionerMatrices
  {
    CholFactorPtrVector block_chol_factor_ptrs_;
    CholeskyFactorization *regularized_chol_factor_;
    DiagonalMatrix jacobi_preconditioner_;
    SparseMatrix block_jacobi_preconditioner_;
  };

  struct Manifolds
  {
    StiefelProduct stiefel_prod_manifold_;
    ObliqueManifold oblique_manifold_;
    ScaledStiefelProduct scaled_stiefel_prod_manifold_;
    bool use_scaled_stiefel_{false};

    void incrementRank()
    {
      stiefel_prod_manifold_.incrementRank();
      oblique_manifold_.incrementRank();
      if (use_scaled_stiefel_)
        scaled_stiefel_prod_manifold_.incrementRank();
    }
    void setRank(int r)
    {
      stiefel_prod_manifold_.setRank(r);
      oblique_manifold_.setRank(r);
      if (use_scaled_stiefel_)
        scaled_stiefel_prod_manifold_.setRank(static_cast<size_t>(r));
    }
    void convertStiefelToScaled()
    {
      use_scaled_stiefel_ = true;
      // fill out scaled Stiefel manifold with same parameters as Stiefel
      // manifold
      scaled_stiefel_prod_manifold_ =
          ScaledStiefelProduct(stiefel_prod_manifold_.get_k(),
                               stiefel_prod_manifold_.get_p(),
                               stiefel_prod_manifold_.get_n());

      //  empty the Stiefel manifold
      stiefel_prod_manifold_ = StiefelProduct();
    }
  };

  class Problem
  {
  private:
    /** dimension of the pose and landmark variables e.g., SO(dim_) */
    const int dim_;

    /** whether to pin the last translation when applying preconditioner */
    const bool pin_last_translation_ = true;

    /** rank of the relaxation e.g., the latent embedding space of Stiefel
     * manifold */
    int relaxation_rank_;

    // maps from pose symbol to pose index (e.g., x1 -> 0, x2 -> 1, etc.)
    std::map<Symbol, int> pose_symbol_idxs_;

    // maps from landmark symbol to landmark index (e.g., l1 -> 0, l2 -> 1, etc.)
    std::map<Symbol, int> landmark_symbol_idxs_;

    // the range measurements that are used to construct the problem
    std::vector<RangeMeasurement> range_measurements_;

    // the relative pose measurements that are used to construct the problem
    std::vector<RelativePoseMeasurement> rel_pose_pose_measurements_;

    // the pose-landmark measurements that are used to construct the problem
    std::vector<RelativePoseLandmarkMeasurement> rel_pose_landmark_measurements_;
    std::unordered_map<std::uint64_t, std::vector<size_t>> rplm_buckets_;
    static inline std::uint64_t hash_combine_u64(std::uint64_t h1, std::uint64_t h2) noexcept
    {
      // 64-bit mix (similar to boost::hash_combine for u64)
      h1 ^= h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2);
      return h1;
    }

    static inline std::uint64_t hash_symbol(const Symbol &s)
    {
      // If you have a cheaper stable id, use it. Fallback: hash its string form.
      return static_cast<std::uint64_t>(std::hash<std::string>{}(s.string()));
    }

    static inline std::uint64_t rplm_pair_key(const Symbol &pose, const Symbol &landmark)
    {
      // Ordered pair on purpose: pose-landmark is directed in your factor type.
      return hash_combine_u64(hash_symbol(pose), hash_symbol(landmark));
    }

    // the symbol for the origin (is added automatically if there are any priors)
    Symbol origin_symbol_;

    void addOriginPose();

    // the pose priors that are used to construct the problem
    std::vector<PosePrior> pose_priors_;

    // the landmark priors that are used to construct the problem
    std::vector<LandmarkPrior> landmark_priors_;

    // the non-Euclidean manifolds that make up the problem
    Manifolds manifolds_;

    // the formulation of the problem (e.g., translation-explicit vs -implicit)
    Formulation formulation_;

    // the preconditioner to use for solving the problem
    Preconditioner preconditioner_;

    // the preconditioner matrices
    PreconditionerMatrices preconditioner_matrices_;

    // the submatrices that are used to construct the data matrix
    CoraDataSubmatrices data_submatrices_;

    // a flag to check if there are any priors
    bool has_priors_ = false;

    // log-barrier weight on scales: adds -scale_reg_weight_ * sum_i log(s_i)
    // to prevent scale collapse in VarPro with ScaledStiefel
    Scalar scale_reg_weight_ = 0.0;

    // a flag to check if any data has been modified since last call to
    // updateProblemData()
    bool problem_data_up_to_date_ = false;
    void checkUpToDate() const
    {
      if (!problem_data_up_to_date_)
      {
        throw std::runtime_error(
            "The data matrix must be constructed before the objective function "
            "can be evaluated. This error may be due to the fact that data has "
            "been modified since the last call to updateProblemData()");
      }
    }

    // function to fill all of the submatrices built from range measurements.
    // Should only be called from updateProblemData()
    void fillRangeSubmatrices();

    // function to fill all of the submatrices built from relative pose
    // measurements. Should only be called from updateProblemData()
    void fillRelPoseSubmatrices();

    // function to construct the rotation connection Laplacian. Should only be
    // called from fillRelPoseSubmatrices()
    void fillRotConnLaplacian();

    /**
     * @brief function to fill in the full data matrix from the *already computed*
     * submatrices. Should only be called from updateProblemData()
     *
     * The data matrix Q is a symmetric block matrix of the form:
     *            dn                r                 n + l
     * __________________________________________________________________
     * |     Lrho + Sigma   |       0         |   T^T * Omega_t * A_t   |  dn
     * |        ****        | Omega_r * D * D |     D * Omega_r * A_r   |  r
     * |        ****        |     ****        |       L_r + L_t         |  n + l
     * _________________________________________________________________
     *
     * We will alternatively write this as:
     *
     * __________________________________________________________________
     * |         Q11        |        0         |         Q13             |  dn
     * |        ****        |       Q22        |         Q23             |  r
     * |        ****        |       ****       |         Q33             |  n + l
     * _________________________________________________________________
     *
     *
     *  where we ignore the lower-triangular section due to symmetry
     *
     *  where we define the matrices as follows:
     *
     *  Lrho = rotation connection Laplacian
     *  Sigma = T^T Omega_t T
     *  T = rel_pose_translation_data_matrix
     *  Omega_t = rel_pose_translation_precision_matrix
     *  Omega_r = range_precision_matrix
     *  D = range_dist_matrix
     *  L_r = A_r^T * Omega_r * A_r
     *  L_t = A_t^T * Omega_t * A_t
     *  A_r = range_incidence_matrix
     *  A_t = rel_pose_incidence_matrix
     *
     */
    void fillDataMatrix();

    void fillImplicitFormulationMatrices();

    /**
     * @brief Form the reduced (Schur complement) system explicitly as a dense
     * matrix:  Q_sc = Qmain_ - TransOffDiagRed_ * M^{-1} * TransOffDiagRed_^T.
     *
     * This is the operator that Formulation::Implicit applies matrix-free; see
     * dataMatrixProduct(). Only used by Formulation::Dense.
     *
     * Costs p^2 doubles of storage and a p-column multi-RHS solve against the
     * Cholesky factor of M, so it is only called when the Dense formulation is
     * actually selected (never from updateProblemData() unconditionally).
     */
    void fillDenseSchurMatrix();

    void updatePreconditioner();

    Matrix dataMatrixProduct(const Matrix &Y) const;

  public:
    Problem(int dim, int relaxation_rank,
            Formulation formulation = Formulation::Explicit,
            Preconditioner preconditioner = Preconditioner::RegularizedCholesky)
        : dim_(dim),
          relaxation_rank_(relaxation_rank),
          formulation_(formulation),
          preconditioner_(preconditioner),
          origin_symbol_(Symbol("O0")),
          manifolds_(Manifolds())
    {
      // relaxation rank must be >= dim
      assert(relaxation_rank >= dim);
      manifolds_.oblique_manifold_ = ObliqueManifold(relaxation_rank, 0);
      manifolds_.stiefel_prod_manifold_ = StiefelProduct(dim, relaxation_rank, 0);
    }

    ~Problem() = default;

    void addPoseVariable(const Symbol &pose_id);
    void addPoseVariable(std::string pose_id)
    {
      addPoseVariable(Symbol(std::move(pose_id)));
    }
    void addPoseVariable(Key pose_key) { addPoseVariable(Symbol(pose_key)); }

    void addLandmarkVariable(const Symbol &landmark_id);
    void addLandmarkVariable(std::string landmark_id)
    {
      addLandmarkVariable(Symbol(std::move(landmark_id)));
    }
    void addLandmarkVariable(Key landmark_key)
    {
      addLandmarkVariable(Symbol(landmark_key));
    }

    void addRangeMeasurement(const RangeMeasurement &range_measurement);
    void
    addRelativePoseMeasurement(const RelativePoseMeasurement &rel_pose_measure);
    void addRelativePoseLandmarkMeasurement(
        const RelativePoseLandmarkMeasurement &rel_pose_landmark_measure);
    void reserveRelativePoseLandmarkMeasurements(size_t n);
    void addPosePrior(const PosePrior &pose_prior);
    void addLandmarkPrior(const LandmarkPrior &landmark_prior);
    inline int getNumPosePriors() const { return pose_priors_.size(); }
    inline int getNumLandmarkPriors() const { return landmark_priors_.size(); }

    // Indexing helpers
    Index getRotationIdx(const Symbol &pose_symbol) const;
    Index getRangeIdx(const SymbolPair &range_symbol_pair) const;
    Index getTranslationIdx(const Symbol &trans_symbol) const;

    // accessing blocks of a matrix corresponding to a given pose or landmark
    Matrix getRotationFromSymbol(const Matrix &Y,
                                 const Symbol &pose_symbol) const;
    Matrix getTranslationFromSymbol(const Matrix &Y,
                                    const Symbol &pose_symbol) const;
    Matrix getBearingFromRangeSymbolPair(const Matrix &Y,
                                         const SymbolPair &range_symbol_pair) const;

    void printProblem() const;

    // function to get read-only references to the data submatrices
    const CoraDataSubmatrices &getDataSubmatrices()
    {
      if (!problem_data_up_to_date_)
      {
        updateProblemData();
      }
      return data_submatrices_;
    }

    // get pose symbols that start with a given character
    std::vector<Symbol> getPoseSymbols(unsigned char chr) const;

    Symbol getOriginSymbol() const { return origin_symbol_; }

    // Get copies of pose and landmark symbol maps
    std::map<Symbol, int> getPoseSymbolMap() const { return pose_symbol_idxs_; }
    std::map<Symbol, int> getLandmarkSymbolMap() const
    {
      return landmark_symbol_idxs_;
    }
    // Get copy of range measurements
    std::vector<RangeMeasurement> getRangeMeasurements() const
    {
      return range_measurements_;
    }

    // Get copy of relative pose measurements
    inline std::vector<RelativePoseMeasurement> getRPMs() const
    {
      return rel_pose_pose_measurements_;
    }

    // Mutable accessor for IRLS / robust-cost weight refresh: callers may
    // overwrite the per-measurement covariance and then call
    // updateProblemData() to rebuild the precompute under the new weights.
    inline std::vector<RelativePoseMeasurement> &getMutableRPMs()
    {
      return rel_pose_pose_measurements_;
    }

    // Same idea, for range measurements.
    inline std::vector<RangeMeasurement> &getMutableRangeMeasurements()
    {
      return range_measurements_;
    }

    // the data matrix that is used to construct the problem
    SparseMatrix data_matrix_;

    // the elements that we will use to compute matrix products in the implicit
    // form
    SparseMatrix Qmain_;
    SparseMatrix TransOffDiagRed_;
    CholFactorPtr LtransCholRed_;
    // M = Q33_red, the (gauge-pinned) translation block that LtransCholRed_
    // factors. Retained so the GPU backend can build a device-resident sparse
    // direct solver instead of round-tripping every product through CHOLMOD.
    SparseMatrix LtransBlockRed_;

    // Sparsity pattern of the M that LtransCholRed_ was *symbolically*
    // factored against (Algorithm 2, line 2). IRLS only rescales measurement
    // precisions, so M's pattern is invariant across outer iterations and the
    // fill-reducing ordering + symbolic factorization can be computed once and
    // reused (line 5); only the numeric factorization has to be redone.
    std::vector<SparseMatrix::StorageIndex> ltrans_pattern_outer_;
    std::vector<SparseMatrix::StorageIndex> ltrans_pattern_inner_;
    bool ltransPatternMatches(const SparseMatrix &M) const;
    void refreshLtransFactorization();

    // The exact (regularized, gauge-pinned) matrix whose Cholesky factor is the
    // preconditioner. Retained so the GPU backend can build an identical
    // device-resident preconditioner via cuDSS -- matching the host
    // preconditioner exactly means convergence is unchanged and only speed
    // differs.
    SparseMatrix precon_matrix_;

    // the most recent minimum eigenvectors computed by LOBPCG for certification
    CertResults last_cert_results_;
    bool last_cert_results_valid_ = false;

    // wall-clock seconds spent inside fillImplicitFormulationMatrices() on the
    // last updateProblemData() call. This covers the three algorithmic
    // precompute steps (block extractions for B = A_c^T Ω C and the
    // Cholesky factor L of C^T Ω C), excluding pyfg parsing and the
    // construction of the data matrix itself.
    double implicit_precompute_time_s_ = 0.0;

    // The explicitly-formed dense Schur complement, populated only when
    // formulation_ == Formulation::Dense. Empty otherwise (and freed as soon
    // as the formulation is switched away from Dense, since it is O(p^2)).
    Matrix Qsc_dense_;
    bool dense_schur_up_to_date_ = false;

    // When false, fillDenseSchurMatrix() is never called automatically; see
    // setHostDenseSchurEnabled().
    bool host_dense_schur_enabled_ = true;

    // wall-clock seconds spent inside the last fillDenseSchurMatrix() call.
    // This is the extra cost the Dense formulation pays *on top of* the
    // implicit precompute (it reuses Qmain_/TransOffDiagRed_/LtransCholRed_).
    double dense_precompute_time_s_ = 0.0;

    void updateProblemData();
    SparseMatrix getDataMatrix();

    // Wall-clock time of just the implicit-formulation precompute step (paper
    // steps: CR(Af), Cholesky(C^T Ω C), B = A_c^T Ω C), as measured during
    // the last updateProblemData() call.
    double getImplicitPrecomputeTimeS() const { return implicit_precompute_time_s_; }

    // Wall-clock time of the last dense Schur formation (0 if the Dense
    // formulation has never been selected).
    double getDensePrecomputeTimeS() const { return dense_precompute_time_s_; }

    // Size in GB that the explicit dense Schur complement occupies (or would
    // occupy). Safe to call before the matrix is formed -- use this to decide
    // whether forming it is affordable.
    double densePrecomputeGB() const
    {
      const double p = static_cast<double>(rotAndRangeMatrixSize());
      return p * p * static_cast<double>(sizeof(Scalar)) / 1e9;
    }

    bool hasDenseSchur() const { return dense_schur_up_to_date_; }

    /**
     * @brief Suppress the host-side O(p^2) Schur formation.
     *
     * The GPU builds Q_sc on device (VarProGPU::formDenseSchurOnDevice), and
     * on the larger problems the host formation costs more than the entire
     * solve that follows it -- so a GPU run that let updateProblemData() build
     * it anyway would pay the very cost the device path exists to remove.
     *
     * With this false, Formulation::Dense is valid only for callers that never
     * touch dataMatrixProduct() on the host: that includes the GPU RTR solver
     * on Stiefel/Oblique, but NOT scaled-Stiefel SfM, whose objective and
     * Euclidean gradient are still evaluated host-side.
     */
    void setHostDenseSchurEnabled(bool enabled) { host_dense_schur_enabled_ = enabled; }
    bool hostDenseSchurEnabled() const { return host_dense_schur_enabled_; }

    // function to perform a separable structure update (in the style of Khosoussi et al.)
    void separableStructureUpdate(Matrix &Y) const;

    // the full size of the full (explicit problem) data matrix
    int getDataMatrixSize() const;

    int getExpectedVariableSize() const;

    Formulation getFormulation() const { return formulation_; }
    inline int dim() const { return dim_; }
    inline int numPoses() const
    {
      return static_cast<int>(pose_symbol_idxs_.size());
    }
    inline int numPosePoseMeasurements() const
    {
      return static_cast<int>(rel_pose_pose_measurements_.size());
    }
    inline int numPoseLandmarkMeasurements() const
    {
      return static_cast<int>(rel_pose_landmark_measurements_.size());
    }
    inline int numPosePriors() const
    {
      return static_cast<int>(pose_priors_.size());
    }
    inline int numLandmarkPriors() const
    {
      return static_cast<int>(landmark_priors_.size());
    }
    inline int numLandmarks() const
    {
      return static_cast<int>(landmark_symbol_idxs_.size());
    }
    inline int numRangeMeasurements() const
    {
      return static_cast<int>(range_measurements_.size());
    }
    inline int numTranslationalStates() const
    {
      return numPoses() + numLandmarks();
    }

    // Offset calculations
    inline int numPosesDim() const { return dim() * numPoses(); }
    inline int rotAndRangeMatrixSize() const
    {
      return numPosesDim() + numRangeMeasurements();
    }

    /*****  Riemannian optimization functions  *******/

    inline size_t getRelaxationRank() const { return relaxation_rank_; }
    Matrix getRandomInitialGuess() const;
    void incrementRank()
    {
      relaxation_rank_++;
      manifolds_.incrementRank();
    }
    void setRank(int r)
    {
      relaxation_rank_ = r;
      manifolds_.setRank(r);
    }
    void setPreconditioner(Preconditioner preconditioner)
    {
      preconditioner_ = preconditioner;
    }
    // Switching *to* Formulation::Dense forms the explicit Schur complement
    // (if the problem data is already built); switching *away* from it frees
    // the O(p^2) matrix immediately, so a sweep that cycles through
    // formulations does not carry the dense allocation into the other runs.
    void setFormulation(Formulation formulation);
    void setScaleRegWeight(Scalar lambda) { scale_reg_weight_ = lambda; }
    Scalar getScaleRegWeight() const { return scale_reg_weight_; }

    // SfM problems have pose-landmark measurements (bearing observations).
    bool isSfmProblem() const { return numPoseLandmarkMeasurements() > 0; }

    // Switch the rotation manifold from St(p,k)^n to (R_{>0} × St(p,k))^n.
    // Call this after all variables have been added (i.e., after parsing) and
    // before any optimization. Only needed for SfM.
    void convertToScaledStiefel() { manifolds_.convertStiefelToScaled(); }

    bool isScaledStiefel() const { return manifolds_.use_scaled_stiefel_; }

    Scalar evaluateObjective(const Matrix &Y) const;
    Matrix Euclidean_gradient(const Matrix &Y) const;
    Matrix Riemannian_gradient(const Matrix &Y) const;
    Matrix Riemannian_gradient(const Matrix &Y, const Matrix &NablaF_Y) const;
    Matrix Riemannian_Hessian_vector_product(const Matrix &Y,
                                             const Matrix &NablaF_Y,
                                             const Matrix &Ydot) const;
    Matrix tangent_space_projection(const Matrix &Y, const Matrix &Ydot) const;
    Matrix precondition(const Matrix &V) const;
    Matrix projectToManifold(const Matrix &A) const;
    Matrix retract(const Matrix &Y, const Matrix &V) const;

    // lean-tnt: faster versions of the TNT kernels (see VARPRO_TNT_LEAN in
    // Solver.cpp). They only handle plain Stiefel with no range measurements;
    // otherwise they just call the normal functions above.
    bool canUseLeanKernels() const;
    // returns f(Y) and also gives back Q*Y (= Euclidean gradient) in QY
    Scalar leanObjective(const Matrix &Y, Matrix &QY) const;
    Matrix leanHessianVectorProduct(const Matrix &Y, const Matrix &NablaF_Y,
                                    const Matrix &Ydot) const;
    Matrix leanRetract(const Matrix &Y, const Matrix &V) const;

    /************** Utilities **********************/

    Matrix getTranslationExplicitSolution(const Matrix &Y) const;

    void checkVariablesAreValid(const Matrix &Y) const;

    /**
     * @brief Given an estimate Y of the problem, this function returns a
     * **translation-explicit** estimate that is aligned to the origin. This
     * function aligns the estimate to the origin by rotating the first dxd block
     * to the identity matrix and offsetting the translational states such that
     * the first translational variable is at the origin.
     *
     * @param Y the estimate to align
     * @return Matrix the aligned estimate
     */
    Matrix alignEstimateToOrigin(const Matrix &Y) const;
  }; // class Problem

} // namespace VarPro
