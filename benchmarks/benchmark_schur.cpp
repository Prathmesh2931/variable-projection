/**
 * @file benchmark_schur.cpp
 * @brief Benchmark the matrix-free Schur operator (CPU vs GPU).
 *
 * Reports:
 *   - Preprocessing time (sparse Cholesky + matrix upload)
 *   - Per-apply latency for CPU and GPU implementations
 *   - GPU speedup factor
 *
 * Usage:
 *   ./benchmark_schur [--dataset <path>] [--reps <N>] [--rank <r>]
 *       [--accel] [--warmup <W>] [--x-init <rank5_initK.txt>] [--seed <s>]
 *       [--csv <out.csv>]
 *
 * --accel (v7bench) adds a per-rep microbenchmark (median + IQR) of
 * VarPro's Implicit kernels and AcceleratedVarPro's kernels on the same
 * point Y and the same unit tangent direction V:
 *   varpro.schur_apply      CpuSchurOperator::apply(V)          (Q_s V)
 *   varpro.rhvp             Problem::Riemannian_Hessian_vector_product
 *   varpro.precond_raw      Problem::precondition(V)
 *   varpro.precond_tangent  tangent_space_projection(Y, precondition(V)) (what TNT calls)
 *   accel.normal_op         applySparserSE3ReducedNormalOperatorRowGroupedRankD
 *   accel.rhvp              project + applySparserSE3StiefelRiemannianHessian (what RTR calls)
 *   accel.precond_raw       SparserSE3RowGroupedCholeskyPreconditioner::applyRankD
 *   accel.precond_tangent   project(applyRankD(V))                (what RTR calls)
 * plus operator-consistency checks (least-squares scale + relative residual).
 * Y is the official init (--x-init) or a random point on the manifold.
 */

#include <VarPro/Problem.h>
#include <VarPro/PyfgTextParser.h>
#include <VarPro/Types.h>
#include <VarProGPU/MatrixFreeSchurOperator.h>

#include "accel_micro_common.hpp"
#include "../examples/cpp/experiment_utils.hpp"

#ifdef VARPRO_HAVE_CUDA
#include <VarProGPU/GpuLinearAlgebra.h>
#endif

#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

using Clock = std::chrono::high_resolution_clock;
using Ms    = std::chrono::duration<double, std::milli>;

struct BenchArgs {
  std::string dataset =
      "/home/nikolas/variable-projection/examples/data/pgo/tinyGrid3D/tinyGrid3D.pyfg";
  int reps = 200;
  int rank = 5;
  // v7bench
  bool accel = false;
  int warmup = 10;
  int seed = 0;
  std::string x_init;
  std::string csv;
};

static BenchArgs parseArgs(int argc, char** argv) {
  BenchArgs args;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--dataset") == 0 && i + 1 < argc)
      args.dataset = argv[++i];
    else if (std::strcmp(argv[i], "--reps") == 0 && i + 1 < argc)
      args.reps = std::atoi(argv[++i]);
    else if (std::strcmp(argv[i], "--rank") == 0 && i + 1 < argc)
      args.rank = std::atoi(argv[++i]);
    else if (std::strcmp(argv[i], "--accel") == 0)
      args.accel = true;
    else if (std::strcmp(argv[i], "--warmup") == 0 && i + 1 < argc)
      args.warmup = std::atoi(argv[++i]);
    else if (std::strcmp(argv[i], "--seed") == 0 && i + 1 < argc)
      args.seed = std::atoi(argv[++i]);
    else if (std::strcmp(argv[i], "--x-init") == 0 && i + 1 < argc)
      args.x_init = argv[++i];
    else if (std::strcmp(argv[i], "--csv") == 0 && i + 1 < argc)
      args.csv = argv[++i];
    else {
      std::cerr << "unknown/incomplete argument: " << argv[i] << "\n";
      std::exit(2);
    }
  }
  return args;
}

static void printRow(const std::string& name, double ms_per_op,
                      int p, int r, double speedup = 1.0) {
  std::cout << std::left  << std::setw(28) << name
            << std::right << std::setw(8)  << std::fixed << std::setprecision(3) << ms_per_op << " ms/op"
            << "   p=" << std::setw(6) << p
            << "  r=" << std::setw(3) << r;
  if (speedup > 1.0)
    std::cout << "   speedup=" << std::setprecision(2) << speedup << "×";
  std::cout << "\n";
}

// ---------------------------------------------------------------------------
// v7bench: VarPro vs AcceleratedVarPro per-kernel microbenchmark
// ---------------------------------------------------------------------------
static void runAccelMicro(const BenchArgs& args, VarPro::Problem& prob,
                          const VarProGPU::CpuSchurOperator& cpu_op) {
  using namespace accel_micro;
  namespace glue = VarPro::accel::glue;
  namespace cs = cora_symforce;
  using VarPro::Matrix;

  std::cout << "\n=== v7bench: VarPro vs AcceleratedVarPro kernels ===\n";
  if (!glue::isWired()) {
    std::cerr << "PrototypeGlue is the unwired stub; --accel skipped\n";
    return;
  }
  const int N = static_cast<int>(prob.numPoses());
  const int r = args.rank;
  const int n = static_cast<int>(prob.rotAndRangeMatrixSize());
  if (n != 3 * N) {
    std::cerr << "--accel needs a pure SE(3) pose graph (rotAndRange=" << n
              << ", 3N=" << 3 * N << "); skipped\n";
    return;
  }

  // ---- evaluation point Y and unit tangent direction V (shared by both) ----
  Matrix Y;
  std::string point;
  if (!args.x_init.empty()) {
    Y = prob.projectToManifold(readInitializationFile(args.x_init, prob).topRows(n));
    point = fs::path(args.x_init).filename().string();
  } else {
    std::srand(static_cast<unsigned>(args.seed + 42));
    Y = prob.projectToManifold(Matrix::Random(n, r));
    point = "random_seed" + std::to_string(args.seed);
  }
  std::srand(static_cast<unsigned>(args.seed + 1234));
  Matrix V = prob.tangent_space_projection(Y, Matrix::Random(n, r));
  V /= V.norm();
  const Matrix egrad = prob.Euclidean_gradient(Y);
  std::cout << "point: " << point << "   N=" << N << "  rank=" << r
            << "   f_varpro(Y)=" << std::setprecision(12) << prob.evaluateObjective(Y)
            << std::setprecision(6) << "\n";

  // ---- AcceleratedVarPro objects (setup timed once here; see benchmark_precompute) ----
  auto t0 = std::chrono::steady_clock::now();
  const VarPro::accel::SE3Input in = extractSE3Input(prob, Y);
  auto red = glue::buildReducedProblem(in);
  auto t1 = std::chrono::steady_clock::now();
  glue::PreconditionerInfo pinfo;
  auto pc = glue::buildRowGroupedPreconditioner(*red, r, &pinfo);
  auto t2 = std::chrono::steady_clock::now();
  std::cout << "accel setup: reduce " << Ms(t1 - t0).count() << " ms, precond "
            << Ms(t2 - t1).count() << " ms (backend " << pinfo.backend
            << ", mu=" << pc->regularization << ", cond<=" << pc->condition_number_upper_bound
            << ")\n";

  const Eigen::VectorXd y = glue::packStiefel(Y, N, r);
  const Eigen::VectorXd v = glue::packStiefel(V, N, r);
  const Eigen::VectorXd eg_acc = cs::evaluateSparserSE3ReducedGradientRankD(*red, y, r);
  cs::SparserSE3RowGroupedPreconditionerWorkspace ws;
  ws.resizeRankD(pc->full_row_dimension, r);

  // ---- kernels (each returns its result so it cannot be elided) ----
  auto k_vp_schur = [&]() { return cpu_op.apply(V); };
  auto k_vp_rhvp = [&]() { return prob.Riemannian_Hessian_vector_product(Y, egrad, V); };
  auto k_vp_pre = [&]() { return prob.precondition(V); };
  auto k_vp_pret = [&]() { return prob.tangent_space_projection(Y, prob.precondition(V)); };
  auto k_ac_op = [&]() {
    return cs::applySparserSE3ReducedNormalOperatorRowGroupedRankD(*red, v, r);
  };
  auto k_ac_rhvp = [&]() {
    const Eigen::VectorXd tv = cs::projectSparserSE3StiefelAmbientToTangent(y, v, r);
    return cs::applySparserSE3StiefelRiemannianHessian(*red, y, tv, eg_acc, r, true);
  };
  auto k_ac_pre = [&]() { return pc->applyRankD(v, ws, r); };
  auto k_ac_pret = [&]() {
    return cs::projectSparserSE3StiefelAmbientToTangent(y, pc->applyRankD(v, ws, r), r);
  };

  // ---- consistency checks (untimed) ----
  struct Check { std::string name; double expect, scale, relres; };
  std::vector<Check> checks;
  auto addCheck = [&](const std::string& name, double expect, const Eigen::VectorXd& a,
                      const Eigen::VectorXd& b) {
    auto sr = fitScale(a, b);
    checks.push_back({name, expect, sr.first, sr.second});
  };
  addCheck("euclid_grad varpro/accel", 1.0, glue::packStiefel(egrad, N, r), eg_acc);
  addCheck("schur_op varpro/accel", 2.0, glue::packStiefel(k_vp_schur(), N, r), k_ac_op());
  addCheck("rhvp varpro/accel", 1.0, glue::packStiefel(k_vp_rhvp(), N, r), k_ac_rhvp());
  addCheck("precond_tangent varpro/accel", std::nan(""),
           glue::packStiefel(k_vp_pret(), N, r), k_ac_pret());
  std::cout << "\nconsistency (a = s*b least squares):\n";
  for (const auto& c : checks)
    std::cout << "  " << std::left << std::setw(30) << c.name << std::right
              << " s=" << std::setw(12) << c.scale << " (expect "
              << (std::isnan(c.expect) ? std::string("n/a, different mu/pin")
                                       : std::to_string(c.expect).substr(0, 3))
              << ")  rel.residual=" << c.relres << "\n";

  // ---- timing ----
  std::vector<KernelStats> ks;
  ks.push_back(timeKernel("varpro.schur_apply", args.reps, args.warmup, k_vp_schur));
  ks.push_back(timeKernel("accel.normal_op", args.reps, args.warmup, k_ac_op));
  ks.push_back(timeKernel("varpro.rhvp", args.reps, args.warmup, k_vp_rhvp));
  ks.push_back(timeKernel("accel.rhvp", args.reps, args.warmup, k_ac_rhvp));
  ks.push_back(timeKernel("varpro.precond_raw", args.reps, args.warmup, k_vp_pre));
  ks.push_back(timeKernel("accel.precond_raw", args.reps, args.warmup, k_ac_pre));
  ks.push_back(timeKernel("varpro.precond_tangent", args.reps, args.warmup, k_vp_pret));
  ks.push_back(timeKernel("accel.precond_tangent", args.reps, args.warmup, k_ac_pret));

  std::cout << "\n";
  printHeader(std::cout);
  for (const auto& k : ks) printRow(std::cout, k);
  auto med = [&](const std::string& name) {
    for (const auto& k : ks) if (k.name == name) return k.median_us;
    return std::nan("");
  };
  std::cout << std::setprecision(3)
            << "\nmedian ratio varpro/accel:  schur_op " << med("varpro.schur_apply") / med("accel.normal_op")
            << "   rhvp " << med("varpro.rhvp") / med("accel.rhvp")
            << "   precond_raw " << med("varpro.precond_raw") / med("accel.precond_raw")
            << "   precond_tangent " << med("varpro.precond_tangent") / med("accel.precond_tangent")
            << "\nper inner CG step (rhvp + precond_tangent):  varpro "
            << (med("varpro.rhvp") + med("varpro.precond_tangent")) << " us,  accel "
            << (med("accel.rhvp") + med("accel.precond_tangent")) << " us\n"
            << std::setprecision(6);

  if (!args.csv.empty()) {
    const bool fresh = !fs::exists(args.csv) || fs::file_size(args.csv) == 0;
    std::ofstream out(args.csv, std::ios::app);
    if (fresh)
      out << "dataset,N,rank,point,kernel,reps,median_us,p25_us,p75_us,iqr_us,mean_us,min_us,"
             "accel_backend,accel_mu\n";
    const std::string ds = fs::path(args.dataset).stem().string();
    for (const auto& k : ks)
      out << ds << ',' << N << ',' << r << ',' << point << ',' << k.name << ',' << k.reps << ','
          << k.median_us << ',' << k.p25_us << ',' << k.p75_us << ',' << k.iqr_us() << ','
          << k.mean_us << ',' << k.min_us << ',' << pinfo.backend << ',' << pc->regularization
          << '\n';
    const std::string ck = args.csv + ".checks.csv";
    const bool fresh_ck = !fs::exists(ck) || fs::file_size(ck) == 0;
    std::ofstream oc(ck, std::ios::app);
    if (fresh_ck) oc << "dataset,point,check,expected_scale,scale,rel_residual\n";
    for (const auto& c : checks)
      oc << ds << ',' << point << ',' << c.name << ',' << c.expect << ',' << std::setprecision(12)
         << c.scale << ',' << c.relres << std::setprecision(6) << '\n';
    std::cout << "wrote " << args.csv << " and " << ck << "\n";
  }
}

int main(int argc, char** argv) {
  BenchArgs args = parseArgs(argc, argv);

  if (!fs::exists(args.dataset)) {
    std::cerr << "Dataset not found: " << args.dataset << "\n";
    return 1;
  }

  std::cout << "=== Schur Operator Benchmark ===\n"
            << "Dataset: " << args.dataset << "\n"
            << "Reps: "    << args.reps    << "\n"
            << "Rank: "    << args.rank    << "\n\n";

  // Build problem
  auto t0 = Clock::now();
  VarPro::Problem prob = VarPro::parsePyfgTextToProblem(args.dataset);
  prob.updateProblemData();
  prob.setFormulation(VarPro::Formulation::Implicit);
  prob.setRank(args.rank);
  double build_ms = Ms(Clock::now() - t0).count();
  std::cout << "Problem build:  " << build_ms << " ms\n";

  // Precompute (Cholesky + matrix extraction)
  t0 = Clock::now();
  auto pre = VarProGPU::buildPrecomputeResult(prob);
  double precomp_ms = Ms(Clock::now() - t0).count();
  std::cout << "Preprocessing:  " << precomp_ms << " ms\n";
  std::cout << "p=" << pre.p << "  m=" << pre.m << "  r=" << pre.r << "\n\n";

  // Random input
  VarPro::Matrix X = VarPro::Matrix::Random(pre.p, pre.r);

  // --- CPU benchmark ---
  VarProGPU::CpuSchurOperator cpu_op(pre);

  // Warmup
  for (int i = 0; i < 3; ++i) (void)cpu_op.apply(X);

  t0 = Clock::now();
  for (int i = 0; i < args.reps; ++i) (void)cpu_op.apply(X);
  double cpu_total = Ms(Clock::now() - t0).count();
  double cpu_ms    = cpu_total / args.reps;

  printRow("CPU (matrix-free)", cpu_ms, pre.p, pre.r);

#ifdef VARPRO_HAVE_CUDA
  // --- GPU upload time ---
  VarProGPU::GpuContext ctx;
  t0 = Clock::now();
  VarProGPU::GpuSchurOperator gpu_op(pre, ctx);
  ctx.synchronize();
  double gpu_upload_ms = Ms(Clock::now() - t0).count();
  std::cout << "GPU upload:     " << gpu_upload_ms << " ms\n";

  // GPU warmup
  for (int i = 0; i < 3; ++i) (void)gpu_op.apply(X);
  ctx.synchronize();

  t0 = Clock::now();
  for (int i = 0; i < args.reps; ++i) (void)gpu_op.apply(X);
  ctx.synchronize();
  double gpu_total = Ms(Clock::now() - t0).count();
  double gpu_ms    = gpu_total / args.reps;
  double speedup   = cpu_ms / gpu_ms;

  printRow("GPU (cuSPARSE)", gpu_ms, pre.p, pre.r, speedup);
#else
  std::cout << "GPU benchmark: SKIPPED (no CUDA)\n";
#endif

  // --- Summary ---
  std::cout << "\nSummary\n-------\n";
  std::cout << "CPU ms/op:       " << cpu_ms << "\n";
#ifdef VARPRO_HAVE_CUDA
  std::cout << "GPU ms/op:       " << gpu_ms << "\n";
  std::cout << "GPU speedup:     " << cpu_ms / gpu_ms << "×\n";
  std::cout << "Upload amortized over " << args.reps << " ops: "
            << gpu_upload_ms / args.reps << " ms/op\n";
#endif

  if (args.accel) runAccelMicro(args, prob, cpu_op);

  return 0;
}
