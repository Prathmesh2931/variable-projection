/**
 * @file benchmark_solver.cpp
 * @brief End-to-end solver benchmark reproducing paper-style comparisons.
 *
 * Reports (per dataset × formulation × backend):
 *   - Preprocessing time
 *   - Solve time
 *   - Total time
 *   - Number of RTR (outer) iterations
 *   - Number of pTCG (inner) iterations (total)
 *   - Relative speedup over CPU baseline
 *   - Final objective value
 *
 * Usage:
 *   ./benchmark_solver [--dataset <dir>] [--rank <r>] [--seeds <N>]
 *
 * The "dataset" argument can be a .pyfg file or a directory containing one.
 */

#include <VarPro/Problem.h>
#include <VarPro/PyfgTextParser.h>
#include <VarPro/Solver.h>
#include <VarPro/Types.h>
#include <VarPro/AcceleratedVarPro.h>  // AcceleratedVarPro (vendored SPARSER-VarPro SE(3))

#include <Eigen/Dense>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <fstream>
#include <map>
#include <set>
#include <sstream>

#include <VarProGPU/MatrixFreeSchurOperator.h>
#include <VarProGPU/RTRSolver.h>

#ifdef VARPRO_HAVE_CUDA
#include <VarProGPU/GpuLinearAlgebra.h>
#include <VarProGPU/GpuRTRSolver.h>
#endif

#include <chrono>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using Clock = std::chrono::high_resolution_clock;
using Sec   = std::chrono::duration<double>;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

static double now_sec() {
  static auto t0 = Clock::now();
  return Sec(Clock::now() - t0).count();
}

// Convert an SE(3) .g2o file (VERTEX_SE3:QUAT / EDGE_SE3:QUAT with a 6x6
// upper-triangular information matrix in [t, rot] order) to PyFG text, so that
// every solver reads the identical problem through parsePyfgTextToProblem.
// Pose <id> becomes symbol "A<id>"; covariance = information^{-1}, written as
// the 21-entry upper triangle (row-major), which is what readSymmetric expects.
static std::string convertG2oToPyfg(const std::string& g2o_path) {
  std::ifstream in(g2o_path);
  if (!in) throw std::runtime_error("cannot open " + g2o_path);

  std::map<long, std::array<double, 7>> vertices;  // id -> x y z qx qy qz qw
  std::set<long> ids;
  std::ostringstream edges;
  edges.precision(17);
  long n_edges = 0;

  std::string line;
  while (std::getline(in, line)) {
    std::istringstream iss(line);
    std::string tag;
    if (!(iss >> tag)) continue;
    if (tag == "VERTEX_SE3:QUAT") {
      long id; std::array<double, 7> v{};
      if (!(iss >> id)) throw std::runtime_error("bad vertex: " + line);
      for (double& x : v) if (!(iss >> x)) throw std::runtime_error("bad vertex: " + line);
      vertices[id] = v;
      ids.insert(id);
    } else if (tag == "EDGE_SE3:QUAT") {
      long i, j; std::array<double, 7> m{};
      if (!(iss >> i >> j)) throw std::runtime_error("bad edge: " + line);
      for (double& x : m) if (!(iss >> x)) throw std::runtime_error("bad edge: " + line);
      Eigen::Matrix<double, 6, 6> info;
      for (int r = 0; r < 6; ++r)
        for (int c = r; c < 6; ++c) {
          if (!(iss >> info(r, c))) throw std::runtime_error("bad information matrix: " + line);
          info(c, r) = info(r, c);
        }
      const Eigen::Matrix3d omega_tt = info.block<3, 3>(0, 0);
      double tau = omega_tt.trace() / 3.0;
      const double det_tt = omega_tt.determinant();
      if (std::isfinite(det_tt) && std::abs(det_tt) > 1e-18) {
        const double tr_inv_tt = omega_tt.inverse().trace();
        if (tr_inv_tt > 1e-18) tau = 3.0 / tr_inv_tt;
      }

      const Eigen::Matrix3d omega_rr = info.block<3, 3>(3, 3);
      double kappa = omega_rr.trace() / 6.0;
      const double det_rr = omega_rr.determinant();
      if (std::isfinite(det_rr) && std::abs(det_rr) > 1e-18) {
        const double tr_inv_rr = omega_rr.inverse().trace();
        if (tr_inv_rr > 1e-18) kappa = 3.0 / (2.0 * tr_inv_rr);
      }

      if (!(tau > 0.0) || !(kappa > 0.0) || !std::isfinite(tau) || !std::isfinite(kappa))
        throw std::runtime_error("non-positive block precision in information matrix: " + line);

      Eigen::Matrix<double, 6, 6> cov = Eigen::Matrix<double, 6, 6>::Zero();
      cov.block<3, 3>(0, 0) = (1.0 / (2.0 * tau)) * Eigen::Matrix3d::Identity();
      cov.block<3, 3>(3, 3) = (1.0 / (4.0 * kappa)) * Eigen::Matrix3d::Identity();
      edges << "EDGE_SE3:QUAT " << n_edges++ << " A" << i << " A" << j;
      for (double x : m) edges << ' ' << x;
      for (int r = 0; r < 6; ++r)
        for (int c = r; c < 6; ++c) edges << ' ' << 0.5 * (cov(r, c) + cov(c, r));
      edges << '\n';
      ids.insert(i);
      ids.insert(j);
    } else if (tag.rfind("VERTEX_SE2", 0) == 0 || tag.rfind("EDGE_SE2", 0) == 0) {
      throw std::runtime_error("2D .g2o is not supported by this converter: " + g2o_path);
    }
    // FIX / other tags are ignored
  }
  if (n_edges == 0) throw std::runtime_error("no EDGE_SE3:QUAT lines in " + g2o_path);

  const fs::path out_path = fs::temp_directory_path() /
      ("varpro_bench_" + fs::path(g2o_path).stem().string() + ".pyfg");
  std::ofstream out(out_path);
  if (!out) throw std::runtime_error("cannot write " + out_path.string());
  out.precision(17);
  for (long id : ids) {
    const auto it = vertices.find(id);
    const std::array<double, 7> v =
        (it != vertices.end()) ? it->second : std::array<double, 7>{0, 0, 0, 0, 0, 0, 1};
    out << "VERTEX_SE3:QUAT " << id << " A" << id;
    for (double x : v) out << ' ' << x;
    out << '\n';
  }
  out << edges.str();
  std::cout << "Converted " << g2o_path << " -> " << out_path.string() << " ("
            << ids.size() << " poses, " << n_edges << " edges)\n";
  return out_path.string();
}

static bool hasExt(const fs::path& p, const char* ext) { return p.extension() == ext; }

// Accepts a .pyfg file, a .g2o file, or a directory (first .pyfg, else first .g2o).
static std::string findPyfg(const std::string& path) {
  if (fs::is_regular_file(path)) {
    if (hasExt(path, ".pyfg")) return path;
    if (hasExt(path, ".g2o")) return convertG2oToPyfg(path);
    return "";
  }
  if (fs::is_directory(path)) {
    std::vector<fs::path> entries;
    for (const auto& e : fs::directory_iterator(path)) entries.push_back(e.path());
    std::sort(entries.begin(), entries.end());
    for (const auto& p : entries) if (hasExt(p, ".pyfg")) return p.string();
    for (const auto& p : entries) if (hasExt(p, ".g2o")) return convertG2oToPyfg(p.string());
  }
  return "";
}

struct SolveStats {
  std::string backend;
  std::string formulation;
  double preprocess_s;
  double solve_s;
  double total_s;
  int outer_iters;
  int total_inner_iters;
  double final_cost;
  std::string extra_csv = ",,,,,,,";  // AcceleratedVarPro breakdown (empty for others)
};

static void printHeader() {
  std::cout << std::left
            << std::setw(16) << "Backend"
            << std::setw(14) << "Formulation"
            << std::setw(10) << "Prep(s)"
            << std::setw(10) << "Solve(s)"
            << std::setw(10) << "Total(s)"
            << std::setw(8)  << "Outer"
            << std::setw(8)  << "Inner"
            << std::setw(14) << "Final cost"
            << "\n";
  std::cout << std::string(90, '-') << "\n";
}

static void printRow(const SolveStats& s) {
  std::cout << std::fixed << std::setprecision(4)
            << std::left
            << std::setw(16) << s.backend
            << std::setw(14) << s.formulation
            << std::setw(10) << s.preprocess_s
            << std::setw(10) << s.solve_s
            << std::setw(10) << s.total_s
            << std::setw(8)  << s.outer_iters
            << std::setw(8)  << s.total_inner_iters
            << std::setprecision(6) << std::setw(14) << s.final_cost
            << "\n";
}

// ---------------------------------------------------------------------------
// CPU TNT baseline
// ---------------------------------------------------------------------------

static SolveStats runTNT(const std::string& pyfg, int rank,
                          VarPro::Formulation form) {
  SolveStats s;
  s.formulation = (form == VarPro::Formulation::Implicit) ? "Implicit" :
                  (form == VarPro::Formulation::Dense) ? "Dense" :
                  (form == VarPro::Formulation::ExplicitVarPro) ? "VarPro" : "Explicit";
  s.backend = "TNT (CPU)";

  double t_start = now_sec();
  VarPro::Problem prob = VarPro::parsePyfgTextToProblem(pyfg);
  prob.updateProblemData();
  prob.setFormulation(form);
  prob.setRank(rank);
  s.preprocess_s = prob.getImplicitPrecomputeTimeS();

  VarPro::Matrix x0 = prob.getRandomInitialGuess();
  double t_solve = now_sec();
  auto result = VarPro::solveProblem(prob, x0, /*verbose=*/false);
  s.solve_s = now_sec() - t_solve;
  s.total_s = now_sec() - t_start;

  s.outer_iters = static_cast<int>(result.objective_values.size());
  s.total_inner_iters =
      std::accumulate(result.inner_iterations.begin(),
                      result.inner_iterations.end(), 0);
  s.final_cost = result.f;
  return s;
}

// ---------------------------------------------------------------------------
// CPU standalone RTR
// ---------------------------------------------------------------------------

static SolveStats runCpuRTR(const std::string& pyfg, int rank) {
  SolveStats s;
  s.formulation = "Implicit";
  s.backend = "CpuRTR";

  double t_start = now_sec();
  VarPro::Problem prob = VarPro::parsePyfgTextToProblem(pyfg);
  prob.updateProblemData();
  prob.setFormulation(VarPro::Formulation::Implicit);
  prob.setRank(rank);
  s.preprocess_s = prob.getImplicitPrecomputeTimeS();

  VarPro::Matrix x0 = prob.getRandomInitialGuess();
  VarProGPU::RTRParams params;
  params.max_outer_iters = 250;
  params.verbose = false;

  double t_solve = now_sec();
  VarProGPU::CpuRTRSolver solver;
  auto result = solver.solve(prob, x0, params);
  s.solve_s = now_sec() - t_solve;
  s.total_s = now_sec() - t_start;

  s.outer_iters = result.outer_iters;
  s.total_inner_iters =
      std::accumulate(result.inner_iters_per_outer.begin(),
                      result.inner_iters_per_outer.end(), 0);
  s.final_cost = result.f;
  return s;
}

// ---------------------------------------------------------------------------
// AcceleratedVarPro (vendored SPARSER-VarPro SE(3))
// ---------------------------------------------------------------------------

static const char* certLabel(const VarPro::AcceleratedVarProStats& st) {
  if (!st.certificate_ran) return "not_run";
  if (st.certified_so3_optimal) return "SO3_OPT";
  if (st.certified_sdp_optimal) return "SDP_LB";
  return "REJECT";
}

static SolveStats runAcceleratedVarPro(const std::string& pyfg, int rank) {
  SolveStats s;
  s.formulation = "Reduced";
  s.backend = "AccelVarPro";

  double t_start = now_sec();
  VarPro::Problem prob = VarPro::parsePyfgTextToProblem(pyfg);
  prob.updateProblemData();  // needed only for x0 and VarPro's cost evaluation
  prob.setFormulation(VarPro::Formulation::AcceleratedVarPro);
  prob.setRank(rank);

  VarPro::Matrix x0 = prob.getRandomInitialGuess();
  double t_solve = now_sec();
  auto result = VarPro::solveProblem(prob, x0, /*verbose=*/false);
  const double wall = now_sec() - t_solve;
  s.total_s = now_sec() - t_start;

  const auto& st = VarPro::lastAcceleratedVarProStats();
  // Prep = reduced problem + 4N x 4N Kronecker factorization (done inside
  // solveProblem); Solve = everything else in solveProblem (RTR, certificate,
  // translation recovery, VarPro cost evaluation).
  s.preprocess_s = st.setup_ms / 1e3;
  s.solve_s = wall - s.preprocess_s;
  s.outer_iters = st.outer_iterations;
  s.total_inner_iters = st.total_ptcg_iterations;
  s.final_cost = result.f;

  std::ostringstream extra;
  extra.precision(6);
  extra << ',' << st.backend << ',' << st.setup_ms << ',' << st.rtr_ms << ','
        << st.certificate_ms << ',' << st.recovery_ms << ',' << st.lambda_min << ','
        << certLabel(st);
  s.extra_csv = extra.str();

  std::cout << "    accel: backend=" << st.backend << " setup=" << st.setup_ms
            << "ms rtr=" << st.rtr_ms << "ms cert=" << st.certificate_ms
            << "ms recover=" << st.recovery_ms << "ms lambda_min=" << std::scientific
            << st.lambda_min << std::fixed << " cert=" << certLabel(st)
            << " status=" << st.rtr_status << "\n";
  return s;
}

// ---------------------------------------------------------------------------
// GPU RTR
// ---------------------------------------------------------------------------

#ifdef VARPRO_HAVE_CUDA
static SolveStats runGpuRTR(const std::string& pyfg, int rank,
                              VarProGPU::GpuContext& ctx) {
  SolveStats s;
  s.formulation = "Implicit";
  s.backend = "GpuRTR";

  double t_start = now_sec();
  VarPro::Problem prob = VarPro::parsePyfgTextToProblem(pyfg);
  prob.updateProblemData();
  prob.setFormulation(VarPro::Formulation::Implicit);
  prob.setRank(rank);
  auto pre = VarProGPU::buildPrecomputeResult(prob);
  VarProGPU::GpuSchurOperator gpu_op(pre, ctx);
  ctx.synchronize();
  s.preprocess_s = prob.getImplicitPrecomputeTimeS();

  VarPro::Matrix x0 = prob.getRandomInitialGuess();
  VarProGPU::RTRParams params;
  params.max_outer_iters = 250;
  params.verbose = false;

  double t_solve = now_sec();
  VarProGPU::GpuRTRSolver solver(ctx);
  auto result = solver.solve(prob, gpu_op, x0, params);
  ctx.synchronize();
  s.solve_s = now_sec() - t_solve;
  s.total_s = now_sec() - t_start;

  s.outer_iters = result.outer_iters;
  s.total_inner_iters =
      std::accumulate(result.inner_iters_per_outer.begin(),
                      result.inner_iters_per_outer.end(), 0);
  s.final_cost = result.f;
  return s;
}
#endif

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

int main(int argc, char** argv) {
  std::string dataset_arg =
      "/home/nikolas/variable-projection/examples/data/pgo/tinyGrid3D";
  int rank  = 5;
  int seeds = 1;
  bool prep_only = false;
  std::string solvers = "tnt-implicit,tnt-varpro,cpurtr,gpurtr,accel";
  std::string csv_path;

  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--dataset") == 0 && i + 1 < argc)
      dataset_arg = argv[++i];
    else if (std::strcmp(argv[i], "--rank") == 0 && i + 1 < argc)
      rank = std::atoi(argv[++i]);
    else if (std::strcmp(argv[i], "--seeds") == 0 && i + 1 < argc)
      seeds = std::atoi(argv[++i]);
    else if (std::strcmp(argv[i], "--prep-only") == 0)
      prep_only = true;
    else if (std::strcmp(argv[i], "--solvers") == 0 && i + 1 < argc)
      solvers = argv[++i];
    else if (std::strcmp(argv[i], "--csv") == 0 && i + 1 < argc)
      csv_path = argv[++i];
    else if (std::strcmp(argv[i], "--accel-no-cert") == 0)
      setenv("ACCEL_VARPRO_CERTIFY", "0", 1);
  }

  std::string pyfg = findPyfg(dataset_arg);
  if (pyfg.empty()) {
    std::cerr << "No .pyfg or .g2o file found at: " << dataset_arg << "\n";
    return 1;
  }

  if (prep_only) {
    // Just measure the implicit-formulation precompute step (paper steps:
    // CR(Af), Cholesky(C^T Ω C), B = A_c^T Ω C) for the Implicit formulation,
    // skipping the solver. Output: a single line "PREP <seconds>".
    VarPro::Problem prob = VarPro::parsePyfgTextToProblem(pyfg);
    prob.setFormulation(VarPro::Formulation::Implicit);
    prob.setRank(rank);
    prob.updateProblemData();
    std::cout << "PREP " << prob.getImplicitPrecomputeTimeS() << "\n";
    return 0;
  }

  std::cout << "=== End-to-End Solver Benchmark ===\n"
            << "Dataset: " << pyfg << "\n"
            << "Rank:    " << rank  << "\n"
            << "Seeds:   " << seeds << "\n\n";

  printHeader();

  auto wants = [&solvers](const std::string& name) {
    return ("," + solvers + ",").find("," + name + ",") != std::string::npos;
  };

  std::ofstream csv;
  if (!csv_path.empty()) {
    const bool fresh = !fs::exists(csv_path) || fs::file_size(csv_path) == 0;
    csv.open(csv_path, std::ios::app);
    if (fresh)
      csv << "dataset,rank,seed,backend,formulation,prep_s,solve_s,total_s,outer,inner,"
             "final_cost,accel_backend,accel_setup_ms,accel_rtr_ms,accel_cert_ms,"
             "accel_recover_ms,accel_lambda_min,accel_certificate\n";
  }
  const std::string dataset_name = fs::path(dataset_arg).filename().string();

  for (int seed = 0; seed < seeds; ++seed) {
    // Same x0 for every solver: re-seed before each run.
    auto emit = [&](const SolveStats& s) {
      printRow(s);
      if (csv.is_open())
        csv << dataset_name << ',' << rank << ',' << seed << ',' << s.backend << ','
            << s.formulation << ',' << s.preprocess_s << ',' << s.solve_s << ','
            << s.total_s << ',' << s.outer_iters << ',' << s.total_inner_iters << ','
            << std::setprecision(10) << s.final_cost << s.extra_csv << "\n"
            << std::flush;
    };

    // TNT baselines
    if (wants("tnt-implicit")) {
      srand(seed + 42);
      emit(runTNT(pyfg, rank, VarPro::Formulation::Implicit));
    }
    if (wants("tnt-varpro")) {
      srand(seed + 42);
      emit(runTNT(pyfg, rank, VarPro::Formulation::ExplicitVarPro));
    }

    // Standalone CPU RTR
    if (wants("cpurtr")) {
      srand(seed + 42);
      emit(runCpuRTR(pyfg, rank));
    }

    // AcceleratedVarPro
    if (wants("accel")) {
      if (!VarPro::acceleratedVarProAvailable()) {
        std::cout << "(AcceleratedVarPro skipped: PrototypeGlue.cpp not wired yet)\n";
      } else {
        srand(seed + 42);
        emit(runAcceleratedVarPro(pyfg, rank));
      }
    }

    if (wants("gpurtr")) {
#ifdef VARPRO_HAVE_CUDA
      srand(seed + 42);
      VarProGPU::GpuContext ctx;
      emit(runGpuRTR(pyfg, rank, ctx));
#else
      std::cout << "(GPU benchmark skipped: no CUDA)\n";
#endif
    }
  }

  return 0;
}
