/**
 * @file benchmark_three_way.cpp
 * @brief Fair head-to-head: TNT (CPU Implicit) vs CpuRTR vs AcceleratedVarPro.
 *
 * Differences from benchmark_solver.cpp (which is left untouched):
 *   - one x0 per seed, built once and handed to every solver (no RNG coupling);
 *   - --init random | odom   (odom = BFS spanning-tree composition of the
 *     relative rotations from pose 0, lifted as [R_i^T, 0]);
 *   - Setup(s) = the full set-up each solver actually needs:
 *       TNT / CpuRTR : Problem::updateProblemData() wall time (data matrix,
 *                      ||D|| LOBPCG, regularized Cholesky, implicit precompute)
 *       Accel        : edge extraction + reduced problem + 4N x 4N factorization
 *     (benchmark_solver.cpp's Prep column only counts the implicit precompute,
 *     and its accel row also pays for an updateProblemData() it never uses);
 *   - Cost = one referee for everybody: VarPro translations t*(Y) via
 *     getTranslationExplicitSolution, then the objective summed as squared
 *     residuals (no Schur-form cancellation);
 *   - time-to-target: first time (setup + solve) each solver's iterate is
 *     within eps * |f*| of f* = best referee cost of that seed, for
 *     eps in --targets (default 1e-2,1e-4,1e-6). Each solver's history is
 *     shifted by (internal final cost - referee final cost) so evaluator bias
 *     does not decide who "reaches" a tight target;
 *   - stop reason per solver; CpuRTR outer cap defaults to 500 (= TNT, Accel).
 *
 * Usage:
 *   benchmark_three_way --dataset <file.pyfg|file.g2o|dir> [--rank 5] [--seeds 5]
 *       [--init random|odom] [--solvers tnt,cpurtr,accel[,tnt-varpro]]
 *       [--csv out.csv] [--accel-no-cert] [--cpurtr-max-outer 500]
 *       [--targets 1e-2,1e-4,1e-6] [--f-star <best known cost>]
 */

#include <VarPro/AcceleratedVarPro.h>
#include <VarPro/Problem.h>
#include <VarPro/PyfgTextParser.h>
#include <VarPro/Solver.h>
#include <VarPro/Types.h>

#include <VarProGPU/MatrixFreeSchurOperator.h>
#include <VarProGPU/RTRSolver.h>

// ---- v8-ablation ---------------------------------------------------------
static std::string g_precond = "regchol"; // regchol | block | jacobi | none
static bool g_profile = false;

static void applyPrecond(VarPro::Problem &prob)
{
  // jacobi/none are applied inside Solver.cpp (VARPRO_TNT_PRECON); the Problem
  // then only builds the cheap Jacobi diagonal, so setup is not charged for a factor.
  // lean-tnt: chol32/chol64 are also built inside Solver.cpp
  const bool in_solver = g_precond == "jacobi" || g_precond == "none" ||
                         g_precond == "chol32" || g_precond == "chol64";
  setenv("VARPRO_TNT_PRECON", in_solver ? g_precond.c_str() : "default", 1);
  if (g_precond == "block")
    prob.setPreconditioner(VarPro::Preconditioner::BlockCholesky);
  else if (in_solver)
    prob.setPreconditioner(VarPro::Preconditioner::Jacobi);
  else if (g_precond == "regchol")
    prob.setPreconditioner(VarPro::Preconditioner::RegularizedCholesky);
  else
  {
    std::cerr << "--precond must be regchol, block, jacobi, none, chol32 or chol64\n";
    std::exit(2);
  }
}

static std::string formName(VarPro::Formulation f)
{
  switch (f)
  {
  case VarPro::Formulation::Explicit: return "Explicit";
  case VarPro::Formulation::ExplicitVarPro: return "ExplVarPro";
  case VarPro::Formulation::Implicit: return "Implicit";
  case VarPro::Formulation::Dense: return "Dense";
  default: return "?";
  }
}
// ---------------------------------------------------------------------------

// v7bench: official SPARSER initializations (inits/rank<p>_init<k>.txt)
#include "../examples/cpp/experiment_utils.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <queue>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using VarPro::Matrix;

static double secSince(Clock::time_point t0)
{
  return std::chrono::duration<double>(Clock::now() - t0).count();
}
static const double kNaN = std::numeric_limits<double>::quiet_NaN();

// ---------------------------------------------------------------------------
// .g2o -> .pyfg, block-wise trace projection (SE-Sync convention, same as
// sparser_varpro_se3_g2o_dataset.cpp):
//   tau   = 3 / tr(Omega_tt^{-1})        (fallback tr(Omega_tt) / 3)
//   kappa = 3 / (2 tr(Omega_rr^{-1}))    (fallback tr(Omega_rr) / 6)
// written as isotropic cov = diag(I/(2 tau), I/(4 kappa)), so VarPro's
// getTransPrecision() = 2 tau and getRotPrecision() = 2 kappa, and VarPro's
// 0.5 tr(X^T Q X) equals the SE-Sync cost  sum kappa||.||^2 + tau||.||^2.
// ---------------------------------------------------------------------------
static double traceOfInverse3(const Eigen::Matrix3d &A, bool &ok)
{
  Eigen::LDLT<Eigen::Matrix3d> ldlt(A);
  ok = ldlt.info() == Eigen::Success && ldlt.isPositive() &&
       (ldlt.vectorD().array() > 0).all();
  if (!ok)
    return 0.0;
  return ldlt.solve(Eigen::Matrix3d::Identity()).trace();
}

static std::string convertG2oToPyfg(const std::string &g2o_path)
{
  std::ifstream in(g2o_path);
  if (!in)
    throw std::runtime_error("cannot open " + g2o_path);
  std::map<long, std::array<double, 7>> vertices;
  std::set<long> ids;
  std::ostringstream edges;
  edges.precision(17);
  long n_edges = 0, n_fallback = 0;
  std::string line;
  while (std::getline(in, line))
  {
    std::istringstream iss(line);
    std::string tag;
    if (!(iss >> tag))
      continue;
    if (tag == "VERTEX_SE3:QUAT")
    {
      long id;
      std::array<double, 7> v{};
      if (!(iss >> id))
        throw std::runtime_error("bad vertex: " + line);
      for (double &x : v)
        if (!(iss >> x))
          throw std::runtime_error("bad vertex: " + line);
      vertices[id] = v;
      ids.insert(id);
    }
    else if (tag == "EDGE_SE3:QUAT")
    {
      long i, j;
      std::array<double, 7> m{};
      if (!(iss >> i >> j))
        throw std::runtime_error("bad edge: " + line);
      for (double &x : m)
        if (!(iss >> x))
          throw std::runtime_error("bad edge: " + line);
      {
        // unit quaternion: VarPro's fromQuat() does not normalize, and a
        // non-unit q gives a non-orthogonal R_ij (Q no longer equals the
        // residual-form objective)
        const double qn = std::sqrt(m[3] * m[3] + m[4] * m[4] + m[5] * m[5] + m[6] * m[6]);
        for (int k = 3; k < 7; ++k) m[k] /= qn;
      }
      Eigen::Matrix<double, 6, 6> I;
      for (int r = 0; r < 6; ++r)
        for (int c = r; c < 6; ++c)
        {
          if (!(iss >> I(r, c)))
            throw std::runtime_error("bad information matrix: " + line);
          I(c, r) = I(r, c);
        }
      bool ok_t = false, ok_r = false;
      const double tr_t = traceOfInverse3(I.topLeftCorner<3, 3>(), ok_t);
      const double tr_r = traceOfInverse3(I.bottomRightCorner<3, 3>(), ok_r);
      const double tau = ok_t ? 3.0 / tr_t : I.topLeftCorner<3, 3>().trace() / 3.0;
      const double kappa = ok_r ? 3.0 / (2.0 * tr_r) : I.bottomRightCorner<3, 3>().trace() / 6.0;
      n_fallback += (!ok_t) + (!ok_r);
      const double ct = 1.0 / (2.0 * tau), cr = 1.0 / (4.0 * kappa);
      edges << "EDGE_SE3:QUAT " << n_edges++ << " A" << i << " A" << j;
      for (double x : m)
        edges << ' ' << x;
      for (int r = 0; r < 6; ++r)
        for (int c = r; c < 6; ++c)
          edges << ' ' << ((r == c) ? (r < 3 ? ct : cr) : 0.0);
      edges << '\n';
      ids.insert(i);
      ids.insert(j);
    }
    else if (tag.rfind("VERTEX_SE2", 0) == 0 || tag.rfind("EDGE_SE2", 0) == 0)
    {
      throw std::runtime_error("2D .g2o not supported: " + g2o_path);
    }
  }
  if (n_edges == 0)
    throw std::runtime_error("no EDGE_SE3:QUAT lines in " + g2o_path);
  const fs::path out_path =
      fs::temp_directory_path() / ("three_way_" + fs::path(g2o_path).stem().string() + ".pyfg");
  std::ofstream out(out_path);
  out.precision(17);
  for (long id : ids)
  {
    const auto it = vertices.find(id);
    const std::array<double, 7> v =
        it != vertices.end() ? it->second : std::array<double, 7>{0, 0, 0, 0, 0, 0, 1};
    out << "VERTEX_SE3:QUAT " << id << " A" << id;
    for (double x : v)
      out << ' ' << x;
    out << '\n';
  }
  out << edges.str();
  std::cout << "Converted " << g2o_path << " -> " << out_path.string() << " (" << ids.size()
            << " poses, " << n_edges << " edges, " << n_fallback << " trace fallbacks)\n";
  return out_path.string();
}

static std::string resolveInput(const std::string &path)
{
  auto ext = [](const fs::path &p) { return p.extension().string(); };
  if (fs::is_regular_file(path))
  {
    if (ext(path) == ".pyfg")
      return path;
    if (ext(path) == ".g2o")
      return convertG2oToPyfg(path);
    return "";
  }
  if (fs::is_directory(path))
  {
    std::vector<fs::path> entries;
    for (const auto &e : fs::directory_iterator(path))
      entries.push_back(e.path());
    std::sort(entries.begin(), entries.end());
    for (const auto &p : entries)
      if (ext(p) == ".pyfg")
        return p.string();
    for (const auto &p : entries)
      if (ext(p) == ".g2o")
        return convertG2oToPyfg(p.string());
  }
  return "";
}

// ---------------------------------------------------------------------------
// Initial guesses (Implicit layout: 3N x p, rows 3i..3i+2 = Y_i = R_i^T lifted)
// ---------------------------------------------------------------------------
static Matrix randomX0(VarPro::Problem &ref, int p, int seed)
{
  std::srand(static_cast<unsigned>(seed + 42));
  return ref.projectToManifold(Matrix::Random(ref.rotAndRangeMatrixSize(), p));
}

static Matrix odomX0(VarPro::Problem &ref, int p)
{
  const int N = ref.numPoses();
  const auto pose_idx = ref.getPoseSymbolMap();
  const auto rpms = ref.getRPMs();
  std::vector<std::vector<std::pair<int, int>>> adj(N); // (neighbour, measurement index)
  for (int k = 0; k < static_cast<int>(rpms.size()); ++k)
  {
    const int i = pose_idx.at(rpms[k].first_id), j = pose_idx.at(rpms[k].second_id);
    adj[i].push_back({j, k});
    adj[j].push_back({i, k});
  }
  std::vector<Eigen::Matrix3d> R(N, Eigen::Matrix3d::Identity());
  std::vector<bool> seen(N, false);
  int n_components = 0;
  for (int root = 0; root < N; ++root)
  {
    if (seen[root])
      continue;
    ++n_components;
    seen[root] = true;
    std::queue<int> q;
    q.push(root);
    while (!q.empty())
    {
      const int u = q.front();
      q.pop();
      for (auto [v, k] : adj[u])
      {
        if (seen[v])
          continue;
        const Eigen::Matrix3d Rij = rpms[k].R;
        const bool forward = pose_idx.at(rpms[k].first_id) == u; // u -> v
        const Eigen::Matrix3d Rv = forward ? Eigen::Matrix3d(R[u] * Rij)
                                           : Eigen::Matrix3d(R[u] * Rij.transpose());
        // project back onto SO(3): long chains accumulate rounding drift
        Eigen::JacobiSVD<Eigen::Matrix3d> svd(Rv, Eigen::ComputeFullU | Eigen::ComputeFullV);
        Eigen::Matrix3d S = Eigen::Matrix3d::Identity();
        S(2, 2) = (svd.matrixU() * svd.matrixV().transpose()).determinant() < 0 ? -1.0 : 1.0;
        R[v] = svd.matrixU() * S * svd.matrixV().transpose();
        seen[v] = true;
        q.push(v);
      }
    }
  }
  if (n_components > 1)
    std::cerr << "[odom] warning: graph has " << n_components << " connected components\n";
  Matrix X = Matrix::Zero(3 * N, p);
  for (int i = 0; i < N; ++i)
    X.block(3 * i, 0, 3, 3) = R[i].transpose();
  // v4: zero columns 4..p are invariant under every solver's gradient,
  // projection and retraction, so a padded start never leaves rank 3.
  // Perturb them and re-project (ODOM_LIFT_EPS=0 restores the padded start).
  const char *lift_env = std::getenv("ODOM_LIFT_EPS");
  const double lift_eps = (lift_env && *lift_env) ? std::atof(lift_env) : 1e-2;
  if (p > 3 && lift_eps > 0.0)
  {
    std::srand(12345u);
    X.rightCols(p - 3) = lift_eps * Matrix::Random(3 * N, p - 3);
    X = ref.projectToManifold(X);
  }
  return X;
}

// ---------------------------------------------------------------------------
// Referee cost: VarPro translations, residual-form sum (0.5 * VarPro precisions)
// ---------------------------------------------------------------------------
static double refereeCost(VarPro::Problem &ref, const Matrix &Xin)
{
  Matrix X = Xin;
  if (X.rows() == ref.rotAndRangeMatrixSize())
    X = ref.getTranslationExplicitSolution(X);
  const auto pose_idx = ref.getPoseSymbolMap();
  const int off = ref.rotAndRangeMatrixSize();
  long double f = 0.0L;
  for (const auto &m : ref.getRPMs())
  {
    const int i = pose_idx.at(m.first_id), j = pose_idx.at(m.second_id);
    const auto Xi = X.middleRows(3 * i, 3);
    const auto Xj = X.middleRows(3 * j, 3);
    f += 0.5L * m.getRotPrecision() * (Xj - m.R.transpose() * Xi).squaredNorm();
    f += 0.5L * m.getTransPrecision() *
         (X.row(off + j) - X.row(off + i) - (Xi.transpose() * m.t).transpose()).squaredNorm();
  }
  return static_cast<double>(f);
}

// ---------------------------------------------------------------------------
// Runs
// ---------------------------------------------------------------------------
struct Run
{
  std::string name;
  double setup_s = 0, solve_s = 0;
  int outer = 0;
  long inner = 0;
  double internal_cost = kNaN, referee_cost = kNaN;
  std::string stop;
  std::vector<double> t; // seconds since start of setup
  std::vector<double> f; // internal objective at t
  std::string accel_line;
  std::string accel_csv = ",,,,,,,,,";
};

static std::string tntStatus(Optimization::Riemannian::TNTStatus s)
{
  using S = Optimization::Riemannian::TNTStatus;
  switch (s)
  {
  case S::Gradient: return "gradient";
  case S::PreconditionedGradient: return "precond_gradient";
  case S::RelativeDecrease: return "relative_decrease";
  case S::Stepsize: return "stepsize";
  case S::TrustRegion: return "trust_region";
  case S::IterationLimit: return "max_iterations";
  case S::ElapsedTime: return "time_limit";
  case S::UserFunction: return "user_function";
  }
  return "?";
}

// Solution of the most recent run, refereed by the caller.
static Matrix g_last_x;

static Matrix padForFormulation(const VarPro::Problem &prob, const Matrix &x0)
{
  if (prob.getExpectedVariableSize() == x0.rows())
    return x0;
  Matrix X = Matrix::Zero(prob.getExpectedVariableSize(), x0.cols());
  X.topRows(x0.rows()) = x0;
  return X;
}

static Run runTNT(const std::string &pyfg, int p, const Matrix &x0, VarPro::Formulation form)
{
  Run r;
  r.name = "TNT(" + formName(form) + (g_precond == "regchol" ? std::string() : "+" + g_precond) + ")";
  VarPro::Problem prob = VarPro::parsePyfgTextToProblem(pyfg);
  applyPrecond(prob);
  auto t0 = Clock::now();
  prob.updateProblemData();
  prob.setFormulation(form);
  prob.setRank(p);
  r.setup_s = secSince(t0);
  auto t1 = Clock::now();
  auto res = VarPro::solveProblem(prob, padForFormulation(prob, x0), false);
  r.solve_s = secSince(t1);
  // lean-tnt: chol32/chol64 build their factor inside solveProblem. Count it as
  // setup (where regchol's factor is) so Total and t@eps stay comparable.
  const double pc_build = VarPro::lastPreconditionerBuildSeconds();
  r.setup_s += pc_build;
  r.solve_s -= pc_build;
  r.outer = static_cast<int>(res.inner_iterations.size());
  r.inner = std::accumulate(res.inner_iterations.begin(), res.inner_iterations.end(), 0L);
  r.internal_cost = res.f;
  r.stop = tntStatus(res.status);
  if (g_profile)
  {
    const auto &pf = VarPro::lastSolverProfile();
    std::ostringstream pl;
    pl.precision(6);
    pl << "PROFILE solver=" << r.name << " setup_s=" << r.setup_s << " solve_s=" << r.solve_s
       << " outer=" << r.outer << " inner=" << r.inner << " objective_s=" << pf.objective_s
       << " objective_n=" << pf.objective_n << " gradient_s=" << pf.gradient_s
       << " gradient_n=" << pf.gradient_n << " hvp_s=" << pf.hvp_s << " hvp_n=" << pf.hvp_n
       << " precond_s=" << pf.precond_s << " precond_n=" << pf.precond_n
       << " retract_s=" << pf.retract_s << " retract_n=" << pf.retract_n
       << " separable_s=" << pf.separable_s << " separable_n=" << pf.separable_n;
    r.accel_line = pl.str();
  }
  for (size_t k = 0; k < std::min(res.time.size(), res.objective_values.size()); ++k)
  {
    r.t.push_back(r.setup_s + res.time[k]);
    r.f.push_back(res.objective_values[k]);
  }
  g_last_x = res.x; // refereeCost() accepts both the 3N and the full 4N layout
  return r;
}

static Run runCpuRTR(const std::string &pyfg, int p, const Matrix &x0, int max_outer)
{
  Run r;
  r.name = "CpuRTR";
  VarPro::Problem prob = VarPro::parsePyfgTextToProblem(pyfg);
  applyPrecond(prob);
  auto t0 = Clock::now();
  prob.updateProblemData();
  prob.setFormulation(VarPro::Formulation::Implicit);
  prob.setRank(p);
  r.setup_s = secSince(t0);
  VarProGPU::RTRParams params;
  params.max_outer_iters = max_outer;
  params.verbose = false;
  auto t1 = Clock::now();
  VarProGPU::CpuRTRSolver solver;
  auto res = solver.solve(prob, x0, params);
  r.solve_s = secSince(t1);
  r.outer = res.outer_iters;
  r.inner = std::accumulate(res.inner_iters_per_outer.begin(), res.inner_iters_per_outer.end(), 0L);
  r.internal_cost = res.f;
  r.stop = res.stop_reason;
  for (size_t k = 0; k < std::min(res.elapsed_times.size(), res.objective_values.size()); ++k)
  {
    r.t.push_back(r.setup_s + res.elapsed_times[k]);
    r.f.push_back(res.objective_values[k]);
  }
  g_last_x = res.x;
  return r;
}

static const char *certLabel(const VarPro::AcceleratedVarProStats &st)
{
  if (!st.certificate_ran) return "not_run";
  if (st.certified_so3_optimal) return "SO3_OPT";
  if (st.certified_sdp_optimal) return "SDP_LB";
  return "REJECT";
}

static Run runAccel(const std::string &pyfg, int p, const Matrix &x0)
{
  Run r;
  r.name = "AccelVarPro";
  VarPro::Problem prob = VarPro::parsePyfgTextToProblem(pyfg);
  prob.setFormulation(VarPro::Formulation::AcceleratedVarPro);
  prob.setRank(p);
  setenv("ACCEL_VARPRO_EVAL", "0", 1); // no updateProblemData() on this path
  auto t1 = Clock::now();
  auto res = VarPro::solveProblem(prob, x0, false);
  const double wall = secSince(t1);
  const auto &st = VarPro::lastAcceleratedVarProStats();
  r.setup_s = (st.extract_ms + st.setup_ms) / 1e3;
  r.solve_s = wall - r.setup_s;
  r.outer = st.outer_iterations;
  r.inner = st.total_ptcg_iterations;
  r.internal_cost = st.internal_cost;
  r.stop = st.rtr_status;

  // iteration_elapsed_ms: cumulative if non-decreasing, else per-iteration durations
  std::vector<double> ms(res.time.begin(), res.time.end());
  for (double &x : ms) x *= 1e3;
  if (!std::is_sorted(ms.begin(), ms.end()))
    std::partial_sum(ms.begin(), ms.end(), ms.begin());
  const size_t n = std::min(ms.size(), res.objective_values.size());
  for (size_t k = 0; k < n; ++k)
  {
    r.t.push_back(r.setup_s + ms[ms.size() - n + k] / 1e3);
    r.f.push_back(res.objective_values[res.objective_values.size() - n + k]);
  }

  std::ostringstream line, csv;
  line.precision(4);
  line << "    accel: backend=" << st.backend << " setup=" << st.setup_ms << "ms rtr=" << st.rtr_ms
       << "ms cert=" << st.certificate_ms << "ms mu=" << std::scientific
       << st.preconditioner_regularization << " cond<=" << st.preconditioner_condition_bound
       << " acc/rej/negcurv=" << st.accepted_steps << "/" << st.rejected_steps << "/"
       << st.negative_curvature_steps << " radius=" << st.final_radius
       << " lambda_min=" << st.lambda_min << " cert=" << certLabel(st)
       << " schur-vs-residual=" << std::abs(st.internal_cost - st.residual_cost) /
                                         std::max(1.0, std::abs(st.residual_cost));
  r.accel_line = line.str();
  csv.precision(10);
  csv << ',' << st.backend << ',' << st.setup_ms << ',' << st.rtr_ms << ',' << st.certificate_ms
      << ',' << st.preconditioner_regularization << ',' << st.rejected_steps << ','
      << st.final_radius << ',' << st.lambda_min << ',' << certLabel(st);
  r.accel_csv = csv.str();
  g_last_x = res.x;
  return r;
}

// ---------------------------------------------------------------------------
int main(int argc, char **argv)
{
  std::string dataset_arg, init = "random", solvers = "tnt,cpurtr,accel", csv_path;
  std::string targets_arg = "1e-2,1e-4,1e-6";
  int rank = 5, seeds = 1, cpurtr_max_outer = 500;
  double f_star_given = std::numeric_limits<double>::infinity();
  std::string save_x0_dir; // v8-ablation
  std::string init_dir, init_file; // v7bench
  for (int i = 1; i < argc; ++i)
  {
    auto is = [&](const char *f) { return std::strcmp(argv[i], f) == 0 && i + 1 < argc; };
    if (is("--dataset")) dataset_arg = argv[++i];
    else if (is("--rank")) rank = std::atoi(argv[++i]);
    else if (is("--seeds")) seeds = std::atoi(argv[++i]);
    else if (is("--init")) init = argv[++i];
    else if (is("--init-dir")) init_dir = argv[++i];
    else if (is("--init-file")) { init_file = argv[++i]; init = "file"; }
    else if (is("--solvers")) solvers = argv[++i];
    else if (is("--csv")) csv_path = argv[++i];
    else if (is("--targets")) targets_arg = argv[++i];
    else if (is("--f-star")) f_star_given = std::atof(argv[++i]);
    else if (is("--cpurtr-max-outer")) cpurtr_max_outer = std::atoi(argv[++i]);
    else if (is("--precond")) g_precond = argv[++i];
    else if (is("--save-x0")) save_x0_dir = argv[++i];
    else if (std::strcmp(argv[i], "--profile") == 0)
    {
      g_profile = true;
      setenv("VARPRO_PROFILE", "1", 1);
      setenv("ACCEL_VARPRO_PROFILE", "1", 1);
    }
    else if (std::strcmp(argv[i], "--accel-no-cert") == 0) setenv("ACCEL_VARPRO_CERTIFY", "0", 1);
    else { std::cerr << "unknown/incomplete argument: " << argv[i] << "\n"; return 2; }
  }
  if (init != "random" && init != "odom" && init != "official" && init != "file")
  { std::cerr << "--init must be random, odom or official (or use --init-file)\n"; return 2; }
  const std::string pyfg = resolveInput(dataset_arg);
  if (pyfg.empty()) { std::cerr << "No .pyfg or .g2o found at: " << dataset_arg << "\n"; return 1; }
  if (init == "official" && init_dir.empty())
    init_dir = (fs::path(pyfg).parent_path() / "inits").string();
  if (init == "file") seeds = 1;
  // seed k (0-based) -> <init_dir>/rank<p>_init<k+1>.txt, exactly paper_experiments' naming
  auto initPathFor = [&](int seed) -> std::string {
    if (init == "file") return init_file;
    return (fs::path(init_dir) / ("rank" + std::to_string(rank) + "_init" +
                                  std::to_string(seed + 1) + ".txt")).string();
  };
  if (init == "official" || init == "file")
    for (int s = 0; s < seeds; ++s)
      if (!fs::exists(initPathFor(s)))
      { std::cerr << "missing initialization file: " << initPathFor(s) << "\n"; return 1; }

  std::vector<double> targets;
  {
    std::stringstream ss(targets_arg);
    std::string tok;
    while (std::getline(ss, tok, ',')) targets.push_back(std::atof(tok.c_str()));
  }
  auto wants = [&](const std::string &s) {
    return ("," + solvers + ",").find("," + s + ",") != std::string::npos;
  };
  if (wants("accel") && !VarPro::acceleratedVarProAvailable())
  {
    std::cerr << "AcceleratedVarPro glue not wired; dropping it\n";
  }

  // Referee / x0 problem (Implicit, fully built once, outside every timer)
  VarPro::Problem ref = VarPro::parsePyfgTextToProblem(pyfg);
  ref.updateProblemData();
  ref.setFormulation(VarPro::Formulation::Implicit);
  ref.setRank(rank);

  const std::string dataset_name = fs::path(dataset_arg).filename().string();
  std::cout << "=== Three-way benchmark ===\nDataset: " << pyfg << "\nN=" << ref.numPoses()
            << " M=" << ref.numPosePoseMeasurements() << " rank=" << rank << " seeds=" << seeds
            << " init=" << init << "\n";

  std::ofstream csv;
  if (!csv_path.empty())
  {
    const bool fresh = !fs::exists(csv_path) || fs::file_size(csv_path) == 0;
    csv.open(csv_path, std::ios::app);
    if (fresh)
    {
      csv << "dataset,init,rank,seed,solver,setup_s,solve_s,total_s,outer,inner,internal_cost,"
             "referee_cost,f_star,stop";
      for (double e : targets) csv << ",t_gap_" << e;
      csv << ",accel_backend,accel_setup_ms,accel_rtr_ms,accel_cert_ms,accel_mu,accel_rejected,"
             "accel_final_radius,accel_lambda_min,accel_certificate,"
             "init_file,x0_cost_varpro,n_costs\n";
    }
  }

  for (int seed = 0; seed < seeds; ++seed)
  {
    const bool from_file = (init == "official" || init == "file");
    const std::string init_label = from_file ? fs::path(initPathFor(seed)).filename().string()
                                             : std::string("-");
    // readInitializationFile() needs rank + formulation set on `ref` (done above);
    // for Implicit it returns the 3N x p rotation block, rows 3i..3i+2 = R_i^T.
    const Matrix x0 = from_file ? ref.projectToManifold(readInitializationFile(initPathFor(seed), ref))
                      : (init == "odom") ? odomX0(ref, rank) : randomX0(ref, rank, seed);
    // VarPro's own objective at x0, same convention as results.json "costs"[0]
    const double x0_cost_varpro = ref.evaluateObjective(x0);
    if (!save_x0_dir.empty())
    {
      fs::create_directories(save_x0_dir);
      const std::string xp = (fs::path(save_x0_dir) / (fs::path(dataset_arg).stem().string() + "_" + init +
                                                       "_seed" + std::to_string(seed) + ".txt")).string();
      std::ofstream xo(xp);
      xo << std::setprecision(17) << x0.rows() << ' ' << x0.cols() << '\n' << x0 << '\n';
      std::cout << "[x0] saved " << xp << "  referee f(x0) = " << std::setprecision(12)
                << refereeCost(ref, x0) << std::setprecision(6) << "\n";
    }
    if (from_file)
      std::cout << "\n[init] " << initPathFor(seed) << "  VarPro f(x0) = "
                << std::setprecision(12) << x0_cost_varpro << std::setprecision(6) << "\n";
    std::cout << "\n--- seed " << seed << "  f(x0) = " << std::setprecision(10)
              << refereeCost(ref, x0) << "\n";

    std::vector<Run> runs;
    auto collect = [&](Run r) {
      try { r.referee_cost = refereeCost(ref, g_last_x);
      if (const char* sf = std::getenv("ACCEL_SAVE_SOL_FILE"); sf && *sf && r.name == "AccelVarPro") {
        Matrix Xf = (g_last_x.rows() == ref.rotAndRangeMatrixSize()) ? ref.getTranslationExplicitSolution(g_last_x) : g_last_x;
        std::ofstream out(sf); out << std::setprecision(17) << Xf << "\n";
      } }
      catch (const std::exception &e) { std::cerr << "referee failed: " << e.what() << "\n"; }
      runs.push_back(std::move(r));
    };
    if (wants("tnt")) collect(runTNT(pyfg, rank, x0, VarPro::Formulation::Implicit));
    if (wants("tnt-varpro")) collect(runTNT(pyfg, rank, x0, VarPro::Formulation::ExplicitVarPro));
    if (wants("tnt-explicit")) collect(runTNT(pyfg, rank, x0, VarPro::Formulation::Explicit));
    if (wants("tnt-dense")) collect(runTNT(pyfg, rank, x0, VarPro::Formulation::Dense));
    if (wants("cpurtr") && g_precond == "regchol")
      collect(runCpuRTR(pyfg, rank, x0, cpurtr_max_outer));
    else if (wants("cpurtr"))
      std::cerr << "CpuRTR skipped: --precond " << g_precond << " is applied only in TNT\n";
    if (wants("accel") && VarPro::acceleratedVarProAvailable()) collect(runAccel(pyfg, rank, x0));

    double f_star = f_star_given; // e.g. best known optimum, for single-solver sweeps
    for (const Run &r : runs)
      if (std::isfinite(r.referee_cost)) f_star = std::min(f_star, r.referee_cost);

    std::cout << std::left << std::setw(16) << "Solver" << std::setw(9) << "Setup(s)"
              << std::setw(9) << "Solve(s)" << std::setw(9) << "Total(s)" << std::setw(7)
              << "Outer" << std::setw(8) << "Inner" << std::setw(20) << "Cost(referee)"
              << std::setw(11) << "rel.gap";
    for (double e : targets) { std::ostringstream h; h << "t@" << e; std::cout << std::setw(10) << h.str(); }
    std::cout << "Stop\n" << std::string(130, '-') << "\n";

    for (const Run &r : runs)
    {
      // shift internal history so its final value equals the referee value
      const double shift = (std::isfinite(r.referee_cost) && std::isfinite(r.internal_cost))
                               ? r.internal_cost - r.referee_cost : 0.0;
      std::vector<double> tgap;
      for (double e : targets)
      {
        double tg = kNaN;
        for (size_t k = 0; k < r.f.size(); ++k)
          if (r.f[k] - shift - f_star <= e * std::max(1.0, std::abs(f_star))) { tg = r.t[k]; break; }
        tgap.push_back(tg);
      }
      const double gap = (r.referee_cost - f_star) / std::max(1.0, std::abs(f_star));
      std::cout << std::fixed << std::setprecision(3) << std::left << std::setw(16) << r.name
                << std::setw(9) << r.setup_s << std::setw(9) << r.solve_s << std::setw(9)
                << r.setup_s + r.solve_s << std::setw(7) << r.outer << std::setw(8) << r.inner
                << std::setprecision(9) << std::setw(20) << r.referee_cost << std::scientific
                << std::setprecision(1) << std::setw(11) << gap << std::fixed
                << std::setprecision(3);
      for (double tg : tgap)
      {
        std::ostringstream c;
        if (std::isfinite(tg)) c << std::fixed << std::setprecision(3) << tg; else c << "-";
        std::cout << std::setw(10) << c.str();
      }
      std::cout << r.stop << "\n";
      if (!r.accel_line.empty()) std::cout << r.accel_line << "\n";
      if (csv.is_open())
      {
        csv << std::setprecision(10) << dataset_name << ',' << init << ',' << rank << ',' << seed
            << ',' << r.name << ',' << r.setup_s << ',' << r.solve_s << ','
            << r.setup_s + r.solve_s << ',' << r.outer << ',' << r.inner << ','
            << std::setprecision(15) << r.internal_cost << ',' << r.referee_cost << ',' << f_star
            << ',' << r.stop << std::setprecision(6);
        for (double tg : tgap) csv << ',' << tg;
        csv << r.accel_csv << ',' << init_label << ',' << std::setprecision(15)
            << x0_cost_varpro << ',' << r.f.size() << std::setprecision(6) << '\n' << std::flush;
      }
    }
  }
  return 0;
}
