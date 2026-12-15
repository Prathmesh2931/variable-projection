/**
 * sesync_bench: SE-Sync on the same .g2o files and the same starting points as
 * benchmark_three_way (v8 solver ablation).
 *
 *   sesync_bench --g2o parking-garage.g2o --x0 x0/parking-garage_random_seed0.txt \
 *                --f-star 1.262524 --seed 0 --init random --csv sesync.csv \
 *                [--rmax 5] [--threads 4] [--max-tcg N] [--targets 1e-2,1e-4,1e-6]
 *
 * x0 is the 3N x p VarPro rotation block written by `benchmark_three_way
 * --save-x0` (rows 3i..3i+2 = Y_i^T). SE-Sync's Simplified formulation uses
 * Y in R^{p x 3N} with column block i = Y_i, so Y0 = x0^T. The runner prints
 * SE-Sync's objective at Y0 next to the x0 file's referee cost: they must agree
 * (both use the .g2o cost convention) or the poses are not in the same order.
 *
 * Stopping rule matched to VarPro's TNT (Solver.cpp): gradient, preconditioned
 * gradient and step size 1e-6 on VarPro's 1/2-scaled cost, i.e. 2e-6 on
 * SE-Sync's (twice as large) cost; relative decrease 1e-6 (scale free).
 * SE-Sync keeps its own tCG settings (kappa 0.1, theta 0.5, cap 10000,
 * Delta0 1) unless --max-tcg / --kappa / --theta are given.
 *
 * Timing columns: setup_s = SESyncProblem construction (Laplacians, Cholesky,
 * preconditioner); solve_s = RTR at the first rank (r0 = p); verify_s =
 * certificate (LOBPCG) at that rank; total_s = everything incl. any staircase
 * levels. t_gap_eps = setup + first optimization time at which the cost is
 * within eps*max(1,|f*|) of f* (SE-Sync cost, .g2o convention).
 */
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include "SESync/SESync.h"
#include "SESync/SESyncProblem.h"
#include "SESync/SESync_utils.h"

using namespace SESync;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

static double secSince(Clock::time_point t0)
{
  return std::chrono::duration<double>(Clock::now() - t0).count();
}

static Matrix readX0(const std::string &path)
{
  std::ifstream in(path);
  if (!in)
    throw std::runtime_error("cannot open x0 file " + path);
  long rows = 0, cols = 0;
  in >> rows >> cols;
  Matrix X(rows, cols);
  for (long i = 0; i < rows; ++i)
    for (long j = 0; j < cols; ++j)
      if (!(in >> X(i, j)))
        throw std::runtime_error("x0 file truncated: " + path);
  return X;
}

static std::string statusName(SESyncStatus s)
{
  switch (s)
  {
  case GlobalOpt: return "GlobalOpt";
  case SaddlePoint: return "SaddlePoint";
  case EigImprecision: return "EigImprecision";
  case MaxRank: return "MaxRank";
  case ElapsedTime: return "ElapsedTime";
  }
  return "?";
}

int main(int argc, char **argv)
{
  std::string g2o, x0_path, csv_path, init = "random", targets_arg = "1e-2,1e-4,1e-6";
  double f_star = std::numeric_limits<double>::quiet_NaN();
  int seed = 0, rmax = -1, threads = 4;
  long max_tcg = -1;
  double kappa = -1, theta = -1;
  for (int i = 1; i < argc; ++i)
  {
    auto is = [&](const char *f) { return std::strcmp(argv[i], f) == 0 && i + 1 < argc; };
    if (is("--g2o")) g2o = argv[++i];
    else if (is("--x0")) x0_path = argv[++i];
    else if (is("--f-star")) f_star = std::atof(argv[++i]);
    else if (is("--seed")) seed = std::atoi(argv[++i]);
    else if (is("--init")) init = argv[++i];
    else if (is("--csv")) csv_path = argv[++i];
    else if (is("--rmax")) rmax = std::atoi(argv[++i]);
    else if (is("--threads")) threads = std::atoi(argv[++i]);
    else if (is("--max-tcg")) max_tcg = std::atol(argv[++i]);
    else if (is("--kappa")) kappa = std::atof(argv[++i]);
    else if (is("--theta")) theta = std::atof(argv[++i]);
    else if (is("--targets")) targets_arg = argv[++i];
    else { std::cerr << "unknown/incomplete argument: " << argv[i] << "\n"; return 2; }
  }
  if (g2o.empty() || x0_path.empty())
  {
    std::cerr << "usage: sesync_bench --g2o FILE --x0 FILE [--f-star F] [--seed k] [--csv out.csv]\n";
    return 2;
  }
  std::vector<double> targets;
  {
    std::stringstream ss(targets_arg);
    std::string tok;
    while (std::getline(ss, tok, ',')) targets.push_back(std::atof(tok.c_str()));
  }

  size_t num_poses = 0;
  measurements_t meas = read_g2o_file(g2o, num_poses);
  const Matrix x0 = readX0(x0_path);
  const int p = static_cast<int>(x0.cols());
  if (x0.rows() != 3 * static_cast<long>(num_poses))
  {
    std::cerr << "x0 has " << x0.rows() << " rows, expected 3N = " << 3 * num_poses << "\n";
    return 1;
  }

  SESyncOpts opts;
  opts.formulation = Formulation::Simplified;
  opts.preconditioner = Preconditioner::RegularizedCholesky;
  opts.initialization = Initialization::Random; // unused: Y0 is supplied
  opts.r0 = p;
  opts.rmax = rmax > 0 ? std::max(rmax, p) : opts.rmax;
  opts.grad_norm_tol = 2e-6;
  opts.preconditioned_grad_norm_tol = 2e-6;
  opts.stepsize_tol = 1e-6;
  opts.rel_func_decrease_tol = 1e-6;
  opts.max_computation_time = 500;
  opts.num_threads = threads;
  if (max_tcg > 0) opts.max_tCG_iterations = max_tcg;
  if (kappa > 0) opts.STPCG_kappa = kappa;
  if (theta >= 0) opts.STPCG_theta = theta;
  opts.verbose = false;

  const auto t_setup = Clock::now();
  SESyncProblem problem(meas, opts.formulation, opts.projection_factorization,
                        opts.preconditioner, opts.reg_Cholesky_precon_max_condition_number);
  const double setup_s = secSince(t_setup);

  problem.set_relaxation_rank(p);
  const Matrix Y0 = x0.transpose();
  const double f0 = problem.evaluate_objective(Y0);
  std::cout << "[sesync] " << fs::path(g2o).filename().string() << " N=" << num_poses
            << " p=" << p << " seed=" << seed << " SE-Sync f(Y0) = " << std::setprecision(12) << f0
            << "  (must equal benchmark_three_way's referee f(x0) for this seed)\n";

  const auto t_run = Clock::now();
  SESyncResult res = SESync::SESync(problem, opts, Y0);
  const double run_s = secSince(t_run);

  const auto &fv = res.function_values.empty() ? std::vector<Scalar>() : res.function_values[0];
  const auto &tv = res.elapsed_optimization_times.empty() ? std::vector<double>()
                                                          : res.elapsed_optimization_times[0];
  const double solve_s = tv.empty() ? std::numeric_limits<double>::quiet_NaN() : tv.back();
  const double verify_s = res.verification_times.empty() ? 0.0 : res.verification_times[0];
  const int outer = static_cast<int>(fv.size());
  long inner = 0;
  if (!res.Hessian_vector_products.empty())
    inner = std::accumulate(res.Hessian_vector_products[0].begin(),
                            res.Hessian_vector_products[0].end(), 0L);
  const double f_end = fv.empty() ? std::numeric_limits<double>::quiet_NaN() : fv.back();
  const size_t levels = res.function_values.size();

  std::vector<double> tgap;
  for (double e : targets)
  {
    double tg = std::numeric_limits<double>::quiet_NaN();
    if (std::isfinite(f_star))
      for (size_t k = 0; k < std::min(fv.size(), tv.size()); ++k)
        if (fv[k] - f_star <= e * std::max(1.0, std::abs(f_star))) { tg = setup_s + tv[k]; break; }
    tgap.push_back(tg);
  }

  std::cout << std::fixed << std::setprecision(3) << "SE-Sync  setup=" << setup_s
            << " solve(r=" << p << ")=" << solve_s << " verify=" << verify_s
            << " total=" << setup_s + run_s << " outer=" << outer << " inner(HVP)=" << inner
            << " f=" << std::setprecision(9) << f_end << " SDPval=" << res.SDPval
            << " levels=" << levels << " status=" << statusName(res.status) << std::setprecision(3);
  for (size_t k = 0; k < targets.size(); ++k)
    std::cout << std::defaultfloat << " t@" << targets[k] << "=" << std::fixed << tgap[k];
  std::cout << std::endl;

  if (!csv_path.empty())
  {
    const bool fresh = !fs::exists(csv_path) || fs::file_size(csv_path) == 0;
    std::ofstream csv(csv_path, std::ios::app);
    if (fresh)
    {
      csv << "dataset,init,rank,seed,solver,setup_s,solve_s,verify_s,total_s,outer,inner,"
             "cost_r0,sdp_val,f_star,levels,status,f_x0";
      for (double e : targets) csv << ",t_gap_" << e;
      csv << "\n";
    }
    csv << std::setprecision(10) << fs::path(g2o).filename().string() << ',' << init << ',' << p
        << ',' << seed << ",SE-Sync," << setup_s << ',' << solve_s << ',' << verify_s << ','
        << setup_s + run_s << ',' << outer << ',' << inner << ',' << std::setprecision(15) << f_end
        << ',' << res.SDPval << ',' << f_star << ',' << levels << ',' << statusName(res.status)
        << ',' << f0 << std::setprecision(6);
    for (double tg : tgap) csv << ',' << tg;
    csv << "\n";
  }
  return 0;
}
