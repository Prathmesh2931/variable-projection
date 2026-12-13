/**
 * @file benchmark_precompute.cpp
 * @brief Time only the implicit-formulation precompute step.
 *
 * Parses each dataset (.pyfg) and calls updateProblemData(), which internally
 * runs fillImplicitFormulationMatrices() and records its wall-clock time as
 * implicit_precompute_time_s_. With --gpu (and a CUDA build) it additionally
 * times the GPU-side upload that converts the CPU precompute into a
 * GpuSchurOperator ready for solving.
 *
 * Output (one tab-separated row per dataset):
 *   <dataset>\t<cpu_precompute_s>\t<gpu_upload_s>\t<wall_s>\t<n_poses>\t<n_landmarks>\t<n_ranges>
 *
 * The gpu_upload_s column is 0 when --gpu is not passed (or CUDA is off).
 *
 * Usage:
 *   ./benchmark_precompute [--gpu] [--rank R] <dataset_or_dir> ...
 *   ./benchmark_precompute --accel [--reps K] [--rank R] <dataset_or_dir> ...   (v7bench)
 *
 * --accel prints a second table (median over K reps, default 5) comparing
 * VarPro's setup with AcceleratedVarPro's setup on the same parsed problem:
 *   <dataset> reps parse_s varpro_update_s varpro_implicit_s varpro_other_s
 *             accel_extract_s accel_reduce_s accel_precond_s accel_total_s backend
 * varpro_update_s   = Problem::updateProblemData() wall (data matrix, LOBPCG
 *                     norm estimate + regularized Cholesky, implicit precompute)
 * varpro_implicit_s = getImplicitPrecomputeTimeS() (B, L_t factor; the paper's
 *                     precompute_s)
 * varpro_other_s    = update - implicit (assembly + preconditioner)
 * accel_*           = Problem -> edge list, buildReducedProblem (L_t, Q_red),
 *                     buildRowGroupedPreconditioner (mu, 4N x 4N factor)
 *
 * A directory argument is auto-resolved to the .pyfg file it contains.
 */

#include <VarPro/Problem.h>
#include <VarPro/PyfgTextParser.h>

#include "accel_micro_common.hpp"

#ifdef VARPRO_HAVE_CUDA
#include <VarProGPU/GpuLinearAlgebra.h>
#include <VarProGPU/MatrixFreeSchurOperator.h>
#endif

#include <chrono>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using Clock = std::chrono::high_resolution_clock;
using Sec   = std::chrono::duration<double>;

static std::string findPyfg(const std::string& path) {
  if (fs::is_regular_file(path) &&
      path.size() >= 5 && path.rfind(".pyfg") == path.size() - 5) return path;
  if (fs::is_directory(path)) {
    for (const auto& e : fs::directory_iterator(path)) {
      if (e.path().extension() == ".pyfg") return e.path().string();
    }
  }
  return "";
}

// ---------------------------------------------------------------------------
// v7bench: VarPro vs AcceleratedVarPro setup, median over reps
// ---------------------------------------------------------------------------
static double medianOf(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return accel_micro::quantileSorted(v, 0.5);
}

static int runAccelPrecompute(const std::vector<std::string>& datasets, int rank, int reps) {
  namespace glue = VarPro::accel::glue;
  if (!glue::isWired()) {
    std::cerr << "PrototypeGlue is the unwired stub; --accel unavailable\n";
    return 1;
  }
  std::cout << "dataset\treps\tparse_s\tvarpro_update_s\tvarpro_implicit_s\tvarpro_other_s"
               "\taccel_extract_s\taccel_reduce_s\taccel_precond_s\taccel_total_s\tbackend\tmu\n";
  int failures = 0;
  for (const auto& arg : datasets) {
    const std::string pyfg = findPyfg(arg);
    if (pyfg.empty()) {
      std::cerr << "skip (no .pyfg): " << arg << "\n";
      ++failures;
      continue;
    }
    try {
      std::vector<double> parse, upd, impl, other, ext, red, pre, tot;
      std::string backend;
      double mu = 0.0;
      for (int k = 0; k < reps; ++k) {
        auto t0 = Clock::now();
        VarPro::Problem prob = VarPro::parsePyfgTextToProblem(pyfg);
        auto t1 = Clock::now();
        prob.updateProblemData();
        auto t2 = Clock::now();
        prob.setFormulation(VarPro::Formulation::Implicit);
        prob.setRank(rank);
        parse.push_back(Sec(t1 - t0).count());
        upd.push_back(Sec(t2 - t1).count());
        impl.push_back(prob.getImplicitPrecomputeTimeS());
        other.push_back(upd.back() - impl.back());

        // Y only fixes the shape; the reduced problem and M_bar do not depend on it.
        const int N = static_cast<int>(prob.numPoses());
        VarPro::Matrix Y = VarPro::Matrix::Zero(3 * N, rank);
        for (int i = 0; i < N; ++i) Y.block(3 * i, 0, 3, 3).setIdentity();

        auto a0 = Clock::now();
        const VarPro::accel::SE3Input in = accel_micro::extractSE3Input(prob, Y);
        auto a1 = Clock::now();
        auto rp = glue::buildReducedProblem(in);
        auto a2 = Clock::now();
        glue::PreconditionerInfo info;
        auto pc = glue::buildRowGroupedPreconditioner(*rp, rank, &info);
        auto a3 = Clock::now();
        ext.push_back(Sec(a1 - a0).count());
        red.push_back(Sec(a2 - a1).count());
        pre.push_back(Sec(a3 - a2).count());
        tot.push_back(Sec(a3 - a0).count());
        backend = info.backend;
        mu = pc->regularization;
      }
      std::cout << fs::path(pyfg).stem().string() << "\t" << reps << "\t" << medianOf(parse)
                << "\t" << medianOf(upd) << "\t" << medianOf(impl) << "\t" << medianOf(other)
                << "\t" << medianOf(ext) << "\t" << medianOf(red) << "\t" << medianOf(pre)
                << "\t" << medianOf(tot) << "\t" << backend << "\t" << mu << "\n"
                << std::flush;
    } catch (const std::exception& e) {
      std::cerr << "error on " << arg << ": " << e.what() << "\n";
      ++failures;
    }
  }
  return failures == 0 ? 0 : 2;
}

int main(int argc, char** argv) {
  bool gpu = false;
  bool accel = false; // v7bench
  int reps = 5;
  int rank = 5;
  std::vector<std::string> datasets;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--gpu") {
      gpu = true;
    } else if (a == "--accel") {
      accel = true;
    } else if (a == "--reps" && i + 1 < argc) {
      reps = std::max(1, std::stoi(argv[++i]));
    } else if (a == "--rank" && i + 1 < argc) {
      rank = std::stoi(argv[++i]);
    } else {
      datasets.push_back(a);
    }
  }
  if (datasets.empty()) {
    std::cerr << "usage: " << argv[0] << " [--gpu] [--rank R] <dataset_or_dir> ...\n";
    return 1;
  }

#ifndef VARPRO_HAVE_CUDA
  if (gpu) {
    std::cerr << "this binary was built without VARPRO_HAVE_CUDA; --gpu is a no-op\n";
    gpu = false;
  }
#endif

#ifdef VARPRO_HAVE_CUDA
  // Construct GpuContext once up-front so its initialisation isn't billed to
  // the first dataset's upload time.
  std::unique_ptr<VarProGPU::GpuContext> gpu_ctx;
  if (gpu) gpu_ctx = std::make_unique<VarProGPU::GpuContext>();
#endif

  if (accel) return runAccelPrecompute(datasets, rank, reps);

  std::cout << "path\tcpu_precompute_s\tgpu_upload_s\twall_s\tposes\tlandmarks\tranges\n";
  int failures = 0;
  for (const auto& arg : datasets) {
    const std::string pyfg = findPyfg(arg);
    if (pyfg.empty()) {
      std::cerr << "skip (no .pyfg): " << arg << "\n";
      ++failures;
      continue;
    }
    try {
      auto t0 = Clock::now();
      VarPro::Problem prob = VarPro::parsePyfgTextToProblem(pyfg);
      prob.updateProblemData();
      const double cpu_precompute_s = prob.getImplicitPrecomputeTimeS();

      double gpu_upload_s = 0.0;
#ifdef VARPRO_HAVE_CUDA
      if (gpu) {
        prob.setFormulation(VarPro::Formulation::Implicit);
        prob.setRank(rank);
        auto tg = Clock::now();
        auto pre = VarProGPU::buildPrecomputeResult(prob);
        VarProGPU::GpuSchurOperator gpu_op(pre, *gpu_ctx);
        gpu_ctx->synchronize();
        gpu_upload_s = Sec(Clock::now() - tg).count();
      }
#endif

      const double wall_s = Sec(Clock::now() - t0).count();
      std::cout << arg << "\t"
                << cpu_precompute_s << "\t"
                << gpu_upload_s << "\t"
                << wall_s << "\t"
                << prob.numPoses() << "\t"
                << prob.numLandmarks() << "\t"
                << prob.numRangeMeasurements() << "\n"
                << std::flush;
    } catch (const std::exception& e) {
      std::cerr << "error on " << arg << ": " << e.what() << "\n";
      ++failures;
    }
  }
  return failures == 0 ? 0 : 2;
}
