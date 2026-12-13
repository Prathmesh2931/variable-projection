/**
 * @file accel_micro_common.hpp
 * @brief Shared helpers for the AcceleratedVarPro microbenchmarks
 * (benchmark_schur.cpp --accel, benchmark_precompute.cpp --accel).
 *
 *  - timeKernel(): warmup + N timed reps, per-rep steady_clock samples,
 *    median / IQR (p25, p75) / mean / min in microseconds.
 *  - extractSE3Input(): VarPro::Problem -> accel::SE3Input, identical to
 *    solveAcceleratedVarPro()'s extraction (kappa = rotPrecision/2,
 *    tau = transPrecision/2). Y0 is taken as given (no gauge fix): every
 *    kernel timed here is invariant under Y -> Y G.
 *
 * Header-only on purpose: it calls into the PrototypeGlue / cora_symforce
 * symbols that libVARPRO.so already exports, so no CMake change is needed.
 */
#pragma once

#include <VarPro/Problem.h>
#include <VarPro/Types.h>

#include "../src/accelerated_varpro/PrototypeGlue.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace accel_micro
{
  using SteadyClock = std::chrono::steady_clock;

  struct KernelStats
  {
    std::string name;
    int reps = 0;
    double median_us = 0, p25_us = 0, p75_us = 0, mean_us = 0, min_us = 0;
    double iqr_us() const { return p75_us - p25_us; }
  };

  inline double quantileSorted(const std::vector<double> &s, double q)
  {
    if (s.empty()) return std::nan("");
    const double pos = q * static_cast<double>(s.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(pos));
    const size_t hi = std::min(lo + 1, s.size() - 1);
    const double w = pos - static_cast<double>(lo);
    return (1.0 - w) * s[lo] + w * s[hi];
  }

  inline KernelStats summarize(const std::string &name, std::vector<double> us)
  {
    KernelStats k;
    k.name = name;
    k.reps = static_cast<int>(us.size());
    if (us.empty()) return k;
    std::sort(us.begin(), us.end());
    k.median_us = quantileSorted(us, 0.5);
    k.p25_us = quantileSorted(us, 0.25);
    k.p75_us = quantileSorted(us, 0.75);
    k.min_us = us.front();
    double s = 0;
    for (double v : us) s += v;
    k.mean_us = s / static_cast<double>(us.size());
    return k;
  }

  /** f must return something with .sum() (Eigen object); the sum goes to a
   * volatile sink so the call cannot be optimised away. */
  template <class F>
  KernelStats timeKernel(const std::string &name, int reps, int warmup, F &&f)
  {
    volatile double sink = 0.0;
    for (int i = 0; i < warmup; ++i) sink = sink + f().sum();
    std::vector<double> us;
    us.reserve(static_cast<size_t>(reps));
    for (int i = 0; i < reps; ++i)
    {
      const auto t0 = SteadyClock::now();
      const auto out = f();
      const auto t1 = SteadyClock::now();
      sink = sink + out.sum();
      us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }
    (void)sink;
    return summarize(name, std::move(us));
  }

  inline void printHeader(std::ostream &os)
  {
    os << std::left << std::setw(30) << "kernel" << std::right << std::setw(8) << "reps"
       << std::setw(12) << "median_us" << std::setw(12) << "p25_us" << std::setw(12)
       << "p75_us" << std::setw(12) << "IQR_us" << std::setw(12) << "mean_us" << std::setw(12)
       << "min_us" << "\n";
  }

  inline void printRow(std::ostream &os, const KernelStats &k)
  {
    os << std::left << std::setw(30) << k.name << std::right << std::setw(8) << k.reps
       << std::fixed << std::setprecision(1) << std::setw(12) << k.median_us << std::setw(12)
       << k.p25_us << std::setw(12) << k.p75_us << std::setw(12) << k.iqr_us() << std::setw(12)
       << k.mean_us << std::setw(12) << k.min_us << std::defaultfloat << "\n";
  }

  /** Same extraction as solveAcceleratedVarPro() (pure SE(3) PGO only). */
  inline VarPro::accel::SE3Input extractSE3Input(const VarPro::Problem &problem,
                                                 const VarPro::Matrix &Y)
  {
    if (problem.dim() != 3)
      throw std::invalid_argument("accel_micro: AcceleratedVarPro is SE(3) only");
    if (problem.numLandmarks() > 0 || problem.numRangeMeasurements() > 0)
      throw std::invalid_argument("accel_micro: pure pose graphs only");
    constexpr double kPrecisionScale = 0.5; // must match AcceleratedVarPro.cpp
    VarPro::accel::SE3Input in;
    in.num_poses = static_cast<int>(problem.numPoses());
    in.rank = static_cast<int>(Y.cols());
    const std::map<VarPro::Symbol, int> pose_idx = problem.getPoseSymbolMap();
    for (const VarPro::RelativePoseMeasurement &m : problem.getRPMs())
    {
      VarPro::accel::SE3Edge e;
      e.i = pose_idx.at(m.first_id);
      e.j = pose_idx.at(m.second_id);
      e.R = m.R;
      e.t = m.t;
      e.kappa = kPrecisionScale * m.getRotPrecision();
      e.tau = kPrecisionScale * m.getTransPrecision();
      in.edges.push_back(e);
    }
    in.Y0 = Y.topRows(3 * in.num_poses);
    return in;
  }

  /** Least-squares scale s minimising ||a - s b|| and the relative residual
   * ||a - s b|| / ||a||. Used to check that two implementations compute the
   * same operator up to the known cost-convention factor. */
  inline std::pair<double, double> fitScale(const Eigen::VectorXd &a, const Eigen::VectorXd &b)
  {
    const double bb = b.squaredNorm();
    const double s = bb > 0 ? a.dot(b) / bb : std::nan("");
    const double an = a.norm();
    return {s, an > 0 ? (a - s * b).norm() / an : std::nan("")};
  }

} // namespace accel_micro
