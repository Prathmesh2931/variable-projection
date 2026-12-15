/** @file
    @brief The main header file for the VARPRO library.

    This file provides the primary interface to the VARPRO library. All
    usage of the library should be done through this file.
*/

#pragma once

#include <VarPro/Problem.h>
#include <VarPro/Types.h>
#include <VarPro/PyfgTextParser.h>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace VarPro
{

  using TntResult = Optimization::Riemannian::TNTResult<Matrix, Scalar>;
  using ProblemResult = TntResult;

  // v8-ablation: wall time and call counts of the callbacks TNT invokes during
  // the most recent solveProblem() (filled only when VARPRO_PROFILE=1).
  struct SolverProfile
  {
    bool enabled = false;
    double objective_s = 0, gradient_s = 0, hvp_s = 0, precond_s = 0, retract_s = 0,
           separable_s = 0;
    long objective_n = 0, gradient_n = 0, hvp_n = 0, precond_n = 0, retract_n = 0,
         separable_n = 0;
  };
  const SolverProfile &lastSolverProfile();

  // lean-tnt: seconds spent building the chol32/chol64 preconditioner inside the
  // last solveProblem() call (0 for the other preconditioners)
  double lastPreconditionerBuildSeconds();

  ProblemResult solveProblem(Problem &problem, const Matrix &x0, bool verbose = false);
  ProblemResult solveProblem(
      Problem &problem, const Matrix &x0,
      const std::optional<InstrumentationFunction> &user_function,
      bool verbose = false);

} // namespace VarPro
