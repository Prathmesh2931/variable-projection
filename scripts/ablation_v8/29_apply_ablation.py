#!/usr/bin/env python3
"""v8 solver ablation: TNT settings knobs, TNT kernel timers, formulation and
preconditioner options in benchmark_three_way.

  python3 29_apply_ablation.py --check      # only verify the anchors
  python3 29_apply_ablation.py              # apply (backups: <file>.pre_v8)
  python3 29_apply_ablation.py --repo ~/variable-projection

Nothing changes unless an environment variable or a new flag is used:
the default TNT run is bit-for-bit the same as before.

include/VarPro/Solver.h, src/Solver.cpp
  VARPRO_TNT_DELTA0, VARPRO_TNT_MAX_TPCG, VARPRO_TNT_KAPPA, VARPRO_TNT_THETA,
  VARPRO_TNT_ETA1, VARPRO_TNT_ETA2, VARPRO_TNT_ALPHA1, VARPRO_TNT_ALPHA2
                          override TNT's parameters (defaults stay 5/80/0.1/0.8/...)
  VARPRO_TNT_PRECON=none|jacobi
                          no preconditioner, or diag(Q)^-1 on the solver's own
                          variable block (valid for Implicit too)
  VARPRO_PROFILE=1        wall time + call counts of objective, gradient,
                          Hessian-vector product, preconditioner, retraction,
                          separable update; read with VarPro::lastSolverProfile()

src/Problem.cpp
  fixes BlockCholesky with the pinned last translation (upstream throws:
  block sizes sum to 4N for a 4N-1 matrix)

benchmarks/benchmark_three_way.cpp
  --solvers  adds tnt-explicit (Formulation::Explicit), tnt-dense (Formulation::Dense)
             (tnt = Implicit, tnt-varpro = ExplicitVarPro as before)
  --precond  regchol (default) | block | jacobi | none     (TNT runs only; CpuRTR is skipped otherwise)
  --profile  sets VARPRO_PROFILE=1 and ACCEL_VARPRO_PROFILE=1; prints PROFILE lines
  --save-x0 DIR   writes each seed's x0 (3N x p) to DIR/<dataset>_<init>_seed<k>.txt
                  (read by the SE-Sync runner, so all solvers start from the same point)
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import patchlib as P  # noqa: E402

MARK = "v8-ablation"


def write_v8(path: Path, text: str) -> None:
    backup = path.with_name(path.name + ".pre_v8")
    if not backup.exists():
        backup.write_text(path.read_text())
    path.write_text(text)


def edit(path: Path, edits, label: str) -> None:
    """Apply a list of (old, new, count) edits atomically; skip if already applied."""
    text = P.read(path)
    if MARK in text:
        P.info(f"{label}: already applied, skipping")
        return
    for old, new, count in edits:
        n = text.count(old)
        ok = (n == count) if count > 0 else (n >= 1)
        if not ok:
            P.die(f"{label}: anchor found {n} times in {path} (expected "
                  f"{count if count > 0 else '>=1'}).\n---- anchor ----\n{old}\n---------------")
        text = text.replace(old, new)
    if P.CHECK_ONLY:
        P.info(f"{label}: all anchors found (check only)")
        return
    write_v8(path, text)
    P.info(f"{label}: patched {path}")


# --------------------------------------------------------------------------- Solver.h
SOLVER_H = [(
    "  ProblemResult solveProblem(Problem &problem, const Matrix &x0, bool verbose = false);",
    """  // v8-ablation: wall time and call counts of the callbacks TNT invokes during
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

  ProblemResult solveProblem(Problem &problem, const Matrix &x0, bool verbose = false);""",
    1)]

# --------------------------------------------------------------------------- Solver.cpp
SOLVER_CPP = [
    ("#include <cstdlib>\n", "#include <chrono>\n#include <cstdlib>\n#include <iomanip>\n#include <iostream>\n#include <string>\n", 1),
    ("""  namespace
  {
""", """  namespace
  {
    // ---- v8-ablation: kernel timers + TNT knobs --------------------------
    SolverProfile g_prof;

    struct ProfScope
    {
      double *acc = nullptr;
      long *cnt = nullptr;
      std::chrono::steady_clock::time_point t0;
      ProfScope(double &a, long &c)
      {
        if (g_prof.enabled)
        {
          acc = &a;
          cnt = &c;
          t0 = std::chrono::steady_clock::now();
        }
      }
      ~ProfScope()
      {
        if (acc)
        {
          *acc += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
          ++*cnt;
        }
      }
    };
#define VARPRO_PROF(k) ProfScope vp_prof_scope_##k(g_prof.k##_s, g_prof.k##_n)

    bool envKnob(const char *name, double &value)
    {
      const char *s = std::getenv(name);
      if (!s || !*s)
        return false;
      value = std::atof(s);
      return true;
    }
    // ----------------------------------------------------------------------

""", 1),
    ("return problem.evaluateObjective(Y);",
     "VARPRO_PROF(objective);\n        return problem.evaluateObjective(Y);", 1),
    ("NablaF_Y = problem.Euclidean_gradient(Y);",
     "VARPRO_PROF(gradient);\n        NablaF_Y = problem.Euclidean_gradient(Y);", 1),
    ("return problem.Riemannian_Hessian_vector_product(Y, NablaF_Y, Ydot);",
     "VARPRO_PROF(hvp);\n          return problem.Riemannian_Hessian_vector_product(Y, NablaF_Y, Ydot);", 1),
    ("return problem.tangent_space_projection(Y, problem.precondition(Ydot));",
     "VARPRO_PROF(precond);\n        return problem.tangent_space_projection(Y, problem.precondition(Ydot));", 1),
    ("return problem.retract(Y, V);",
     "VARPRO_PROF(retract);\n        return problem.retract(Y, V);", 1),
    ("problem.separableStructureUpdate(Y);",
     "VARPRO_PROF(separable);\n          problem.separableStructureUpdate(Y);", 1),
    ("      params.log_iterates = false;\n", """      params.log_iterates = false;

      // ---- v8-ablation: environment overrides (unset = unchanged defaults) ----
      g_prof = SolverProfile{};
      {
        const char *pe = std::getenv("VARPRO_PROFILE");
        g_prof.enabled = pe && std::string(pe) != "0";
      }
      {
        bool any = false;
        double v;
        if (envKnob("VARPRO_TNT_DELTA0", v)) { params.Delta0 = v; any = true; }
        if (envKnob("VARPRO_TNT_MAX_TPCG", v)) { params.max_TPCG_iterations = static_cast<size_t>(v); any = true; }
        if (envKnob("VARPRO_TNT_KAPPA", v)) { params.kappa_fgr = v; any = true; }
        if (envKnob("VARPRO_TNT_THETA", v)) { params.theta = v; any = true; }
        if (envKnob("VARPRO_TNT_ETA1", v)) { params.eta1 = v; any = true; }
        if (envKnob("VARPRO_TNT_ETA2", v)) { params.eta2 = v; any = true; }
        if (envKnob("VARPRO_TNT_ALPHA1", v)) { params.alpha1 = v; any = true; }
        if (envKnob("VARPRO_TNT_ALPHA2", v)) { params.alpha2 = v; any = true; }
        std::string pc = "problem";
        if (const char *s = std::getenv("VARPRO_TNT_PRECON"))
          pc = s;
        if (pc == "none")
        {
          precon = std::nullopt;
          any = true;
        }
        else if (pc == "jacobi")
        {
          // diag(Q)^-1 restricted to the solver's own variable block: for the
          // marginalized formulations that is the rotation block (Q_RR), so this
          // is valid where Problem::precondition()'s Jacobi is not.
          const Vector d = problem.getDataMatrix().diagonal().head(x0.rows());
          const Vector dinv = d.cwiseMax(1e-12).cwiseInverse();
          precon = [&problem, dinv](const Matrix &Y, const Matrix &Ydot, const Matrix &)
          {
            VARPRO_PROF(precond);
            return problem.tangent_space_projection(Y, Matrix(dinv.asDiagonal() * Ydot));
          };
          any = true;
        }
        else if (pc != "problem" && pc != "default" && !pc.empty())
        {
          throw std::invalid_argument("VARPRO_TNT_PRECON must be none, jacobi or default");
        }
        if (any)
          std::cout << std::defaultfloat << std::setprecision(6) << "[TNT settings] Delta0=" << params.Delta0
                    << " max_tCG=" << params.max_TPCG_iterations << " kappa=" << params.kappa_fgr
                    << " theta=" << params.theta << " eta1=" << params.eta1 << " eta2=" << params.eta2
                    << " alpha1=" << params.alpha1 << " alpha2=" << params.alpha2
                    << " precon=" << pc << std::endl;
      }
      // -------------------------------------------------------------------------
""", 1),
    ("  ProblemResult solveProblem(Problem &problem, const Matrix &x0, bool verbose)\n",
     "  const SolverProfile &lastSolverProfile() { return g_prof; }\n\n"
     "  ProblemResult solveProblem(Problem &problem, const Matrix &x0, bool verbose)\n", 1),
]

# --------------------------------------------------------------------------- Problem.cpp
# Upstream bug: BlockCholesky with the pinned last translation factors a
# (4N-1) matrix but passes block sizes summing to 4N, and throws. Shrink the
# translation block by one, exactly as RegularizedCholesky does.
PROBLEM_CPP = [(
    """      if (pin_last_translation_)
      {
        preconditioner_matrices_.block_chol_factor_ptrs_ =
            getBlockCholeskyFactorization(
""", """      if (pin_last_translation_)
      {
        block_sizes(block_sizes.size() - 1) -= 1; // v8-ablation: pinned translation row removed
        preconditioner_matrices_.block_chol_factor_ptrs_ =
            getBlockCholeskyFactorization(
""", 1)]

# --------------------------------------------------------------------------- three_way
TW = [
    ("#include <VarProGPU/RTRSolver.h>\n", """#include <VarProGPU/RTRSolver.h>

// ---- v8-ablation ---------------------------------------------------------
static std::string g_precond = "regchol"; // regchol | block | jacobi | none
static bool g_profile = false;

static void applyPrecond(VarPro::Problem &prob)
{
  // jacobi/none are applied inside Solver.cpp (VARPRO_TNT_PRECON); the Problem
  // then only builds the cheap Jacobi diagonal, so setup is not charged for a factor.
  const bool in_solver = g_precond == "jacobi" || g_precond == "none";
  setenv("VARPRO_TNT_PRECON", in_solver ? g_precond.c_str() : "default", 1);
  if (g_precond == "block")
    prob.setPreconditioner(VarPro::Preconditioner::BlockCholesky);
  else if (in_solver)
    prob.setPreconditioner(VarPro::Preconditioner::Jacobi);
  else if (g_precond == "regchol")
    prob.setPreconditioner(VarPro::Preconditioner::RegularizedCholesky);
  else
  {
    std::cerr << "--precond must be regchol, block, jacobi or none\\n";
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
""", 1),
    ('  r.name = form == VarPro::Formulation::Implicit ? "TNT(Implicit)" : "TNT(ExplVarPro)";\n',
     '  r.name = "TNT(" + formName(form) + (g_precond == "regchol" ? std::string() : "," + g_precond) + ")";\n', 1),
    # precondition choice before updateProblemData (TNT and CpuRTR runs)
    ("  VarPro::Problem prob = VarPro::parsePyfgTextToProblem(pyfg);\n  auto t0 = Clock::now();\n  prob.updateProblemData();\n",
     "  VarPro::Problem prob = VarPro::parsePyfgTextToProblem(pyfg);\n  applyPrecond(prob);\n  auto t0 = Clock::now();\n  prob.updateProblemData();\n", 0),
    ("  r.stop = tntStatus(res.status);\n", """  r.stop = tntStatus(res.status);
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
""", 1),
    ('    else if (is("--cpurtr-max-outer")) cpurtr_max_outer = std::atoi(argv[++i]);\n',
     '''    else if (is("--cpurtr-max-outer")) cpurtr_max_outer = std::atoi(argv[++i]);
    else if (is("--precond")) g_precond = argv[++i];
    else if (is("--save-x0")) save_x0_dir = argv[++i];
    else if (std::strcmp(argv[i], "--profile") == 0)
    {
      g_profile = true;
      setenv("VARPRO_PROFILE", "1", 1);
      setenv("ACCEL_VARPRO_PROFILE", "1", 1);
    }
''', 1),
    ("  double f_star_given = std::numeric_limits<double>::infinity();\n",
     "  double f_star_given = std::numeric_limits<double>::infinity();\n  std::string save_x0_dir; // v8-ablation\n", 1),
    ("    const double x0_cost_varpro = ref.evaluateObjective(x0);\n", """    const double x0_cost_varpro = ref.evaluateObjective(x0);
    if (!save_x0_dir.empty())
    {
      fs::create_directories(save_x0_dir);
      const std::string xp = (fs::path(save_x0_dir) / (fs::path(dataset_arg).stem().string() + "_" + init +
                                                       "_seed" + std::to_string(seed) + ".txt")).string();
      std::ofstream xo(xp);
      xo << std::setprecision(17) << x0.rows() << ' ' << x0.cols() << '\\n' << x0 << '\\n';
      std::cout << "[x0] saved " << xp << "  referee f(x0) = " << std::setprecision(12)
                << refereeCost(ref, x0) << std::setprecision(6) << "\\n";
    }
""", 1),
    ('    if (wants("tnt-varpro")) collect(runTNT(pyfg, rank, x0, VarPro::Formulation::ExplicitVarPro));\n',
     '''    if (wants("tnt-varpro")) collect(runTNT(pyfg, rank, x0, VarPro::Formulation::ExplicitVarPro));
    if (wants("tnt-explicit")) collect(runTNT(pyfg, rank, x0, VarPro::Formulation::Explicit));
    if (wants("tnt-dense")) collect(runTNT(pyfg, rank, x0, VarPro::Formulation::Dense));
''', 1),
    ('    if (wants("cpurtr")) collect(runCpuRTR(pyfg, rank, x0, cpurtr_max_outer));\n',
     '''    if (wants("cpurtr") && g_precond == "regchol")
      collect(runCpuRTR(pyfg, rank, x0, cpurtr_max_outer));
    else if (wants("cpurtr"))
      std::cerr << "CpuRTR skipped: --precond " << g_precond << " is applied only in TNT\\n";
''', 1),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="~/variable-projection")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    P.CHECK_ONLY = a.check
    repo = P.expand(a.repo)
    edit(repo / "include/VarPro/Solver.h", SOLVER_H, "Solver.h")
    edit(repo / "src/Solver.cpp", SOLVER_CPP, "Solver.cpp")
    edit(repo / "src/Problem.cpp", PROBLEM_CPP, "Problem.cpp")
    edit(repo / "benchmarks/benchmark_three_way.cpp", TW, "benchmark_three_way.cpp")
    print("\nNext: cmake --build build -j  (or your usual build command), then 31_run_ablation.sh")


if __name__ == "__main__":
    main()
