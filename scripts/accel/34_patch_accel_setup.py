#!/usr/bin/env python3
"""Accel setup patch: setup timers + faster preconditioner setup + float option.

Patches the prototype tree AND the copy vendored into ~/variable-projection
(they must be the same file before patching), plus the bridge.

  python3 34_patch_accel_setup.py --check
  python3 34_patch_accel_setup.py
  python3 34_patch_accel_setup.py --proto ~/cora_symforce_foundation/prototypes/sparser_varpro \
                                  --vp ~/variable-projection

Backups: <file>.pre_v9

What it does
------------
1. Timers (only print with ACCEL_VARPRO_PROFILE=1):
     [setup:bridge]  reduced problem vs preconditioner
     [setup:reduced] copy Ac, Qc = Ac^T Ac, B = Ac^T C, bar extraction + check, validate
     [setup:precond] Af, A_bar, M_bar, symmetrize, mu, CHOLMOD analyze, factorize
   The part of "reduced problem" not covered by [setup:reduced] is the graph
   assembly + translation factorization (they live in other prototype files).

2. ACCEL_VARPRO_SETUP_FAST (default 1, set 0 for the old behaviour)
   - skip the (M + M^T)/2 step: A^T A is already symmetric and CHOLMOD / Eigen
     only read one triangle
   - if CHOLMOD is going to be used anyway (ForceCholmod, or
     ACCEL_VARPRO_CHOLMOD_LNZ <= 0 like in our v6 runs), do ONE cholmod_analyze
     with CHOLMOD's default ordering choice (AMD, and METIS only when AMD fills
     badly). Before: an AMD analyze, then always a second METIS analyze.
     Measured on the container (1 thread): METIS analyze costs 22-165 ms and
     only helps on grid3D; the extra AMD analyze is 28 ms on grid3D.

3. ACCEL_VARPRO_PRECOND_FLOAT=1 (default 0): factor and solve the 4N x 4N
   preconditioner in single precision (needs CHOLMOD 5 = SuiteSparse 7, which
   is what Ubuntu 24.04 ships). Only the preconditioner is float, everything
   else stays double. On grid3D in TNT this gave the same iteration counts and
   factor 1.9x / solve 1.8x faster.
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MARK = "accel-setup-v9"
CHECK_ONLY = False


def die(msg):
    print(f"\n[FAIL] {msg}\n", file=sys.stderr)
    sys.exit(1)


def edit(path: Path, edits, label: str, optional=()) -> None:
    """optional: (old, new) pairs that are applied only if old is there
    (e.g. lines that an earlier patch added)."""
    if not path.is_file():
        die(f"{label}: missing file {path}")
    text = path.read_text()
    if MARK in text:
        print(f"[ ok ] {label}: already applied, skipping")
        return
    for old, new in edits:
        n = text.count(old)
        if n != 1:
            die(f"{label}: anchor found {n} times in {path} (expected 1).\n"
                f"Your file differs from the one this patch was written for; send it to me.\n"
                f"---- anchor ----\n{old}\n----------------")
        text = text.replace(old, new, 1)
    for old, new in optional:
        if text.count(old) == 1:
            text = text.replace(old, new, 1)
    if CHECK_ONLY:
        print(f"[ ok ] {label}: anchors found (check only)")
        return
    backup = path.with_name(path.name + ".pre_v9")
    if not backup.exists():
        backup.write_text(path.read_text())
    path.write_text(text)
    print(f"[ ok ] {label}: patched {path}")


HELPERS = """
namespace {
// accel-setup-v9: small helpers for the setup timers and switches
bool setupEnvFlag(const char* name, bool default_value) {
    const char* s = std::getenv(name);
    if (s == nullptr || *s == '\\0') return default_value;
    return std::atoi(s) != 0;
}

// Prints how long each setup step took (only with ACCEL_VARPRO_PROFILE=1).
// lap() prints the time since the previous lap.
struct SetupLapTimer {
    const char* tag;
    bool on;
    std::chrono::steady_clock::time_point last;

    explicit SetupLapTimer(const char* t)
        : tag(t),
          on(setupEnvFlag("ACCEL_VARPRO_PROFILE", false)),
          last(std::chrono::steady_clock::now()) {}

    void lap(const char* what) {
        const auto now = std::chrono::steady_clock::now();
        if (on) {
            std::cout << "[setup:" << tag << "] " << what << " "
                      << std::chrono::duration<double, std::milli>(now - last).count()
                      << " ms" << std::endl;
        }
        last = now;
    }
};
}  // namespace
"""

# ----------------------------------------------------------- preconditioner.cpp
PRECOND = [
    ("#include <algorithm>\n",
     "#include <algorithm>\n#include <chrono>  // accel-setup-v9\n#include <cstdlib>\n#include <iostream>\n"),

    ("namespace cora_symforce {\n",
     "namespace cora_symforce {\n" + HELPERS),

    # solve workspace: remember the dtype of the buffers (double or float)
    ("""        int cols = 0;
        cholmod_dense* B = nullptr;""",
     """        int cols = 0;
        int dtype = CHOLMOD_DOUBLE;  // CHOLMOD_SINGLE for the float factor
        cholmod_dense* B = nullptr;"""),
    ("""    RankSlot& acquire(int nfull, int D) {
        RankSlot& s = slots[D - 3];
        if (s.B == nullptr || s.rows != nfull || s.cols != D) {""",
     """    RankSlot& acquire(int nfull, int D, int dtype = CHOLMOD_DOUBLE) {
        RankSlot& s = slots[D - 3];
        if (s.B == nullptr || s.rows != nfull || s.cols != D || s.dtype != dtype) {"""),
    ("""            s.rows = nfull;
            s.cols = D;
""",
     """            s.rows = nfull;
            s.cols = D;
            s.dtype = dtype;
"""),
    ("""                CHOLMOD_REAL,
                &cm);""",
     """                CHOLMOD_REAL + dtype,  // xtype + dtype (CHOLMOD 5 style)
                &cm);"""),

    # build: timers
    ("""    const SparseMatrix& Ac = problem.Ac;
    const SparseMatrix Af = problem.translation.C * problem.translation.R;
""",
     """    SetupLapTimer timer("precond");
    const SparseMatrix& Ac = problem.Ac;
    const SparseMatrix Af = problem.translation.C * problem.translation.R;
    timer.lap("Af = C*R");
"""),

    # skip the symmetrize
    ("""    A_bar.makeCompressed();

    // M_bar = A_bar^T A_bar (4N x 4N).
    SparseMatrix M_bar = A_bar.transpose() * A_bar;
    SparseMatrix Mt_bar = M_bar.transpose();
    M_bar = M_bar + Mt_bar;
    M_bar *= 0.5;
    M_bar.makeCompressed();
""",
     """    A_bar.makeCompressed();
    timer.lap("A_bar extraction");

    const bool setup_fast = setupEnvFlag("ACCEL_VARPRO_SETUP_FAST", true);
    const bool use_float = setupEnvFlag("ACCEL_VARPRO_PRECOND_FLOAT", false);

    // M_bar = A_bar^T A_bar (4N x 4N).
    SparseMatrix M_bar = A_bar.transpose() * A_bar;
    timer.lap("M_bar = A_bar^T A_bar");
    if (!setup_fast) {
        // A^T A is symmetric already and the factorizations below only read one
        // triangle, so this is only kept to get the old numbers back
        SparseMatrix Mt_bar = M_bar.transpose();
        M_bar = M_bar + Mt_bar;
        M_bar *= 0.5;
    }
    M_bar.makeCompressed();
    timer.lap(setup_fast ? "symmetrize (skipped)" : "symmetrize");
"""),

    ("""        M_bar.coeffRef(i, i) += mu;
    }
    M_bar.makeCompressed();
""",
     """        M_bar.coeffRef(i, i) += mu;
    }
    M_bar.makeCompressed();
    timer.lap("Gershgorin bound + mu");
"""),

    # one analyze + float values
    ("""        holder->factor = cholmod_analyze(&A, &holder->cm);
""",
     """        // ACCEL_VARPRO_PRECOND_FLOAT=1: give CHOLMOD a float copy of the values,
        // then the factor (and the solves) are single precision.
        // The vector has to live until cholmod_factorize is done.
        std::vector<float> M_upper_float;
        if (use_float) {
#if CHOLMOD_MAIN_VERSION >= 5
            M_upper_float.assign(M_upper.valuePtr(), M_upper.valuePtr() + M_upper.nonZeros());
            A.x = M_upper_float.data();
            A.dtype = CHOLMOD_SINGLE;
#else
            throw std::runtime_error(
                "ACCEL_VARPRO_PRECOND_FLOAT=1 needs CHOLMOD 5 (SuiteSparse 7) for single precision.");
#endif
        }

        // If we already know CHOLMOD will be used (ForceCholmod, or the lnz
        // threshold is <= 0 like in our runs), let CHOLMOD pick the ordering in
        // one analyze call. nmethods = 0 is CHOLMOD's default: it tries AMD and
        // only goes to METIS when AMD gives a lot of fill (that is grid3D).
        // Before we always did an AMD analyze and then a METIS analyze.
        const bool one_analyze =
            setup_fast &&
            (backend_mode == SparserSE3PreconditionerBackendMode::ForceCholmod ||
             cholmod_lnz_threshold <= 0);
        if (one_analyze) {
            holder->cm.nmethods = 0;
        }
        holder->factor = cholmod_analyze(&A, &holder->cm);
        timer.lap(one_analyze ? "CHOLMOD analyze (CHOLMOD picks ordering)" : "CHOLMOD analyze (AMD)");
"""),

    ("""            auto metis_holder = std::make_shared<CholmodFactorHolder>();
            metis_holder->cm.method[0].ordering = CHOLMOD_METIS;
            metis_holder->factor = cholmod_analyze(&A, &metis_holder->cm);
            if (metis_holder->factor != nullptr && metis_holder->cm.status == CHOLMOD_OK) {
                holder = std::move(metis_holder);
            }
""",
     """            if (!one_analyze) {
                auto metis_holder = std::make_shared<CholmodFactorHolder>();
                metis_holder->cm.method[0].ordering = CHOLMOD_METIS;
                metis_holder->factor = cholmod_analyze(&A, &metis_holder->cm);
                if (metis_holder->factor != nullptr && metis_holder->cm.status == CHOLMOD_OK) {
                    holder = std::move(metis_holder);
                }
                timer.lap("CHOLMOD analyze (METIS)");
            }
"""),

    ("""            cholmod_factorize(&A, holder->factor, &holder->cm);
""",
     """            cholmod_factorize(&A, holder->factor, &holder->cm);
            timer.lap(use_float ? "CHOLMOD factorize (float)" : "CHOLMOD factorize");
"""),

    ("""            result.cholmod_nnz = static_cast<long long>(holder->cm.lnz);
""",
     """            result.cholmod_nnz = static_cast<long long>(holder->cm.lnz);
            if (timer.on) {
                const int ord = holder->factor->ordering;
                std::cout << "[setup:precond] ordering="
                          << (ord == CHOLMOD_METIS ? "METIS" : (ord == CHOLMOD_AMD ? "AMD" : "other"))
                          << " nnz(L)=" << result.cholmod_nnz
                          << " float=" << (use_float ? 1 : 0) << std::endl;
            }
"""),

    # solve: float or double buffers
    ("""    auto& slot = ws.acquire(nfull, D);

    Eigen::Map<Eigen::MatrixXd> B_map(
        static_cast<double*>(slot.B->x), nfull, D);
    B_map.topRows(nc) =
        Eigen::Map<const PrecondRowMatrix<D>>(rhs.data(), nc, D);
    B_map.bottomRows(nposes).setZero();
""",
     """    // the factor is float when it was built with ACCEL_VARPRO_PRECOND_FLOAT=1
    const bool is_float = precond.cholmod_factor->factor->dtype == CHOLMOD_SINGLE;
    auto& slot = ws.acquire(nfull, D, is_float ? CHOLMOD_SINGLE : CHOLMOD_DOUBLE);

    if (is_float) {
        Eigen::Map<Eigen::MatrixXf> B_map(
            static_cast<float*>(slot.B->x), nfull, D);
        B_map.topRows(nc) =
            Eigen::Map<const PrecondRowMatrix<D>>(rhs.data(), nc, D).template cast<float>();
        B_map.bottomRows(nposes).setZero();
    } else {
        Eigen::Map<Eigen::MatrixXd> B_map(
            static_cast<double*>(slot.B->x), nfull, D);
        B_map.topRows(nc) =
            Eigen::Map<const PrecondRowMatrix<D>>(rhs.data(), nc, D);
        B_map.bottomRows(nposes).setZero();
    }
"""),

    ("""    Eigen::Map<const Eigen::MatrixXd> X_map(
        static_cast<const double*>(slot.X->x), nfull, D);
""",
     """    Eigen::VectorXd out(D * nc);
    if (is_float) {
        Eigen::Map<const Eigen::MatrixXf> Xf_map(
            static_cast<const float*>(slot.X->x), nfull, D);
        if (!Xf_map.allFinite()) {
            throw std::runtime_error(
                "SE3 row-grouped CHOLMOD preconditioner RankD: non-finite solution (float).");
        }
        Eigen::Map<PrecondRowMatrix<D>>(out.data(), nc, D) =
            Xf_map.topRows(nc).template cast<double>();
        return out;
    }

    Eigen::Map<const Eigen::MatrixXd> X_map(
        static_cast<const double*>(slot.X->x), nfull, D);
"""),
    ("""    Eigen::VectorXd out(D * nc);
    Eigen::Map<PrecondRowMatrix<D>>(out.data(), nc, D) = X_map.topRows(nc);
""",
     """    Eigen::Map<PrecondRowMatrix<D>>(out.data(), nc, D) = X_map.topRows(nc);
"""),
]

# the v4 diagnostics line asked cm.method[0] which ordering was used; with one
# analyze that is not the answer any more, the factor itself knows it
PRECOND_OPTIONAL = [
    ("(holder->cm.method[0].ordering == CHOLMOD_METIS",
     "(holder->factor->ordering == CHOLMOD_METIS"),
]

# ----------------------------------------------------------- reduced.cpp
REDUCED = [
    ("#include <chrono>\n",
     "#include <chrono>\n#include <cstdlib>  // accel-setup-v9\n#include <iostream>\n"),
    ("namespace cora_symforce {\n", "namespace cora_symforce {\n" + HELPERS),
    ("""    SparserSE3ReducedProblem problem;

    problem.Ac = assembly.Ac;
""",
     """    SparserSE3ReducedProblem problem;
    SetupLapTimer timer("reduced");

    problem.Ac = assembly.Ac;
"""),
    ("""    problem.translation = translation;
""",
     """    problem.translation = translation;
    timer.lap("copy Ac + translation factor");
"""),
    ("""    problem.Qc.makeCompressed();
""",
     """    problem.Qc.makeCompressed();
    timer.lap("Qc = Ac^T Ac (9N x 9N)");
"""),
    ("""    problem.B.makeCompressed();
""",
     """    problem.B.makeCompressed();
    timer.lap("B = Ac^T C");
"""),
    ("""    problem.B_bar.makeCompressed();
""",
     """    problem.B_bar.makeCompressed();
    timer.lap("Qc_bar, B_bar + Kronecker check");
"""),
    ("""    validateReducedProblem(problem);

    return problem;
}

Eigen::VectorXd solveSparserSE3TranslationMetric(""",
     """    validateReducedProblem(problem);
    timer.lap("validate");

    return problem;
}

Eigen::VectorXd solveSparserSE3TranslationMetric("""),
]

# ----------------------------------------------------------- bridge
BRIDGE = [
    ("""    const auto reduced = glue::buildReducedProblem(in);
    glue::PreconditionerInfo pinfo;
    const auto precon = glue::buildRowGroupedPreconditioner(*reduced, in.rank, &pinfo);
    out.setup_ms = msSince(t_setup);
""",
     """    const auto reduced = glue::buildReducedProblem(in);
    const double reduced_ms = msSince(t_setup);  // accel-setup-v9
    glue::PreconditionerInfo pinfo;
    const auto precon = glue::buildRowGroupedPreconditioner(*reduced, in.rank, &pinfo);
    out.setup_ms = msSince(t_setup);
    if (envInt("ACCEL_VARPRO_PROFILE", 0) != 0)
    {
      // reduced = graph assembly + translation factor + Qc/B (see [setup:reduced])
      std::cout << "[setup:bridge] reduced problem " << reduced_ms << " ms, preconditioner "
                << (out.setup_ms - reduced_ms) << " ms, total " << out.setup_ms << " ms"
                << std::endl;
    }
"""),
]


def main():
    global CHECK_ONLY
    ap = argparse.ArgumentParser()
    ap.add_argument("--proto", default="~/cora_symforce_foundation/prototypes/sparser_varpro")
    ap.add_argument("--vp", default="~/variable-projection")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    CHECK_ONLY = a.check
    proto = Path(a.proto).expanduser()
    vp = Path(a.vp).expanduser()

    names = ["sparser_varpro_se3_preconditioner.cpp", "sparser_varpro_se3_reduced.cpp"]
    trees = [proto / "src", vp / "src/accelerated_varpro"]
    for fn in names:
        a_, b_ = trees[0] / fn, trees[1] / fn
        if not a_.is_file() or not b_.is_file():
            die(f"missing {a_} or {b_}")
        if a_.read_text() != b_.read_text():
            die(f"{a_} and {b_} differ: copy the prototype file over the vendored one first")

    for src in trees:
        print(f"--- {src}")
        edit(src / names[0], PRECOND, "preconditioner.cpp", PRECOND_OPTIONAL)
        edit(src / names[1], REDUCED, "reduced.cpp")

    bridge = vp / "src/accelerated_varpro/AcceleratedVarProBridge.cpp"
    print(f"--- {bridge.parent}")
    text = bridge.read_text() if bridge.is_file() else ""
    if "#include <iostream>" not in text and MARK not in text:
        BRIDGE.insert(0, ("#include <chrono>\n", "#include <chrono>\n#include <iostream>\n"))
    edit(bridge, BRIDGE, "AcceleratedVarProBridge.cpp")

    print("\nDone." if not CHECK_ONLY else "\nCheck done.")
    if not CHECK_ONLY:
        print("Rebuild variable-projection (and the prototype if you build it separately), then e.g.\n"
              "  ACCEL_VARPRO_PROFILE=1 ACCEL_VARPRO_CHOLMOD_LNZ=0 ./build/bin/benchmark_three_way \\\n"
              "      --dataset grid3D.g2o --solvers accel --seeds 1 2>&1 | grep setup")


if __name__ == "__main__":
    main()
