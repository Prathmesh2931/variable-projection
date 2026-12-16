#!/usr/bin/env python3
"""Build the 2-page report for Nick from the v8 and v9 result folders.

  python3 37_make_nick_report.py \
      --v8 ~/variable-projection/results/ablation_20261215_223325 \
      --v9 ~/variable-projection/results/v9_20261216_033952 \
      --out nick_report            # writes nick_report.tex (+ .pdf if pdflatex is there)

Table 1 follows the CPU table of the SPARSER paper:
  runtime t@1e-6 (setup included) for Explicit ("Original"), ExplicitVarPro
  ("Original + VP"), Implicit (= the paper's method, TNT), TNT lean and Accel v9,
  then iterations and improvement factors (X / Accel v9).
  Explicit and ExplicitVarPro come from the v8 run (same x0 per seed, same stop
  rule, same binary except the v9 patches, which are off by default).
Table 2 is the time breakdown from the 1-seed profile runs of v9 (R_T0, R_T1, R_A1):
  setup (and, for Accel, analyze / factorize), HVP and preconditioner calls and
  ms per call, outer-loop overhead, and the regularizer mu.
"""
import argparse
import csv
import math
import re
import shutil
import statistics
import subprocess
from pathlib import Path

DS_ORDER = ["parking-garage", "sphere2500", "torus3D", "cubicle", "grid3D", "rim"]
EPS = 1e-6


def ds_key(name):
    return re.sub(r"^(three_way_|varpro_bench_)", "", re.sub(r"\.(g2o|pyfg)$", "", Path(name).name))


def num(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else math.nan
    except (TypeError, ValueError):
        return math.nan


def read_rows(path):
    """csv rows as dicts; also handles old files where the solver name had a comma"""
    if not path.is_file():
        return []
    with open(path, newline="") as fh:
        rd = csv.reader(fh)
        header = next(rd, None) or []
        rows = []
        for vals in rd:
            if len(vals) == len(header) + 1 and "solver" in header:
                k = header.index("solver")
                vals = vals[:k] + [vals[k] + "," + vals[k + 1]] + vals[k + 2:]
            rows.append(dict(zip(header, vals)))
        return rows


def by_dataset(path):
    out = {}
    for r in read_rows(path):
        out.setdefault(ds_key(r["dataset"]), []).append(r)
    return out


def med(vals):
    vals = [v for v in vals if not math.isnan(v)]
    return statistics.median(vals) if vals else math.nan


def stats(rows):
    if not rows:
        return None
    col = next((k for k in rows[0] if k.startswith("t_gap_") and math.isclose(float(k[6:]), EPS)), None)
    t = [num(r[col]) for r in rows] if col else []
    hit = [v for v in t if not math.isnan(v)]
    return dict(t=statistics.median(hit) if hit and 2 * len(hit) >= len(t) else math.nan,
                outer=med([num(r["outer"]) for r in rows]), inner=med([num(r["inner"]) for r in rows]),
                setup=med([num(r["setup_s"]) for r in rows]), solve=med([num(r["solve_s"]) for r in rows]),
                mu=med([num(r.get("accel_mu")) for r in rows]))


# ------------------------------------------------------------------ profile logs
KV = re.compile(r"(\w+)=([-+0-9.eE]+)")


def parse_log(path):
    """-> {dataset: {...}} from one R_*.log"""
    res, ds = {}, None
    if not path.is_file():
        return res
    for line in open(path, errors="replace"):
        m = re.match(r"Dataset:\s*(\S+)", line)
        if m:
            ds = ds_key(m.group(1))
            res.setdefault(ds, {})
            continue
        if ds is None:
            continue
        d = res[ds]
        if line.startswith("PROFILE "):
            kv = {k: float(v) for k, v in KV.findall(line)}
            d.update(hvp=kv.get("hvp_s"), hvp_n=kv.get("hvp_n"), pc=kv.get("precond_s"),
                     pc_n=kv.get("precond_n"),
                     outer=kv.get("gradient_s", 0) + kv.get("objective_s", 0) + kv.get("retract_s", 0))
        elif "hessian: calls=" in line:
            m = re.search(r"hessian: calls=(\d+) total=([-+0-9.eE]+)ms.*precond: calls=(\d+) "
                          r"solve=([-+0-9.eE]+)ms proj=([-+0-9.eE]+)ms", line)
            if m:
                d.update(hvp=float(m.group(2)) / 1e3, hvp_n=float(m.group(1)), pc_n=float(m.group(3)),
                         pc=(float(m.group(4)) + float(m.group(5))) / 1e3)
        elif line.startswith("[setup:bridge]"):
            m = re.search(r"reduced problem ([-+0-9.eE]+) ms, preconditioner ([-+0-9.eE]+) ms", line)
            if m:
                d.update(reduced_ms=float(m.group(1)), precond_ms=float(m.group(2)))
        elif line.startswith("[setup:precond]"):
            m = re.search(r"CHOLMOD analyze.* ([-+0-9.eE]+) ms", line)
            if m:
                d["analyze_ms"] = d.get("analyze_ms", 0.0) + float(m.group(1))
            m = re.search(r"CHOLMOD factorize.* ([-+0-9.eE]+) ms", line)
            if m:
                d["factor_ms"] = float(m.group(1))
            m = re.search(r"nnz\(L\)=(\d+)", line)
            if m:
                d["lnz"] = float(m.group(1))
            m = re.search(r"ordering=(\w+)", line)
            if m:
                d["ordering"] = m.group(1)
        elif "lambda_reg =" in line:
            m = re.search(r"lambda_reg = ([-+0-9.eE]+)", line)
            if m:
                d["mu"] = float(m.group(1))
    return res


# ------------------------------------------------------------------ formatting
def ft(v):
    if v is None:
        return "--"  # no run for this dataset
    if math.isnan(v):
        return "n.r."
    return f"{v:.3g}" if v < 100 else f"{v:.0f}"


def fx(a, b):
    """improvement factor a / b (b = Accel)"""
    if a is None or b is None or math.isnan(a) or math.isnan(b) or b <= 0:
        return "--"
    return f"{a / b:.2f}"


def fi(s):
    return "--" if s is None or math.isnan(s["outer"]) else f"{s['outer']:.0f}/{s['inner']:.0f}"


def g(d, k, scale=1.0, fmt="{:.3f}"):
    v = d.get(k) if d else None
    return "--" if v is None or (isinstance(v, float) and math.isnan(v)) else fmt.format(v * scale)


def per_call(d, k, n):
    if not d or d.get(k) is None or not d.get(n):
        return "--"
    return f"{1e3 * d[k] / d[n]:.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v8", default=None,
                    help="folder with F_explicit/F_explvarpro; default is the --v9 folder")
    ap.add_argument("--v9", required=True)
    ap.add_argument("--out", default="nick_report")
    a = ap.parse_args()
    v9 = Path(a.v9).expanduser()
    v8 = Path(a.v8).expanduser() if a.v8 else v9  # forms block of 35 puts them in v9

    cols = {  # label -> (folder, csv stem)
        "Explicit": (v8, "F_explicit"),
        "ExplVP": (v8, "F_explvarpro"),
        "Implicit": (v9, "T0_tnt"),
        "Lean": (v9, "T1_tnt_lean"),
        "Accel": (v9, "A1_accel_new_setup"),
    }
    S = {k: {d: stats(r) for d, r in by_dataset(f / f"{stem}.csv").items()} for k, (f, stem) in cols.items()}
    datasets = [d for d in DS_ORDER if any(d in S[k] for k in S)]

    # ---- Table 1
    t1 = []
    for d in datasets:
        s = {k: S[k].get(d) for k in S}
        t = {k: (s[k]["t"] if s[k] else None) for k in s}
        t1.append(f"{d} & {ft(t['Explicit'])} & {ft(t['ExplVP'])} & {ft(t['Implicit'])} & {ft(t['Lean'])} & "
                  f"\\textbf{{{ft(t['Accel'])}}} & {fi(s['Explicit'])} & {fi(s['Implicit'])} & {fi(s['Accel'])} & "
                  f"{fx(t['Explicit'], t['Accel'])} & {fx(t['ExplVP'], t['Accel'])} & "
                  f"{fx(t['Implicit'], t['Accel'])} & {fx(t['Lean'], t['Accel'])} \\\\")

    # ---- Table 2 (profile runs, 1 seed)
    P = {k: parse_log(v9 / "logs" / f"{k}.log") for k in ["R_T0", "R_T1", "R_A1"]}
    C = {k: by_dataset(v9 / f"{k}.csv") for k in P}
    names = {"R_T0": "TNT (paper)", "R_T1": "TNT lean", "R_A1": "Accel v9"}
    t2 = []
    for d in datasets:
        first = True
        for k in ["R_T0", "R_T1", "R_A1"]:
            p = P[k].get(d, {})
            rows = C[k].get(d, [])
            setup = num(rows[0]["setup_s"]) if rows else math.nan
            solve = num(rows[0]["solve_s"]) if rows else math.nan
            mu = num(rows[0].get("accel_mu")) if rows and k == "R_A1" else p.get("mu", math.nan)
            known = sum(x for x in [p.get("hvp"), p.get("pc"), p.get("outer")] if x is not None)
            other = solve - known if not math.isnan(solve) and p else math.nan
            fac = "--"
            if k == "R_A1" and p.get("factor_ms") is not None:
                fac = f"{p.get('analyze_ms', 0) / 1e3:.3f}/{p['factor_ms'] / 1e3:.3f}"
            mu_s = ("$\\kappa{=}10^6$" if k != "R_A1" else "--") if math.isnan(mu) else f"{mu:.1e}".replace("e-0", "e-").replace("e+0", "e")
            t2.append(f"{d if first else ''} & {names[k]} & {g({'x': setup}, 'x')} & {fac} & "
                      f"{g({'x': solve}, 'x')} & {g(p, 'hvp_n', fmt='{:.0f}')} & {per_call(p, 'hvp', 'hvp_n')} & "
                      f"{g(p, 'hvp')} & {g(p, 'pc_n', fmt='{:.0f}')} & {per_call(p, 'pc', 'pc_n')} & {g(p, 'pc')} & "
                      f"{g(p, 'outer')} & {g({'x': other}, 'x')} & {mu_s} \\\\")
            first = False
        t2.append("\\addlinespace[2pt]")

    tex = TEMPLATE.replace("%%T1%%", "\n".join(t1)).replace("%%T2%%", "\n".join(t2))
    out = Path(a.out).with_suffix(".tex")
    out.write_text(tex)
    print(f"wrote {out}")
    if shutil.which("pdflatex"):
        for _ in range(2):
            subprocess.run(["pdflatex", "-interaction=nonstopmode", out.name], cwd=out.parent or ".",
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f"wrote {out.with_suffix('.pdf')}")


TEMPLATE = r"""\documentclass[10pt]{article}
\usepackage[margin=1.5cm]{geometry}
\usepackage{amsmath,booktabs,graphicx,enumitem,xcolor}
\usepackage[hidelinks]{hyperref}
\setlist{itemsep=1pt,topsep=2pt,leftmargin=1.2em}
\pagestyle{empty}
\begin{document}
\begin{center}
{\large\bfseries SE(3) PGO on the CPU: ablation and time breakdown of TNT(Implicit) vs.\ AccelVarPro v9}\\[2pt]
{\small Prathmesh Atkale \quad--\quad December 2026}
\end{center}

\noindent\textbf{Setup.} Six SE(3) datasets, rank $p=5$, random initialization, 5 seeds (same $x_0$ for every solver),
stop at $\|\mathrm{grad}\|\le10^{-6}$ or relative decrease $\le10^{-6}$, certificate off.
Runtime is $t_{10^{-6}}$: setup + solve time until $(f-f^\star)/\max(1,|f^\star|)\le10^{-6}$, with $f^\star$ certified in a
separate pass; medians over seeds. One laptop (i5-13420H, 4 BLAS threads). n.r.\ = not reached within the stop rule.

\noindent\textbf{Solvers.}
\emph{Explicit}, \emph{Explicit+VP} and \emph{Implicit} are \texttt{VarPro::solveProblem} with Rosen's TNT (Implicit = the paper's method).
\emph{TNT lean} is the same Implicit TNT with repeated work removed (no extra $\mathrm{Hess}(x,h)$ for the model decrease,
$P g$ computed once per point, $Q_sX$ shared by cost and gradient, polar retraction); same algorithm, same iterates.
\emph{Accel v9} is our Riemannian trust region with preconditioned truncated CG on the same reduced problem
$Q_s=Q_c-BL_t^{-1}B^\top$, using the row-grouped (Kronecker-reduced) operator and the same regularized-Cholesky preconditioner.

\begin{table}[h]
\centering
\caption{Runtime $t_{10^{-6}}$ (s), iterations (outer/inner CG) and improvement factor (solver time / Accel v9 time; $>1$ means Accel is faster).}
\resizebox{\textwidth}{!}{%
\begin{tabular}{l ccccc ccc cccc}
\toprule
& \multicolumn{5}{c}{Runtime (s)} & \multicolumn{3}{c}{Iterations (outer/inner)} & \multicolumn{4}{c}{Improvement factor (X / Accel v9)}\\
\cmidrule(lr){2-6}\cmidrule(lr){7-9}\cmidrule(lr){10-13}
Dataset & Explicit & Expl.+VP & Implicit & TNT lean & Accel v9 & Explicit & Implicit & Accel v9 & Explicit & Expl.+VP & Implicit & TNT lean\\
\midrule
%%T1%%
\bottomrule
\end{tabular}}
\end{table}

\vspace{-4pt}
\noindent\textbf{Reading Table 1.}
\begin{itemize}
\item Implicit beats Explicit and Explicit+VP on every dataset, as in the paper; Accel v9 is faster again.
\item \emph{Implicit vs.\ TNT lean} isolates bookkeeping inside TNT (same iterates). \emph{TNT lean vs.\ Accel v9} is what remains:
a cheaper Hessian--vector product (row-grouped Schur operator) and different truncated-CG settings
(Accel: cap 300, forcing $\min(0.35,\|g\|^{0.5})$; TNT: cap 80, $\min(0.1,\|g\|^{0.8})$).
\item parking-garage: TNT stops before $10^{-6}$ because its inner CG hits the cap of 80; with cap 300 TNT also reaches it (v8 ablation), so this row is a settings effect.
\item grid3D and rim: both solvers spend most of their time in the same Cholesky preconditioner, so the gap is small.
\end{itemize}

\begin{table}[h]
\centering
\caption{Where the time goes (1 seed, timers on). Setup for TNT = \texttt{updateProblemData} (data matrix, LOBPCG for $\|Q\|$, regularized Cholesky, implicit precompute);
for Accel = reduced problem + preconditioner, with CHOLMOD analyze/factorize shown. Outer = cost + gradient + retraction. $\mu$ = regularizer added to $Q$ in the preconditioner.}
\resizebox{\textwidth}{!}{%
\begin{tabular}{ll cc c ccc ccc cc c}
\toprule
& & \multicolumn{2}{c}{Setup (s)} & & \multicolumn{3}{c}{Hessian--vector products} & \multicolumn{3}{c}{Preconditioner solves} & & & \\
\cmidrule(lr){3-4}\cmidrule(lr){6-8}\cmidrule(lr){9-11}
Dataset & Solver & total & analyze/factor & Solve (s) & calls & ms/call & s & calls & ms/call & s & Outer (s) & Other (s) & $\mu$\\
\midrule
%%T2%%
\bottomrule
\end{tabular}}
\end{table}

\vspace{-4pt}
\noindent\textbf{Reading Table 2.}
\begin{itemize}
\item Per inner CG step both solvers pay one HVP and one preconditioner solve. TNT also pays one extra HVP and one extra
solve per outer step; TNT lean and Accel do not. Compare \emph{calls}, not ``inner'' counts (TNT does not count the truncating CG step).
\item The preconditioner is $(Q+\mu I)^{-1}$ with $\mu=\lambda_{\max}(Q)/(\kappa-1)$; TNT uses $\kappa=10^6$, Accel $10^8$.
Its cost per call is about the same in both solvers; Accel's advantage is in the HVP and in fewer calls.
\item grid3D is a 3D lattice: $\mathrm{nnz}(L)\approx15\times\mathrm{nnz}(Q)$ (3.5--4$\times$ on the others), so factorization and
solves dominate for both solvers. Accel v9 runs one CHOLMOD analysis with CHOLMOD's own ordering choice (was AMD + METIS),
which cut its preconditioner setup by 40--50\%.
\end{itemize}

\noindent\textbf{Open points.}
(i) Run Accel with TNT's CG settings in v9 to split the TNT-lean/Accel gap into code vs.\ settings (done in v8: settings $\approx1.03\times$ geo.\ mean, except the cap on parking-garage).
(ii) parking-garage is very sensitive to $\mu$ (near-null-space of the preconditioned Hessian).
(iii) A single-precision preconditioner (CHOLMOD $\geq5$) halves factor/solve time on grid3D in TNT with the same iterations; not yet run on this machine.
(iv) Reproduce on another machine: \texttt{bash 35\_run\_v9.sh} (README in the package).
\end{document}
"""

if __name__ == "__main__":
    main()
