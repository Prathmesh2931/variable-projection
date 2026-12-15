#!/usr/bin/env python3
"""Summarize a v8 ablation run (31_run_ablation.sh) into markdown, LaTeX tables
and a 2-page report.

  python3 32_summarize_ablation.py <results/ablation_STAMP> [--init random] [--eps 1e-06]

Writes <dir>/ablation_tables.tex, <dir>/ablation_report.tex (+ .pdf if pdflatex
is installed) and prints the markdown summary.

Conventions: every number is a median over seeds. t@eps = time (setup
included) until the referee cost is within eps*max(1,|f*|) of f*; "n.r." =
not reached in at least half the seeds. Speedups are ratios of medians.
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

FORMS = [("F_explicit", "Explicit"), ("F_explvarpro", "ExplVarPro"),
         ("K0_tnt_default", "Implicit (paper)"), ("F_dense", "Dense"),
         ("S_sesync", "SE-Sync"), ("A0_accel", "Accel")]
PRECONDS = [("P_none", "none"), ("P_jacobi", "Jacobi"), ("P_block", "block Chol."),
            ("K0_tnt_default", "reg. Chol.")]
LADDER = [("K0_tnt_default", "K0 TNT default"), ("K1_delta0", "K1 +Delta0=1"),
          ("K2_cap300", "K2 +cap 300"), ("K3_accel_settings", "K3 +forcing (=Accel settings)"),
          ("A1_accel_tnt_settings", "A1 Accel w/ TNT settings"), ("A0_accel", "A0 Accel (v6)")]
PROFILES = [("R_K0", "TNT default"), ("R_K3", "TNT + Accel settings"), ("R_A0", "Accel")]


def ds_key(name: str) -> str:
    # benchmark_three_way converts .g2o to a temporary three_way_<name>.pyfg
    return re.sub(r"^(three_way_|varpro_bench_)", "", re.sub(r"\.(g2o|pyfg)$", "", name))


def fnum(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else math.nan
    except (TypeError, ValueError):
        return math.nan


def load(path: Path, init: str):
    """-> {dataset: [row, ...]} for one config CSV."""
    out = {}
    if not path.is_file():
        return out
    for r in csv.DictReader(open(path)):
        if r.get("init", init) != init:
            continue
        out.setdefault(ds_key(r["dataset"]), []).append(r)
    return out


def tcol(rows, eps):
    for k in rows[0].keys():
        if k.startswith("t_gap_") and math.isclose(float(k[6:]), eps, rel_tol=1e-9):
            return k
    return None


def med(vals):
    vals = [v for v in vals if not math.isnan(v)]
    return statistics.median(vals) if vals else math.nan


def stats(rows, eps):
    """Median metrics of one (config, dataset)."""
    if not rows:
        return None
    col = tcol(rows, eps)
    t = [fnum(r[col]) for r in rows] if col else []
    reached = [v for v in t if not math.isnan(v)]
    teps = statistics.median(reached) if reached and len(reached) * 2 >= len(t) else math.nan
    total = med([fnum(r.get("total_s")) for r in rows])
    gaps = []
    for r in rows:
        f = fnum(r.get("referee_cost", r.get("cost_r0")))
        fs = fnum(r.get("f_star"))
        gaps.append((f - fs) / max(1.0, abs(fs)) if not (math.isnan(f) or math.isnan(fs)) else math.nan)
    return dict(n=len(rows), teps=teps, total=total, setup=med([fnum(r.get("setup_s")) for r in rows]),
                solve=med([fnum(r.get("solve_s")) for r in rows]),
                outer=med([fnum(r.get("outer")) for r in rows]),
                inner=med([fnum(r.get("inner")) for r in rows]), gap=med(gaps),
                stops=sorted({r.get("stop", r.get("status", "")) for r in rows}))


def fmt_t(v):
    if math.isnan(v):
        return "n.r."
    return f"{v:.3g}" if v < 100 else f"{v:.0f}"


def fmt_i(v):
    return "--" if math.isnan(v) else f"{v:.0f}"


def ratio(a, b):
    return a / b if (a and b and not math.isnan(a) and not math.isnan(b) and b > 0) else math.nan


def fmt_r(v):
    return "--" if math.isnan(v) else f"{v:.2f}x"


# --------------------------------------------------------------------------- profiles
KV = re.compile(r"(\w+)=([-+0-9.eE]+|nan|inf)")


def parse_profiles(logdir: Path):
    """-> {config: {dataset: {...kernel seconds...}}} from R_*.log"""
    res = {}
    for cfg, _ in PROFILES:
        log = logdir / f"{cfg}.log"
        if not log.is_file():
            continue
        ds = None
        cur = {}
        for line in open(log, errors="replace"):
            m = re.match(r"Dataset:\s*(\S+)", line)
            if m:
                ds = ds_key(Path(m.group(1)).name)
                continue
            if ds is None:
                continue
            if line.startswith("PROFILE "):
                kv = {k: float(v) for k, v in KV.findall(line)}
                res.setdefault(cfg, {})[ds] = dict(
                    hvp=kv.get("hvp_s", math.nan), precond=kv.get("precond_s", math.nan),
                    grad_obj_retr=kv.get("gradient_s", 0) + kv.get("objective_s", 0) + kv.get("retract_s", 0)
                    + kv.get("separable_s", 0), hvp_n=kv.get("hvp_n", math.nan),
                    precond_n=kv.get("precond_n", math.nan))
            elif "[AcceleratedVarPro profile]" in line:
                cur = {}
                m = re.search(r"rtr=([-+0-9.eE]+)ms", line)
                cur["rtr"] = float(m.group(1)) / 1e3 if m else math.nan
            elif "hessian: calls=" in line and cur is not None:
                m = re.search(r"hessian: calls=(\d+) total=([-+0-9.eE]+)ms.*precond: calls=(\d+) "
                              r"solve=([-+0-9.eE]+)ms proj=([-+0-9.eE]+)ms", line)
                if m:
                    cur.update(hvp=float(m.group(2)) / 1e3, hvp_n=float(m.group(1)),
                               precond_n=float(m.group(3)),
                               precond=(float(m.group(4)) + float(m.group(5))) / 1e3,
                               grad_obj_retr=math.nan)
                    res.setdefault(cfg, {})[ds] = dict(cur)
    return res


# --------------------------------------------------------------------------- tables
def build(outdir: Path, init: str, eps: float):
    cfgs = {p.stem: load(p, init) for p in outdir.glob("*.csv")}
    datasets = [d for d in DS_ORDER if any(d in c for c in cfgs.values())]
    datasets += sorted({d for c in cfgs.values() for d in c} - set(datasets))
    S = {cfg: {d: stats(rows, eps) for d, rows in c.items()} for cfg, c in cfgs.items()}
    prof = parse_profiles(outdir / "logs")

    def get(cfg, d, key):
        s = S.get(cfg, {}).get(d)
        return s[key] if s else math.nan

    md, tex = [], []
    e = f"{eps:g}"

    # T1 solvers / formulations
    cols = [(c, n) for c, n in FORMS if c in S]
    md.append(f"## Table 1. Solvers and formulations: t@{e} (s), {init} init\n")
    md.append("| dataset | " + " | ".join(n for _, n in cols) + " |")
    md.append("|---" * (len(cols) + 1) + "|")
    t1 = []
    for d in datasets:
        cells = [fmt_t(get(c, d, "teps")) if d in S.get(c, {}) else "--" for c, _ in cols]
        md.append(f"| {d} | " + " | ".join(cells) + " |")
        t1.append(f"{d} & " + " & ".join(cells) + r" \\")
    tex.append(table(r"Solvers and formulations: median time (s, setup included) to gap $\le" + texnum(eps)
                     + "$; same $x_0$ per seed, same stopping rule, rank 5. n.r.: not reached.",
                     "l" + "r" * len(cols), ["dataset"] + [n for _, n in cols], t1, "tab:forms"))

    # T2 preconditioners
    cols = [(c, n) for c, n in PRECONDS if c in S]
    md.append(f"\n## Table 2. Preconditioner (TNT, Implicit): t@{e} (s) / inner CG iterations\n")
    md.append("| dataset | " + " | ".join(n for _, n in cols) + " |")
    md.append("|---" * (len(cols) + 1) + "|")
    t2 = []
    for d in datasets:
        cells = [f"{fmt_t(get(c, d, 'teps'))} / {fmt_i(get(c, d, 'inner'))}" if d in S.get(c, {}) else "--"
                 for c, _ in cols]
        md.append(f"| {d} | " + " | ".join(cells) + " |")
        t2.append(f"{d} & " + " & ".join(cells) + r" \\")
    tex.append(table(r"Preconditioner ladder (TNT, Implicit, default settings): $t_{" + texnum(eps)
                     + r"}$ (s) / inner tCG iterations. none $\to$ $\mathrm{diag}(Q_{RR})^{-1}$ $\to$ "
                       r"$Q_{RR}^{-1}$ (block, no rotation--translation coupling) $\to$ Schur complement of $(Q+\mu I)$.",
                     "l" + "r" * len(cols), ["dataset"] + [n for _, n in cols], t2, "tab:precond"))

    # T3 settings ladder
    cols = [(c, n) for c, n in LADDER if c in S]
    md.append(f"\n## Table 3. Settings ladder: t@{e} (s) / outer / inner\n")
    md.append("| dataset | " + " | ".join(n for _, n in cols) + " | settings K0/K3 | impl. K3/A0 | total K0/A0 |")
    md.append("|---" * (len(cols) + 4) + "|")
    t3, sett, impl = [], [], []
    for d in datasets:
        cells = [f"{fmt_t(get(c, d, 'teps'))} / {fmt_i(get(c, d, 'outer'))} / {fmt_i(get(c, d, 'inner'))}"
                 if d in S.get(c, {}) else "--" for c, _ in cols]
        rs = ratio(get("K0_tnt_default", d, "teps"), get("K3_accel_settings", d, "teps"))
        ri = ratio(get("K3_accel_settings", d, "teps"), get("A0_accel", d, "teps"))
        rt = ratio(get("K0_tnt_default", d, "teps"), get("A0_accel", d, "teps"))
        sett.append(rs)
        impl.append(ri)
        md.append(f"| {d} | " + " | ".join(cells) + f" | {fmt_r(rs)} | {fmt_r(ri)} | {fmt_r(rt)} |")
        t3.append(f"{d} & " + " & ".join(c.replace(" / ", "/") for c in cells)
                  + f" & {fmt_r(rs)} & {fmt_r(ri)} & {fmt_r(rt)}" + r" \\")
    tex.append(table(r"Where the TNT$\to$Accel speedup comes from: $t_{" + texnum(eps) + r"}$ (s)/outer/inner. "
                     r"K1--K3 add Accel's settings to TNT one at a time (cumulative); A1 is Accel with TNT's settings. "
                     r"Speedup at $t_{" + texnum(eps) + r"}$ = settings (K0/K3) $\times$ implementation (K3/A0).",
                     "l" + "r" * (len(cols) + 3),
                     ["dataset"] + [n.split(" ")[0] for _, n in cols] + ["K0/K3", "K3/A0", "K0/A0"], t3, "tab:ladder",
                     small=True))

    # T4 breakdown
    md.append("\n## Table 4. Time breakdown (1 seed, profiling on; seconds)\n")
    md.append("| dataset | solver | setup | solve | HVP | precond | grad+obj+retr | other | inner | ms/HVP | ms/precond |")
    md.append("|---" * 11 + "|")
    t4 = []
    for d in datasets:
        for cfg, name in PROFILES:
            s = S.get(cfg, {}).get(d)
            p = prof.get(cfg, {}).get(d)
            if not s or not p:
                continue
            hv, pc, go = p["hvp"], p["precond"], p["grad_obj_retr"]
            known = hv + pc + (0 if math.isnan(go) else go)
            other = s["solve"] - known
            per_h = 1e3 * hv / p["hvp_n"] if p.get("hvp_n", 0) > 0 else math.nan
            per_p = 1e3 * pc / p["precond_n"] if p.get("precond_n", 0) > 0 else math.nan
            row = [d, name, f"{s['setup']:.3f}", f"{s['solve']:.3f}", f"{hv:.3f}", f"{pc:.3f}",
                   "--" if math.isnan(go) else f"{go:.3f}", f"{other:.3f}", fmt_i(s["inner"]),
                   "--" if math.isnan(per_h) else f"{per_h:.2f}", "--" if math.isnan(per_p) else f"{per_p:.2f}"]
            md.append("| " + " | ".join(row) + " |")
            t4.append(" & ".join(row) + r" \\")
    tex.append(table(r"Time breakdown of one solve (seed 0, timers on). HVP: Riemannian Hessian-vector products "
                     r"(Schur product + projection); precond: preconditioner solve + projection; other: tCG vector "
                     r"work and, for Accel, gradient/cost/retraction (not separated in its profiler).",
                     "llrrrrrrrrr", ["dataset", "solver", "setup", "solve", "HVP", "precond", "g+f+R", "other",
                                     "inner", "ms/HVP", "ms/P"], t4, "tab:breakdown", small=True))

    gm = lambda xs: math.exp(statistics.mean(math.log(x) for x in xs)) if xs else math.nan  # noqa: E731
    sv = [x for x in sett if not math.isnan(x)]
    iv = [x for x in impl if not math.isnan(x)]
    headline = (f"Across datasets (geometric mean), Accel's settings alone make TNT {gm(sv):.2f}x faster "
                f"(K0/K3), and Accel's implementation adds {gm(iv):.2f}x on top (K3/A0)."
                if sv and iv else "Settings/implementation split: not enough data yet.")
    md.insert(0, f"# v8 solver ablation ({init} init, eps={e})\n\n**{headline}**\n")
    return "\n".join(md), "\n\n".join(tex), headline


def texnum(x):
    m, ex = f"{x:.0e}".split("e")
    return f"10^{{{int(ex)}}}" if m == "1" else f"{m}\\times10^{{{int(ex)}}}"


def table(caption, spec, header, rows, label, small=False):
    size = r"\scriptsize" if small else r"\footnotesize"
    head = " & ".join(header) + r" \\"
    body = "\n".join(rows) if rows else r"\multicolumn{%d}{c}{no data} \\" % len(header)
    return (f"\\begin{{table}}[h]\\centering{size}\\setlength{{\\tabcolsep}}{{3pt}}\n"
            f"\\begin{{tabular}}{{{spec}}}\\toprule\n{head}\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n"
            f"\\caption{{{caption}}}\\label{{{label}}}\n\\end{{table}}")


REPORT = r"""\documentclass[10pt]{article}
\usepackage[a4paper,margin=1.6cm]{geometry}
\usepackage{booktabs,amsmath,amssymb}
\usepackage[T1]{fontenc}\usepackage{lmodern}
\setlength{\parskip}{3pt}\setlength{\parindent}{0pt}
\begin{document}
{\Large\bfseries Where does the RTR/tCG time go? A solver ablation on SE(3) PGO}\\[2pt]
{\small Prathmesh Atkale \quad v8 ablation, %(stamp)s}

\textbf{Question.} SPARSER solves PGO with one algorithm: Riemannian trust region (RTR) with truncated
preconditioned CG (tCG) on the translation-eliminated problem $f(Y)=\tfrac12\operatorname{tr}(Y^\top Q_sY)$,
$Y\in\mathrm{St}(3,5)^N$. We separate what changes its speed: the formulation (how $Q_s$ is applied),
the preconditioner (how well it approximates the inverse Hessian), the trust-region/tCG settings, and the
implementation. \textbf{Protocol:} same random $x_0$ per seed for every solver, same stop (gradient $10^{-6}$,
relative decrease $10^{-6}$), rank 5, certificate off, %(seeds)s; $t_\varepsilon$ = time (setup included)
to gap $(f-f^\star)/\max(1,|f^\star|)\le\varepsilon$ against a certified $f^\star$; medians over seeds.

\textbf{Headline.} %(headline)s

%(tables)s

\textbf{Reading.} Table~\ref{tab:forms}: the formulation is the paper's contribution (Implicit vs.\ Explicit),
measured inside one solver. Table~\ref{tab:precond}: how much of the inverse Hessian the preconditioner must capture.
Table~\ref{tab:ladder}: the TNT$\to$Accel gap split into settings and implementation. Table~\ref{tab:breakdown}:
time per solve $=$ setup $+$ inner steps $\times$ cost per inner step $+$ outer overhead.
\end{document}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--init", default="random")
    ap.add_argument("--eps", type=float, default=1e-6)
    a = ap.parse_args()
    out = Path(a.outdir)
    md, tex, headline = build(out, a.init, a.eps)
    print(md)
    (out / "ablation_tables.tex").write_text(tex + "\n")
    seeds = "5 seeds"
    try:
        k0 = load(out / "K0_tnt_default.csv", a.init)
        n = max(len(v) for v in k0.values())
        seeds = f"{n} seed{'s' if n != 1 else ''}"
    except ValueError:
        pass
    rep = REPORT % dict(stamp=out.name.replace("_", r"\_"), headline=headline, tables=tex, seeds=seeds)
    (out / "ablation_report.tex").write_text(rep)
    if shutil.which("pdflatex"):
        for _ in range(2):
            subprocess.run(["pdflatex", "-interaction=nonstopmode", "ablation_report.tex"], cwd=out,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for ext in ("aux", "log"):
            (out / f"ablation_report.{ext}").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
