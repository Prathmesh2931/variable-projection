#!/usr/bin/env python3
"""Cross-check benchmark_three_way runs on the official inits against the
paper's results.json (variable-projection/examples/data/pgo/<ds>/results.json).

  python3 26_check_results_json.py official.csv [--pgo-root ~/variable-projection/examples/data/pgo]
         [--formulation 2] [--md out.md]
  python3 26_check_results_json.py --f-star sphere2500      # print best paper cost (for --f-star)

results.json: one entry per (formulation, init_file); formulation is the
VarPro enum index (0 Explicit, 1 ExplicitVarPro, 2 Implicit, 3 Dense);
"costs"/"times" are TNT's per-iteration objective values and elapsed seconds
(times are from the paper's machine, so only costs/iterations are expected to
match; times are shown as a ratio for context only).

Checks per (dataset, init) for TNT(Implicit) (same code, same x0, same stop rule):
  f(x0)      ours x0_cost_varpro  vs costs[0]   -> same init + same objective convention
  f(final)   ours internal_cost   vs costs[-1]  -> same trajectory end point
  n_costs    ours                 vs len(costs) -> same iteration count
For every other solver (Accel, CpuRTR): final referee cost vs the paper's
Implicit final for the same init (relative gap) and time vs our TNT.
"""
import argparse
import csv
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

FORM = {0: "Explicit", 1: "ExplicitVarPro", 2: "Implicit", 3: "Dense"}


def load_results(root: Path, ds: str):
    p = root / ds / "results.json"
    if not p.is_file():
        return None
    out = {}
    for e in json.load(open(p)):
        if not e.get("costs"):
            continue
        out[(int(e["formulation"]), os.path.basename(e["init_file"]))] = e
    return out


def best_cost(res) -> float:
    vals = [e["costs"][-1] for (f, _), e in res.items() if f in (2, 3)]
    return min(vals) if vals else float("nan")


def rel(a: float, b: float) -> float:
    if not (math.isfinite(a) and math.isfinite(b)):
        return float("nan")
    return abs(a - b) / max(abs(b), 1e-300)


def fmt(x, spec=".3g"):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else format(x, spec)


def verdict_x0(r):
    if math.isnan(r):
        return "?"
    if r < 1e-9:
        return "same"
    if abs(r - 1.0) < 1e-3:  # ours = 2x paper
        return "2x CONVENTION"
    return "DIFFERENT" if r > 1e-6 else "~same"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="*")
    ap.add_argument("--pgo-root", default="~/variable-projection/examples/data/pgo")
    ap.add_argument("--formulation", type=int, default=2)
    ap.add_argument("--md", default="")
    ap.add_argument("--f-star", default="", help="print best paper cost of a dataset and exit")
    a = ap.parse_args()
    root = Path(os.path.expanduser(a.pgo_root))

    if a.f_star:
        res = load_results(root, a.f_star)
        if res is None:
            sys.exit(f"no results.json for {a.f_star} under {root}")
        print(repr(best_cost(res)))
        return

    rows = []
    for c in a.csv:
        rows += [r for r in csv.DictReader(open(c)) if r.get("init") in ("official", "file")]
    if not rows:
        sys.exit("no official-init rows (init=official/file) in the given CSVs")

    lines = []
    P = lines.append
    by_ds = defaultdict(list)
    for r in rows:
        by_ds[Path(r["dataset"]).stem if r["dataset"].endswith(".pyfg") else r["dataset"]].append(r)

    for ds, rs in by_ds.items():
        res = load_results(root, ds)
        P(f"\n## {ds}\n")
        if res is None:
            P(f"no results.json under {root / ds} (not in the paper's data set)\n")
            continue
        fb = best_cost(res)
        P(f"paper best final (Implicit/Dense, all inits): {fb:.12g}\n")
        P("| init | TNT f(x0) ours | paper costs[0] | x0 | TNT final ours | paper final | rel.diff | iters ours/paper | TNT s ours/paper |")
        P("|---|---|---|---|---|---|---|---|---|")
        tnt_time = {}
        for r in rs:
            if r["solver"] != "TNT(Implicit)":
                continue
            init = r["init_file"]
            e = res.get((a.formulation, init))
            if e is None:
                P(f"| {init} | no results.json entry for formulation {a.formulation} |||||||")
                continue
            x0o, x0p = float(r["x0_cost_varpro"]), e["costs"][0]
            fo, fp = float(r["internal_cost"]), e["costs"][-1]
            no, npp = int(r["n_costs"]), len(e["costs"])
            to, tp = float(r["solve_s"]), e["times"][-1]
            tnt_time[(init, r["seed"])] = float(r["total_s"])
            P(f"| {init} | {x0o:.9g} | {x0p:.9g} | {verdict_x0(rel(x0o, x0p))} | {fo:.12g} | {fp:.12g} | "
              f"{fmt(rel(fo, fp))} | {no}/{npp} | {fmt(to)}/{fmt(tp)} |")
        others = [r for r in rs if r["solver"] != "TNT(Implicit)"]
        if others:
            P("\n| init | solver | referee final | rel.gap vs paper final (same init) | rel.gap vs paper best | stop | total s | vs our TNT total |")
            P("|---|---|---|---|---|---|---|---|")
            for r in others:
                init = r["init_file"]
                e = res.get((a.formulation, init))
                fp = e["costs"][-1] if e else float("nan")
                f = float(r["referee_cost"]) if r["referee_cost"] not in ("", "nan") else float(r["internal_cost"])
                tt = tnt_time.get((init, r["seed"]))
                sp = f"{tt / float(r['total_s']):.2f}x" if tt else "-"
                P(f"| {init} | {r['solver']} | {f:.12g} | {fmt((f - fp) / abs(fp) if fp == fp else float('nan'))} | "
                  f"{fmt((f - fb) / abs(fb))} | {r['stop']} | {fmt(float(r['total_s']))} | {sp} |")
    P("\nx0: same = |rel.diff| < 1e-9 (same init file, same objective). '2x CONVENTION' = ours is "
      "twice the paper's (a .g2o-converted file instead of the repo .pyfg).")
    P("Paper times are from a different machine (24-core Ultra 9), shown only for scale.")
    text = "\n".join(lines)
    print(text)
    if a.md:
        Path(a.md).write_text(text + "\n")
        print(f"\nwrote {a.md}")


if __name__ == "__main__":
    main()
