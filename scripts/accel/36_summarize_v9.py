#!/usr/bin/env python3
"""Summary of a 35_run_v9.sh results folder (markdown on stdout).

  python3 36_summarize_v9.py ~/variable-projection/results/v9_<stamp> [--eps 1e-6]

Every number is a median over seeds. t@eps = setup + solve time until the
gap (f - f*)/max(1,|f*|) <= eps; n.r. = not reached in at least half the seeds.
"""
import argparse
import csv
import math
import re
import statistics
from pathlib import Path

MAIN = [("T0_tnt", "TNT default"), ("T1_tnt_lean", "TNT lean"),
        ("T2_tnt_lean_chol64", "TNT lean + chol64"), ("T3_tnt_lean_chol32", "TNT lean + chol32"),
        ("A0_accel_old_setup", "Accel old setup"), ("A1_accel_new_setup", "Accel new setup"),
        ("A2_accel_float", "Accel new setup + float")]
PARTS = ["pg", "hs", "obj", "hvp", "retract", "metric"]


def ds_key(name):
    return re.sub(r"^(three_way_|varpro_bench_)", "", re.sub(r"\.(g2o|pyfg)$", "", name))


def num(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else math.nan
    except (TypeError, ValueError):
        return math.nan


def read_csv_rows(path):
    """csv.DictReader, but also reads the v8 files where the solver name had a
    comma in it ("TNT(Implicit,block)"), which pushed every later column one
    place to the right."""
    with open(path, newline="") as fh:
        rd = csv.reader(fh)
        header = next(rd, None)
        if header is None:
            return []
        rows = []
        for vals in rd:
            if len(vals) == len(header) + 1 and "solver" in header:
                k = header.index("solver")
                vals = vals[:k] + [vals[k] + "," + vals[k + 1]] + vals[k + 2:]
            rows.append(dict(zip(header, vals)))
        return rows


def load(path):
    out = {}
    if path.is_file():
        for r in read_csv_rows(path):
            out.setdefault(ds_key(r["dataset"]), []).append(r)
    return out


def median(vals):
    vals = [v for v in vals if not math.isnan(v)]
    return statistics.median(vals) if vals else math.nan


def stats(rows, eps):
    if not rows:
        return None
    col = next((k for k in rows[0] if k.startswith("t_gap_") and math.isclose(float(k[6:]), eps)), None)
    t = [num(r[col]) for r in rows] if col else []
    hit = [v for v in t if not math.isnan(v)]
    return dict(teps=statistics.median(hit) if hit and 2 * len(hit) >= len(t) else math.nan,
                total=median([num(r["total_s"]) for r in rows]),
                setup=median([num(r["setup_s"]) for r in rows]),
                outer=median([num(r["outer"]) for r in rows]),
                inner=median([num(r["inner"]) for r in rows]))


def ft(v):
    return "n.r." if math.isnan(v) else (f"{v:.3g}" if v < 100 else f"{v:.0f}")


def fr(a, b):
    return "--" if (math.isnan(a) or math.isnan(b) or b <= 0) else f"{a / b:.2f}x"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--eps", type=float, default=1e-6)
    a = ap.parse_args()
    out = Path(a.outdir).expanduser()
    data = {cfg: load(out / f"{cfg}.csv") for cfg, _ in MAIN}
    for p in PARTS:
        data[f"L_{p}"] = load(out / f"L_{p}.csv")
    datasets = sorted({d for v in data.values() for d in v})

    print(f"# v9 summary ({out.name}), t@{a.eps:g} in s (setup included), medians over seeds\n")
    print("| dataset | " + " | ".join(lbl for _, lbl in MAIN) + " |")
    print("|---" * (len(MAIN) + 1) + "|")
    for d in datasets:
        cells = []
        for cfg, _ in MAIN:
            s = stats(data[cfg].get(d, []), a.eps)
            cells.append("--" if s is None else f"{ft(s['teps'])} ({s['outer']:.0f}/{s['inner']:.0f})")
        print(f"| {d} | " + " | ".join(cells) + " |")
    print("\n(outer/inner iterations in brackets)\n")

    print("## Speedups on t@eps\n")
    pairs = [("T1_tnt_lean", "T0_tnt", "lean vs TNT"),
             ("T3_tnt_lean_chol32", "T2_tnt_lean_chol64", "float vs double precond (TNT lean)"),
             ("T3_tnt_lean_chol32", "T0_tnt", "TNT lean+float vs TNT"),
             ("A1_accel_new_setup", "A0_accel_old_setup", "Accel new vs old setup"),
             ("A2_accel_float", "A0_accel_old_setup", "Accel new setup+float vs old"),
             ("A2_accel_float", "T0_tnt", "Accel new setup+float vs TNT"),
             ("A2_accel_float", "T3_tnt_lean_chol32", "Accel+float vs TNT lean+float")]
    print("| dataset | " + " | ".join(p[2] for p in pairs) + " |")
    print("|---" * (len(pairs) + 1) + "|")
    for d in datasets:
        cells = []
        for fast, slow, _ in pairs:
            sf, ss = stats(data[fast].get(d, []), a.eps), stats(data[slow].get(d, []), a.eps)
            cells.append("--" if not sf or not ss else fr(ss["teps"], sf["teps"]))
        print(f"| {d} | " + " | ".join(cells) + " |")

    print("\n## Setup (s): Accel old / new / new+float, TNT default / lean+chol32\n")
    print("| dataset | A0 | A1 | A2 | T0 | T3 |")
    print("|---|---|---|---|---|---|")
    for d in datasets:
        row = []
        for cfg in ["A0_accel_old_setup", "A1_accel_new_setup", "A2_accel_float", "T0_tnt", "T3_tnt_lean_chol32"]:
            s = stats(data[cfg].get(d, []), a.eps)
            row.append("--" if s is None else f"{s['setup']:.3f}")
        print(f"| {d} | " + " | ".join(row) + " |")

    if any(data[f"L_{p}"] for p in PARTS):
        print("\n## Lean pieces one at a time (1 seed): total time (s), vs TNT default\n")
        print("| dataset | T0 | " + " | ".join(PARTS) + " | all |")
        print("|---" * (len(PARTS) + 3) + "|")
        for d in datasets:
            s0 = stats(data["T0_tnt"].get(d, []), a.eps)
            base = s0["total"] if s0 else math.nan
            cells = []
            for p in PARTS + ["ALL"]:
                s = stats(data["T1_tnt_lean"].get(d, []) if p == "ALL" else data[f"L_{p}"].get(d, []), a.eps)
                cells.append("--" if s is None else f"{s['total']:.3g} ({fr(base, s['total'])})")
            print(f"| {d} | {ft(base)} | " + " | ".join(cells) + " |")

    # setup timer lines from the profile logs
    logs = sorted((out / "logs").glob("R_A*.log"))
    if logs:
        print("\n## Accel setup timers (profile run, 1 seed)\n")
        for lg in logs:
            ds = None
            print(f"### {lg.stem}\n```")
            for line in open(lg, errors="replace"):
                m = re.match(r"Dataset:\s*(\S+)", line)
                if m:
                    ds = ds_key(m.group(1))
                    print(f"-- {ds}")
                elif line.startswith("[setup:") or line.startswith("[precond]"):
                    print(line.rstrip())
            print("```")


if __name__ == "__main__":
    main()
