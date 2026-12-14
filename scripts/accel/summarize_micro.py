#!/usr/bin/env python3
"""Turn benchmark_schur --accel CSV (+ .checks.csv) into report tables.

  python3 28_summarize_micro.py micro.csv [--md micro.md]

Per dataset: VarPro vs Accel median [p25, p75] in microseconds for each
kernel pair, the median ratio varpro/accel, and the per-inner-CG-step cost
(rhvp + precond_tangent). Consistency checks are listed underneath.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

PAIRS = [
    ("Schur / reduced operator (Euclidean)", "varpro.schur_apply", "accel.normal_op"),
    ("Riemannian HVP", "varpro.rhvp", "accel.rhvp"),
    ("Preconditioner solve (raw)", "varpro.precond_raw", "accel.precond_raw"),
    ("Preconditioner + tangent projection", "varpro.precond_tangent", "accel.precond_tangent"),
]


def cell(k):
    return f"{float(k['median_us']):.1f} [{float(k['p25_us']):.1f}, {float(k['p75_us']):.1f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--md", default="")
    a = ap.parse_args()
    data = defaultdict(dict)
    meta = {}
    for r in csv.DictReader(open(a.csv)):
        key = (r["dataset"], r["point"])
        data[key][r["kernel"]] = r  # last run wins if a dataset was re-run
        meta[key] = r
    out = []
    P = out.append
    for key, ks in data.items():
        m = meta[key]
        P(f"\n## {key[0]}  (N={m['N']}, rank={m['rank']}, point={key[1]}, reps={m['reps']}, "
          f"accel backend={m['accel_backend']}, mu={float(m['accel_mu']):.3g})\n")
        P("| kernel | VarPro median [p25, p75] us | Accel median [p25, p75] us | VarPro/Accel |")
        P("|---|---|---|---|")
        for label, v, c in PAIRS:
            if v in ks and c in ks:
                P(f"| {label} | {cell(ks[v])} | {cell(ks[c])} | "
                  f"{float(ks[v]['median_us']) / float(ks[c]['median_us']):.2f}x |")
        if all(k in ks for k in ("varpro.rhvp", "varpro.precond_tangent", "accel.rhvp", "accel.precond_tangent")):
            vs = float(ks["varpro.rhvp"]["median_us"]) + float(ks["varpro.precond_tangent"]["median_us"])
            cs = float(ks["accel.rhvp"]["median_us"]) + float(ks["accel.precond_tangent"]["median_us"])
            P(f"| **per inner CG step** (HVP + precond) | {vs:.1f} | {cs:.1f} | {vs / cs:.2f}x |")
    ck = Path(a.csv + ".checks.csv")
    if ck.is_file():
        P("\n## Operator consistency (a = s*b, least squares)\n")
        P("| dataset | point | check | expected s | s | rel. residual |")
        P("|---|---|---|---|---|---|")
        for r in csv.DictReader(open(ck)):
            P(f"| {r['dataset']} | {r['point']} | {r['check']} | {r['expected_scale']} | "
              f"{float(r['scale']):.9g} | {float(r['rel_residual']):.2e} |")
        P("\nExpected: euclid_grad and rhvp s=1, schur_op s=2 (VarPro uses Q_s, Accel uses Q_s/2 "
          "with kappa=prec/2), residual ~1e-12..1e-9. precond has no expected value: VarPro "
          "pins the last translation and uses lambda_reg from a 100-iter LOBPCG norm estimate; "
          "Accel pads with mu.")
    text = "\n".join(out)
    print(text)
    if a.md:
        Path(a.md).write_text(text + "\n")


if __name__ == "__main__":
    main()
