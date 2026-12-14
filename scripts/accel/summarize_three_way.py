#!/usr/bin/env python3
"""Median summary of benchmark_three_way CSVs, one row per
(dataset, init, solver, csv file). Usage: summarize_three_way.py a.csv [b.csv ...]"""
import csv
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path


def med(vals):
    v = [float(x) for x in vals if x not in ("", "nan", "-nan", "inf")]
    v = [x for x in v if x == x]
    return st.median(v) if v else float("nan")


rows = defaultdict(list)
for path in sys.argv[1:]:
    with open(path) as f:
        for r in csv.DictReader(f):
            rows[(r["dataset"], r["init"], r["solver"], Path(path).stem)].append(r)

gap_cols = None
print(f"{'dataset':16} {'init':6} {'solver':14} {'config':24} {'n':>2} {'total_s':>8} {'outer':>6} "
      f"{'inner':>7} {'rel.gap':>9}  t@targets (s, median; '-' = not reached by all)   stops")
for key in sorted(rows):
    rs = rows[key]
    gap_cols = [c for c in rs[0] if c.startswith("t_gap_")]
    gaps = []
    for c in gap_cols:
        vals = [r[c] for r in rs]
        reached = all(v not in ("", "nan", "-nan") for v in vals)
        gaps.append(f"{med(vals):.3f}" if reached else "-")
    relgap = med([(float(r["referee_cost"]) - float(r["f_star"])) / max(1.0, abs(float(r["f_star"])))
                  for r in rs])
    stops = ",".join(sorted({r["stop"] for r in rs}))
    print(f"{key[0]:16} {key[1]:6} {key[2]:14} {key[3]:24} {len(rs):>2} {med([r['total_s'] for r in rs]):8.3f} "
          f"{med([r['outer'] for r in rs]):6.0f} {med([r['inner'] for r in rs]):7.0f} {relgap:9.1e}  "
          f"{' '.join(f'{g:>7}' for g in gaps)}   {stops}")
if gap_cols:
    print("\ntargets:", ", ".join(c.replace("t_gap_", "") for c in gap_cols),
          "(f* = best referee cost of that seed in that run, or --f-star if given)")
