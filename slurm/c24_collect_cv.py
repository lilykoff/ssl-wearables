"""Summarise CV folds.
  python slurm/c24_collect_cv.py                      # all runs/*_cv_fold* grouped by run name
  python slurm/c24_collect_cv.py runs/Walmsley2020_w30_cv_fold*   # specific folds
"""
import glob, json, os, re, sys
from collections import defaultdict
import numpy as np

paths = sys.argv[1:] or sorted(glob.glob("runs/*_cv_fold*"))
groups = defaultdict(list)
for p in paths:
    f = os.path.join(p, "test_metrics.json")
    if not os.path.exists(f):
        print("skip (no test_metrics.json yet):", p)
        continue
    groups[re.sub(r"_fold\d+/?$", "", p.rstrip("/"))].append(json.load(open(f)))
if not groups:
    sys.exit("no finished folds found (looked in: %s)" % (paths[:3],))

for name, rows in groups.items():
    print("\n=== %s: %d fold(s)" % (name, len(rows)))
    for level in rows[0]:
        print(level, "(n per fold: %s)" % [r[level]["n"] for r in rows])
        for m in ("accuracy", "balanced_accuracy", "macro_f1", "kappa"):
            if all(m in r[level] for r in rows):
                v = [r[level][m] for r in rows]
                print("  %-18s %.3f +- %.3f  (folds: %s)" % (m, np.mean(v), np.std(v), np.round(v, 3).tolist()))
