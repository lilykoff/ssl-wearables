"""Summarise CV folds: python slurm/c24_collect_cv.py runs/Walmsley2020_w30_cv_fold*"""
import json, sys, numpy as np
rows = [json.load(open(p + "/test_metrics.json")) for p in sys.argv[1:]]
for level in rows[0]:
    print(level, "(n windows/minutes per fold: %s)" % [r[level]["n"] for r in rows])
    for m in ("accuracy", "balanced_accuracy", "macro_f1", "kappa"):
        v = [r[level][m] for r in rows]
        print("  %-18s %.3f +- %.3f  (folds: %s)" % (m, np.mean(v), np.std(v), np.round(v, 3).tolist()))
