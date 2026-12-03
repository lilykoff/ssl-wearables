"""Summarise CV folds: python slurm/c24_collect_cv.py RUNS/Walmsley2020_cv_fold*"""
import json, sys, numpy as np
rows = [json.load(open(p + "/test_metrics.json")) for p in sys.argv[1:]]
for level in ("window_level_10s", "minute_level"):
    print(level)
    for m in ("accuracy", "balanced_accuracy", "macro_f1", "kappa"):
        v = [r[level][m] for r in rows]
        print("  %-18s %.3f +- %.3f  (folds: %s)" % (m, np.mean(v), np.std(v), np.round(v, 3).tolist()))
