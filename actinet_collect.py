"""
Convert actinet output (30 s windows) to MINUTE-level files in the same shape as our predictions, so the two
can be joined on (seqn, minute).

  python actinet_collect.py --actinet_dir data/actinet/pax_g/walmsley --out_dir data/actinet_min/walmsley/pax_g

Input : <actinet_dir>/<SEQN>/<SEQN>-timeSeries.csv.gz  (written by `actinet ... -o <actinet_dir>`)
        index `time` = start of each 30 s window; columns `acc` (mean ENMO of the window, mg) and one 0/1 column
        per class (sorted class names; NaN row = window flagged non-wear / no valid data). actinet gives NO
        probabilities: each window has a single hard label (HMM-smoothed unless run with --no-hmm).
Output: <out_dir>/<SEQN>.csv.gz with
        seqn, minute (UTC, naive, clock aligned like ours),
        n_windows   30 s windows that START in this minute (normally 2)
        n_valid     of those, windows with a label (0 = actinet treated the minute as non-wear/invalid)
        pred        class with most windows in the minute; NaN if n_valid == 0
        tie         True when the two windows disagree (1 vs 1), where `pred` is only the first window's label
        n_<class>   number of windows labelled <class> (0-2), so you can apply any rule you like
        acc_mg      mean of `acc` over the valid windows (ENMO, mg)
Notes: window start times come from actinet's own windowing (30 s bins starting at the first sample after its
processing), so they may sit a few seconds off our :00/:30 grid; each window is assigned to the minute in which
it starts.
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd


def read_timeseries(path):
    d = pd.read_csv(path, index_col=0)
    t = pd.to_datetime(d.index, utc=True).tz_localize(None)  # naive UTC
    d.index = t
    return d


def to_minutes(d, seqn):
    classes = [c for c in d.columns if c != "acc"]
    onehot = d[classes]
    valid = onehot.notna().all(axis=1) & (onehot.sum(axis=1) == 1)
    lab = pd.Series(np.where(valid, onehot.fillna(0).values.argmax(axis=1), -1), index=d.index)
    cls = np.array(classes)
    minute = d.index.floor("min")

    out = pd.DataFrame({"minute": minute, "valid": valid.values, "lab": lab.values, "acc": d["acc"].values})
    g = out.groupby("minute")
    m = pd.DataFrame({"n_windows": g.size(), "n_valid": g["valid"].sum().astype(int)})
    for k, c in enumerate(classes):
        m["n_" + c] = g["lab"].apply(lambda s, k=k: int((s == k).sum()))
    counts = m[["n_" + c for c in classes]].values
    first = g["lab"].first().values  # first window's label (used to break ties)
    best = counts.max(axis=1)
    n_best = (counts == best[:, None]).sum(axis=1)
    pick = counts.argmax(axis=1)
    tie = (n_best > 1) & (m["n_valid"].values > 0)
    pick = np.where(tie & (first >= 0), first, pick)
    m["pred"] = np.where(m["n_valid"].values > 0, cls[pick], None)
    m["tie"] = tie
    m["acc_mg"] = g.apply(lambda x: x.loc[x["valid"], "acc"].mean() if x["valid"].any() else np.nan)
    m = m.reset_index()
    m.insert(0, "seqn", seqn)
    cols = ["seqn", "minute", "n_windows", "n_valid", "pred", "tie"] + ["n_" + c for c in classes] + ["acc_mg"]
    return m[cols]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--actinet_dir", required=True, help="the -o folder given to actinet (contains one sub-folder per participant)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--task_id", type=int, default=0)
    ap.add_argument("--n_tasks", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    files = sorted(glob.glob(os.path.join(a.actinet_dir, "*", "*-timeSeries.csv.gz")))[a.task_id :: a.n_tasks]
    print("%d participants" % len(files))
    for k, f in enumerate(files):
        seqn = os.path.basename(f).split("-timeSeries")[0]
        outp = os.path.join(a.out_dir, "%s.csv.gz" % seqn)
        if os.path.exists(outp):
            continue
        try:
            m = to_minutes(read_timeseries(f), seqn)
            m.to_csv(outp, index=False, compression="gzip")
            if (k + 1) % 100 == 0 or k + 1 == len(files):
                print("[%d/%d] %s: %d minutes (%.1f%% with a label)" % (k + 1, len(files), seqn, len(m), 100 * (m.n_valid > 0).mean()), flush=True)
        except Exception as e:
            print("[%d/%d] %s FAILED: %r" % (k + 1, len(files), seqn, e), flush=True)


if __name__ == "__main__":
    main()
