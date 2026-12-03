"""
Convert the OLD processed Capture-24 arrays (make_capture24.py output: non-overlapping 10 s
windows at 100 Hz, X (N,1000,3), plus Y, pid, time) into the new 30 Hz layout used by
finetune_capture24.py, for BOTH 10 s and 30 s windows -- no raw csv.gz needed.

  python data_parsing/convert_old_capture24.py \
      --src /dcs05/ciprian/smart/ssl-wearables/capture24_100hz_w10_o0 \
      --out_dir /dcs05/ciprian/smart/capture24_30hz --label_name Walmsley2020

Run it where the old files live (it only needs numpy, scipy, pandas), then copy out_dir
(~3.3x smaller than the source) to the new cluster.

How it works
  * Windows are consecutive pieces of one recording when they belong to the same participant
    and their start times differ by exactly 10 s. Such a "run" is stitched back together and
    resampled 100 -> 30 Hz ONCE with the same anti-aliased filter as make_capture24_30hz.py
    (so there are no per-window edge effects, except at the two ends of each run).
  * 10 s dataset: every old window, resampled.
  * 30 s dataset: within a run, three consecutive windows with the SAME label form one 30 s
    window (greedy, non-overlapping).
Limits
  * Only the one label scheme that was stored in Y (e.g. Walmsley2020) is available.
  * Needs time.npy (the *_small subset has none).
Output (out_dir/w10, out_dir/w30): X.npy, pid.npy, time.npy, Y_<label_name>.npy, summary.txt
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_capture24_30hz import resample_to_30hz  # noqa: E402

WIN_SRC = 1000  # 10 s at 100 Hz
WIN_OUT = 300
TOL_S = 0.25


def find_runs(pid, tsec):
    """(start, end) index pairs of windows that continue each other in time."""
    cont = (pid[1:] == pid[:-1]) & (np.abs(np.diff(tsec) - 10.0) < TOL_S)
    brk = np.where(~cont)[0] + 1
    return list(zip(np.r_[0, brk], np.r_[brk, len(pid)]))


def triples(labels, s, e):
    """greedy non-overlapping triples of consecutive windows [j,j+1,j+2] with one label"""
    out, j = [], s
    while j + 2 < e:
        if labels[j] == labels[j + 1] == labels[j + 2]:
            out.append(j)
            j += 3
        else:
            j += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--label_name", default="Walmsley2020", help="name used in Y_<name>.npy")
    ap.add_argument("--src_hz", type=int, default=100)
    a = ap.parse_args()
    assert a.src_hz * 10 == WIN_SRC, "source windows must be 10 s"

    X = np.load(os.path.join(a.src, "X.npy"), mmap_mode="r")
    Y = np.load(os.path.join(a.src, "Y.npy"), allow_pickle=True).astype(str)
    pid = np.load(os.path.join(a.src, "pid.npy"), allow_pickle=True).astype(str)
    T = np.load(os.path.join(a.src, "time.npy"), allow_pickle=True).astype("datetime64[ns]")
    N = len(X)
    assert X.shape[1:] == (WIN_SRC, 3), "expected (N,1000,3), got %s" % (X.shape,)
    assert len(Y) == len(pid) == len(T) == N, "array lengths differ"
    print("source:", X.shape, "labels:", dict(pd.Series(Y).value_counts()))
    tsec = T.astype(np.int64) / 1e9

    # the source must be ordered by participant then time for runs to be contiguous in memory
    order_ok = ((pid[1:] != pid[:-1]) | (np.diff(tsec) > 0)).all()
    if not order_ok:
        raise SystemExit("windows are not sorted by (participant, time); sort them first")

    runs = find_runs(pid, tsec)
    idx30 = np.array([j for s, e in runs for j in triples(Y, s, e)], dtype=np.int64)
    print("runs: %d (median length %d windows); 10 s windows: %d; 30 s windows: %d" % (len(runs), int(np.median([e - s for s, e in runs])), N, len(idx30)))

    paths = {}
    for W, n in ((10, N), (30, len(idx30))):
        d = os.path.join(a.out_dir, "w%d" % W)
        os.makedirs(d, exist_ok=True)
        paths[W] = d
    mm10 = np.lib.format.open_memmap(os.path.join(paths[10], "X.npy"), mode="w+", dtype="f4", shape=(N, WIN_OUT, 3))
    mm30 = np.lib.format.open_memmap(os.path.join(paths[30], "X.npy"), mode="w+", dtype="f4", shape=(len(idx30), 3 * WIN_OUT, 3))
    pos30 = {int(j): k for k, j in enumerate(idx30)}

    for r, (s, e) in enumerate(runs):
        x = np.asarray(X[s:e], dtype=np.float64).reshape((e - s) * WIN_SRC, 3)
        x30 = resample_to_30hz(x, a.src_hz)[: (e - s) * WIN_OUT].reshape(e - s, WIN_OUT, 3)
        mm10[s:e] = x30
        for j in range(s, e - 2):
            k = pos30.get(j)
            if k is not None:
                mm30[k] = x30[j - s : j - s + 3].reshape(3 * WIN_OUT, 3)
        if (r + 1) % 200 == 0 or r + 1 == len(runs):
            print("run %d/%d" % (r + 1, len(runs)), flush=True)
    mm10.flush()
    mm30.flush()

    for W, sel in ((10, np.arange(N)), (30, idx30)):
        d = paths[W]
        np.save(os.path.join(d, "pid.npy"), pid[sel])
        np.save(os.path.join(d, "time.npy"), T[sel])
        np.save(os.path.join(d, "Y_%s.npy" % a.label_name), Y[sel])
        lines = ["window: %d s (converted from old %d Hz 10 s windows)" % (W, a.src_hz),
                 "windows: %d, participants: %d" % (len(sel), len(np.unique(pid[sel]))),
                 "\n%s window counts:\n%s" % (a.label_name, pd.Series(Y[sel]).value_counts().to_string())]
        open(os.path.join(d, "summary.txt"), "w").write("\n".join(lines) + "\n")
        print("\n".join(lines))


if __name__ == "__main__":
    main()
