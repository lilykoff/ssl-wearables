"""
Capture-24 -> 30 Hz windows (10 s and/or 30 s), with BOTH label schemes.

Why this differs from make_capture24.py
---------------------------------------
* Resamples 100 Hz -> 30 Hz with an anti-aliased polyphase filter
  (scipy.signal.resample_poly, up=3 / down=10) applied to the whole recording
  (not window by window, so there are no edge artefacts), instead of the
  unfiltered linear interpolation inside downstream_task_evaluation*.py.
  The *same* resampling function is meant to be used for NHANES (80 Hz -> 30 Hz,
  up=3 / down=8) so that both datasets go through an identical front end.
* Output is already at the model's input size (N, 30*W, 3), ~3.3x smaller.
* Window length W = 10 and 30 s are produced in the same pass (10 s -> harnet10,
  30 s -> harnet30 as in OxWearables/ssl-ukb).
* Stores Walmsley2020 and Willetts2018 labels side by side, plus the raw
  annotation code, so no re-processing is needed to try another scheme.

Usage
-----
python data_parsing/make_capture24_30hz.py \
    --raw_dir /path/to/capture24/ \
    --out_dir /path/to/capture24_30hz \
    --window_secs 10 30 --workers 8

raw_dir must contain P001.csv.gz ... (columns: time,x,y,z,annotation) and
annotation-label-dictionary.csv (either directly or in a `data/` subfolder).

Output (out_dir/w<W>/ for each window length W; both are made from one read):
  X.npy                    (N, 30*W, 3) float32, in g, channels = x,y,z
  pid.npy                  (N,) 'P001', ...
  time.npy                 (N,) datetime64[ns], start of each window
  Y_Walmsley2020.npy       (N,) str   (sleep / sedentary / light / moderate-vigorous)
  Y_Willetts2018.npy       (N,) str
  annotation_code.npy      (N,) int32 index into annotation_codes.json
  annotation_codes.json    {code: raw annotation string}
  summary.txt
"""
import argparse
import glob
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.signal import resample_poly

SRC_HZ = 100
TARGET_HZ = 30
DURATION_TOL = 0.01  # window must span W s +- 1 % in the original timestamps
LABEL_COLS = ["label:Walmsley2020", "label:Willetts2018"]


def resample_to_30hz(xyz, src_hz, target_hz=TARGET_HZ):
    """Anti-aliased resampling of an (n, 3) array. Shared with NHANES inference."""
    g = np.gcd(int(src_hz), int(target_hz))
    up, down = int(target_hz) // g, int(src_hz) // g
    return resample_poly(xyz, up, down, axis=0, padtype="line").astype(np.float32)


def find_files(raw_dir):
    files = sorted(glob.glob(os.path.join(raw_dir, "P*.csv.gz")))
    if not files:
        files = sorted(glob.glob(os.path.join(raw_dir, "data", "P*.csv.gz")))
    if not files:
        raise FileNotFoundError("No P*.csv.gz found under %s" % raw_dir)
    return files


def process_file(args):
    path, src_hz, ann_to_code, window_secs = args
    pid = re.search(r"(P\d{3})", os.path.basename(path), flags=re.IGNORECASE).group()

    df = pd.read_csv(
        path,
        parse_dates=["time"],
        dtype={"x": "f4", "y": "f4", "z": "f4", "annotation": "str"},
    )
    xyz_all = df[["x", "y", "z"]].values
    t_all = df["time"].values.astype("datetime64[ns]").astype(np.int64)
    ann_all = df["annotation"].values
    codes_all = np.full(len(df), -1, dtype=np.int32)
    ok = ~pd.isnull(ann_all)
    codes_all[ok] = pd.Series(ann_all[ok]).map(ann_to_code).fillna(-1).astype(np.int32).values

    # --- resample the whole recording once (NaNs filled so they don't spread) ---
    xyz_f = pd.DataFrame(xyz_all).interpolate(limit_direction="both").fillna(0).values
    xyz30 = resample_to_30hz(xyz_f, src_hz)

    out = {}
    for W in window_secs:
        win_src, win_out = src_hz * W, TARGET_HZ * W
        n_win = len(df) // win_src
        if n_win == 0:
            continue
        n_use = n_win * win_src

        # --- window quality checks (on original samples) ---
        bad_xyz = np.isnan(xyz_all[:n_use]).any(axis=1).reshape(n_win, win_src).any(axis=1)
        codes_w = codes_all[:n_use].reshape(n_win, win_src)
        unlabeled = (codes_w < 0).any(axis=1)  # any NaN / unknown annotation
        mixed = codes_w.min(axis=1) != codes_w.max(axis=1)  # annotation changes in window
        t_w = t_all[:n_use].reshape(n_win, win_src)
        span = (t_w[:, -1] - t_w[:, 0]) / 1e9
        target = W - 1.0 / src_hz  # last sample is 1/fs before the end of the window
        bad_time = np.abs(span - target) > DURATION_TOL * W
        good = ~(bad_xyz | unlabeled | mixed | bad_time)
        if not good.any():
            continue

        X = xyz30[: n_win * win_out].reshape(n_win, win_out, 3)[good]
        out[W] = (X, codes_w[good, 0], t_w[good, 0].astype("datetime64[ns]"))
    return pid, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--window_secs", type=int, nargs="+", default=[10, 30], help="window lengths (s)")
    ap.add_argument("--src_hz", type=int, default=SRC_HZ)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max_files", type=int, default=0, help="debug: only first N files")
    a = ap.parse_args()

    files = find_files(a.raw_dir)
    if a.max_files:
        files = files[: a.max_files]

    dict_path = os.path.join(a.raw_dir, "annotation-label-dictionary.csv")
    if not os.path.exists(dict_path):
        dict_path = os.path.join(a.raw_dir, "data", "annotation-label-dictionary.csv")
    ann_df = pd.read_csv(dict_path, index_col="annotation")
    for c in LABEL_COLS:
        if c not in ann_df.columns:
            raise KeyError("%s not in %s (have %s)" % (c, dict_path, list(ann_df.columns)))
    ann_list = list(ann_df.index)
    ann_to_code = {s: i for i, s in enumerate(ann_list)}

    jobs = [(f, a.src_hz, ann_to_code, a.window_secs) for f in files]
    acc = {W: {"X": [], "C": [], "T": [], "P": []} for W in a.window_secs}
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for k, (pid, res) in enumerate(ex.map(process_file, jobs)):
            print("[%d/%d] %s: %s" % (k + 1, len(files), pid, {W: len(res[W][0]) if W in res else 0 for W in a.window_secs}), flush=True)
            for W, (X, code, T) in res.items():
                acc[W]["X"].append(X)
                acc[W]["C"].append(code)
                acc[W]["T"].append(T)
                acc[W]["P"].append(np.full(len(X), pid))

    for W in a.window_secs:
        d = os.path.join(a.out_dir, "w%d" % W)
        os.makedirs(d, exist_ok=True)
        X = np.concatenate(acc[W]["X"])
        code = np.concatenate(acc[W]["C"])
        T = np.concatenate(acc[W]["T"])
        P = np.concatenate(acc[W]["P"])
        np.save(os.path.join(d, "X.npy"), X)
        np.save(os.path.join(d, "pid.npy"), P)
        np.save(os.path.join(d, "time.npy"), T)
        np.save(os.path.join(d, "annotation_code.npy"), code)
        with open(os.path.join(d, "annotation_codes.json"), "w") as f:
            json.dump({str(i): s for i, s in enumerate(ann_list)}, f, indent=1)
        lines = ["window: %d s" % W, "X shape: %s" % (X.shape,), "participants: %d" % len(np.unique(P))]
        for c in LABEL_COLS:
            name = c.split(":")[1]
            Y = ann_df[c].values[code].astype(str)
            np.save(os.path.join(d, "Y_%s.npy" % name), Y)
            lines.append("\n%s window counts:\n%s" % (name, pd.Series(Y).value_counts().to_string()))
        summary = "\n".join(lines)
        print(summary)
        with open(os.path.join(d, "summary.txt"), "w") as f:
            f.write(summary + "\n")


if __name__ == "__main__":
    main()
