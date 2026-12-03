"""
Capture-24 -> 30 Hz, 10-second windows, with BOTH label schemes.

Why this differs from make_capture24.py
---------------------------------------
* Resamples 100 Hz -> 30 Hz with an anti-aliased polyphase filter
  (scipy.signal.resample_poly, up=3 / down=10) applied to the whole recording
  (not window by window, so there are no edge artefacts), instead of the
  unfiltered linear interpolation inside downstream_task_evaluation*.py.
  The *same* resampling function is meant to be used for NHANES (80 Hz -> 30 Hz,
  up=3 / down=8) so that both datasets go through an identical front end.
* Output is already at the model's input size (N, 300, 3), ~3.3x smaller.
* Stores Walmsley2020 and Willetts2018 labels side by side, plus the raw
  annotation code, so no re-processing is needed to try another scheme.

Usage
-----
python data_parsing/make_capture24_30hz.py \
    --raw_dir /path/to/capture24/ \
    --out_dir /path/to/capture24_30hz_w10 \
    --workers 8

raw_dir must contain P001.csv.gz ... (columns: time,x,y,z,annotation) and
annotation-label-dictionary.csv (either directly or in a `data/` subfolder).

Output (out_dir):
  X.npy                    (N, 300, 3) float32, in g, channels = x,y,z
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
WINDOW_SEC = 10
DURATION_TOL = 0.01  # window must span 10 s +- 1 % in the original timestamps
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
    path, src_hz, ann_to_code = args
    pid = re.search(r"(P\d{3})", os.path.basename(path), flags=re.IGNORECASE).group()
    win_src = src_hz * WINDOW_SEC
    win_out = TARGET_HZ * WINDOW_SEC

    df = pd.read_csv(
        path,
        parse_dates=["time"],
        dtype={"x": "f4", "y": "f4", "z": "f4", "annotation": "str"},
    )
    n_win = len(df) // win_src
    if n_win == 0:
        return pid, None
    n_use = n_win * win_src

    xyz = df[["x", "y", "z"]].values[:n_use]
    t = df["time"].values[:n_use].astype("datetime64[ns]").astype(np.int64)
    ann = df["annotation"].values[:n_use]

    # --- window quality checks (on original 100 Hz samples) ---
    bad_xyz = np.isnan(xyz).any(axis=1).reshape(n_win, win_src).any(axis=1)

    ann_null = pd.isnull(ann)
    codes = np.full(n_use, -1, dtype=np.int32)
    ok = ~ann_null
    codes[ok] = pd.Series(ann[ok]).map(ann_to_code).fillna(-1).astype(np.int32).values
    codes_w = codes.reshape(n_win, win_src)
    unlabeled = (codes_w < 0).any(axis=1)  # any NaN / unknown annotation
    mixed = (codes_w.min(axis=1) != codes_w.max(axis=1))  # annotation changes in window

    t_w = t.reshape(n_win, win_src)
    span = (t_w[:, -1] - t_w[:, 0]) / 1e9
    # last sample is 1/fs before the end of the 10 s window
    target = WINDOW_SEC - 1.0 / src_hz
    bad_time = np.abs(span - target) > DURATION_TOL * WINDOW_SEC

    good = ~(bad_xyz | unlabeled | mixed | bad_time)
    if not good.any():
        return pid, None

    # --- resample whole recording once (NaNs filled so they don't spread) ---
    xyz_f = pd.DataFrame(xyz).interpolate(limit_direction="both").fillna(0).values
    xyz30 = resample_to_30hz(xyz_f, src_hz)[: n_win * win_out]
    xyz30 = xyz30.reshape(n_win, win_out, 3)

    X = xyz30[good]
    code = codes_w[good, 0]
    T = t_w[good, 0].astype("datetime64[ns]")
    return pid, (X, code, T)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", required=True)
    ap.add_argument("--out_dir", required=True)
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

    jobs = [(f, a.src_hz, ann_to_code) for f in files]
    Xs, Cs, Ts, Ps = [], [], [], []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for k, (pid, res) in enumerate(ex.map(process_file, jobs)):
            n = 0 if res is None else len(res[0])
            print("[%d/%d] %s: %d windows" % (k + 1, len(files), pid, n), flush=True)
            if res is None:
                continue
            X, code, T = res
            Xs.append(X)
            Cs.append(code)
            Ts.append(T)
            Ps.append(np.full(len(X), pid))

    X = np.concatenate(Xs)
    code = np.concatenate(Cs)
    T = np.concatenate(Ts)
    P = np.concatenate(Ps)

    os.makedirs(a.out_dir, exist_ok=True)
    np.save(os.path.join(a.out_dir, "X.npy"), X)
    np.save(os.path.join(a.out_dir, "pid.npy"), P)
    np.save(os.path.join(a.out_dir, "time.npy"), T)
    np.save(os.path.join(a.out_dir, "annotation_code.npy"), code)
    with open(os.path.join(a.out_dir, "annotation_codes.json"), "w") as f:
        json.dump({str(i): s for i, s in enumerate(ann_list)}, f, indent=1)
    lines = ["X shape: %s" % (X.shape,), "participants: %d" % len(np.unique(P))]
    for c in LABEL_COLS:
        name = c.split(":")[1]
        Y = ann_df[c].values[code].astype(str)
        np.save(os.path.join(a.out_dir, "Y_%s.npy" % name), Y)
        lines.append("\n%s window counts:\n%s" % (name, pd.Series(Y).value_counts().to_string()))
    summary = "\n".join(lines)
    print(summary)
    with open(os.path.join(a.out_dir, "summary.txt"), "w") as f:
        f.write(summary + "\n")


if __name__ == "__main__":
    main()
