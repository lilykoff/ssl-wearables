"""
Minute-level activity predictions for NHANES raw accelerometry with a model
fine-tuned by finetune_capture24.py.

Pipeline per participant
  raw 80 Hz csv(s) -> split into contiguous segments (gaps > --max_gap s)
  -> interpolate onto a uniform 80 Hz grid (fills the 1-sample-per-minute gap)
  -> anti-aliased resample to 30 Hz (same resample_to_30hz as Capture-24)
  -> 10 s windows aligned to 10 s clock boundaries (6 per minute)
  -> model softmax -> mean of the 6 window probabilities per minute -> argmax

Input layout (edit `read_participant` if your files differ)
  --raw_root/<anything containing SEQN>/*.csv[.gz]      hourly files per participant, or
  --raw_root/<SEQN>.csv[.gz]                            one file per participant
  columns: HEADER_TIMESTAMP (or time/timestamp), X, Y, Z   [g]

Output: <out_dir>/<SEQN>.csv.gz, one row per minute:
  seqn, minute, n_windows, pred, p_<class>..., flat_frac, sd_g, + QC columns
and <out_dir>/done_<task>.txt.

Array jobs: --task_id i --n_tasks N processes participants i, i+N, ...
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_parsing"))
from finetune_capture24 import build_model  # noqa: E402
from make_capture24_30hz import resample_to_30hz  # noqa: E402

SRC_HZ = 80
WIN_SEC = 10
WIN_OUT = 300
TS_NAMES = ("header_timestamp", "timestamp", "time", "datetime")


# ----------------------------------------------------------------------------
# reading
# ----------------------------------------------------------------------------
def find_participants(raw_root):
    """Return {seqn: [files...]}. A participant is a directory or a file whose
    name contains a number (SEQN)."""
    out = {}
    for entry in sorted(os.listdir(raw_root)):
        path = os.path.join(raw_root, entry)
        m = re.search(r"(\d{4,6})", entry)
        if not m:
            continue
        seqn = m.group(1)
        if os.path.isdir(path):
            files = sorted(glob.glob(os.path.join(path, "**", "*.csv*"), recursive=True))
            files = [f for f in files if "log" not in os.path.basename(f).lower()]
        elif re.search(r"\.csv(\.gz|\.bz2)?$", entry) and "log" not in entry.lower():
            files = [path]
        else:
            continue
        if files:
            out.setdefault(seqn, []).extend(files)
    return out


def read_participant(files):
    """-> DataFrame(t[datetime64[ns]], x, y, z) sorted by time, duplicates removed."""
    parts = []
    for f in files:
        df = pd.read_csv(f)
        cols = {c.lower(): c for c in df.columns}
        tcol = next((cols[n] for n in TS_NAMES if n in cols), None)
        if tcol is None or not all(a in cols for a in "xyz"):
            raise ValueError("%s: need timestamp + x,y,z columns, got %s" % (f, list(df.columns)))
        parts.append(
            pd.DataFrame(
                {
                    "t": pd.to_datetime(df[tcol]),
                    "x": df[cols["x"]].astype("f4"),
                    "y": df[cols["y"]].astype("f4"),
                    "z": df[cols["z"]].astype("f4"),
                }
            )
        )
    d = pd.concat(parts, ignore_index=True).sort_values("t")
    return d.drop_duplicates("t").reset_index(drop=True)


# ----------------------------------------------------------------------------
# signal -> windows
# ----------------------------------------------------------------------------
def make_windows(d, src_hz=SRC_HZ, max_gap=1.0):
    """Returns X (n,300,3) float32, t0 (n,) datetime64[ns] window starts, and QC
    arrays computed on the RAW samples of each window."""
    t = d["t"].values.astype("datetime64[ns]").astype(np.int64) / 1e9  # seconds
    xyz = d[["x", "y", "z"]].values.astype(np.float64)
    brk = np.where(np.diff(t) > max_gap)[0] + 1
    starts = np.r_[0, brk]
    ends = np.r_[brk, len(t)]
    Xs, T0, FLAT, SD, NRAW = [], [], [], [], []
    for s, e in zip(starts, ends):
        ts, xs = t[s:e], xyz[s:e]
        first = np.ceil(ts[0] / WIN_SEC) * WIN_SEC  # align to 10 s boundary
        n_win = int(np.floor((ts[-1] - first) / WIN_SEC))
        if n_win < 1:
            continue
        n = n_win * WIN_SEC * src_hz
        grid = first + np.arange(n) / src_hz
        g = np.stack([np.interp(grid, ts, xs[:, k]) for k in range(3)], axis=1)
        x30 = resample_to_30hz(g, src_hz)[: n_win * WIN_OUT].reshape(n_win, WIN_OUT, 3)
        Xs.append(x30)
        T0.append((first + np.arange(n_win) * WIN_SEC) * 1e9)
        # QC on the raw samples that fall in each window (idle-sleep => repeated values)
        idx = np.searchsorted(ts, grid[:: WIN_SEC * src_hz])
        for k, i0 in enumerate(idx):
            i1 = np.searchsorted(ts, grid[min(n - 1, (k + 1) * WIN_SEC * src_hz - 1)], side="right")
            w = xs[i0:i1]
            NRAW.append(len(w))
            if len(w) > 1:
                FLAT.append(float(np.mean((np.diff(w, axis=0) == 0).all(axis=1))))
                SD.append(float(np.linalg.norm(w, axis=1).std()))
            else:
                FLAT.append(np.nan)
                SD.append(np.nan)
    if not Xs:
        return np.zeros((0, WIN_OUT, 3), "f4"), np.array([], "datetime64[ns]"), None
    X = np.concatenate(Xs).astype("f4")
    t0 = np.concatenate(T0).astype(np.int64).astype("datetime64[ns]")
    qc = pd.DataFrame({"n_raw": NRAW, "flat_frac": FLAT, "sd_g": SD})
    return X, t0, qc


@torch.no_grad()
def predict_windows(model, X, dev, bs=2048):
    out = []
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(X[i : i + bs]).to(dev, dtype=torch.float).permute(0, 2, 1)
        out.append(torch.softmax(model(xb), dim=1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 1))


def to_minutes(t0, prob, qc, classes, seqn):
    df = pd.DataFrame(prob, columns=["p_" + c for c in classes])
    df["minute"] = pd.to_datetime(t0).floor("min")
    df["flat_frac"], df["sd_g"], df["n_raw"] = qc["flat_frac"].values, qc["sd_g"].values, qc["n_raw"].values
    g = df.groupby("minute")
    m = g[["p_" + c for c in classes]].mean()
    m["n_windows"] = g.size()
    m["pred"] = np.array(classes)[m[["p_" + c for c in classes]].values.argmax(1)]
    m["flat_frac"] = g["flat_frac"].mean()
    m["sd_g"] = g["sd_g"].mean()
    m["n_raw"] = g["n_raw"].sum()
    m.insert(0, "seqn", seqn)
    return m.reset_index()


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_root", required=True)
    ap.add_argument("--model_dir", required=True, help="dir with best.pt + label_mapping.json (a *_final_fold0 run)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--src_hz", type=int, default=SRC_HZ)
    ap.add_argument("--max_gap", type=float, default=1.0, help="seconds; larger gaps split the recording")
    ap.add_argument("--task_id", type=int, default=0)
    ap.add_argument("--n_tasks", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="debug: first N participants of this task")
    ap.add_argument("--gpu", type=int, default=0, help="-1 = cpu")
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    dev = torch.device("cuda:%d" % a.gpu if a.gpu >= 0 and torch.cuda.is_available() else "cpu")
    mapping = json.load(open(os.path.join(a.model_dir, "label_mapping.json")))
    classes = [c for c, _ in sorted(mapping.items(), key=lambda kv: kv[1])]
    model = build_model(len(classes))
    model.load_state_dict(torch.load(os.path.join(a.model_dir, "best.pt"), map_location="cpu"))
    model.to(dev).eval()
    print("model classes:", classes, "device:", dev)

    parts = find_participants(a.raw_root)
    ids = sorted(parts)[a.task_id :: a.n_tasks]
    if a.limit:
        ids = ids[: a.limit]
    print("participants found: %d ; this task: %d" % (len(parts), len(ids)))
    done = []
    for k, seqn in enumerate(ids):
        outp = os.path.join(a.out_dir, "%s.csv.gz" % seqn)
        if os.path.exists(outp):
            continue
        try:
            d = read_participant(parts[seqn])
            X, t0, qc = make_windows(d, a.src_hz, a.max_gap)
            if len(X) == 0:
                print("[%d/%d] %s: no usable windows" % (k + 1, len(ids), seqn))
                continue
            m = to_minutes(t0, predict_windows(model, X, dev), qc, classes, seqn)
            m.to_csv(outp + ".tmp", index=False, compression="gzip")
            os.replace(outp + ".tmp", outp)
            done.append(seqn)
            print("[%d/%d] %s: %d windows -> %d minutes" % (k + 1, len(ids), seqn, len(X), len(m)), flush=True)
        except Exception as e:  # keep going; failures are listed at the end
            print("[%d/%d] %s FAILED: %r" % (k + 1, len(ids), seqn, e), flush=True)
            with open(os.path.join(a.out_dir, "failed_%d.txt" % a.task_id), "a") as f:
                f.write("%s\t%r\n" % (seqn, e))
    with open(os.path.join(a.out_dir, "done_%d.txt" % a.task_id), "w") as f:
        f.write("\n".join(done) + "\n")


if __name__ == "__main__":
    main()
