"""
Minute-level activity predictions for NHANES raw accelerometry with a model
fine-tuned by finetune_capture24.py.

Pipeline per participant
  raw 80 Hz csv(s) -> split into contiguous segments (gaps > --max_gap s)
  -> interpolate onto a uniform 80 Hz grid (fills the 1-sample-per-minute gap)
  -> anti-aliased resample to 30 Hz (same resample_to_30hz as Capture-24)
  -> windows of W = 10 or 30 s aligned to W-second clock boundaries (6 or 2 per minute)
  -> model softmax per window; HMM (fitted on Capture-24 validation subjects) smooths the
     window label sequence
  -> minute: pred = argmax of the mean window probabilities,
             pred_hmm = most frequent HMM-smoothed window label

Input layout (edit `read_participant` if your files differ)
  --raw_root/<anything containing SEQN>/*.csv[.gz]      hourly files per participant, or
  --raw_root/<SEQN>.csv[.gz]                            one file per participant
  columns: HEADER_TIMESTAMP (or time/timestamp), X, Y, Z   [g]
  e.g. pax_g/64594.csv.gz:  2000-01-07T17:30:00.013Z,0.818,-0.305,-0.346
  (run once per cycle folder, e.g. pax_g and pax_h; SEQNs are unique across cycles)

Output: <out_dir>/<SEQN>.csv.gz, one row per minute:
  seqn, minute, n_windows, pred, pred_hmm, p_<class>..., enmo_mg, sd_g, flat_frac, n_raw
  (non-wear and MIMS come from PAXMIN and are joined separately)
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
from sslearning.activity_utils import ActivityHMM, aggregate_minutes  # noqa: E402
from make_capture24_30hz import resample_to_30hz  # noqa: E402

SRC_HZ = 80
TARGET_HZ = 30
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


CHUNK_ROWS = 2_000_000  # rows parsed at a time (a full participant is ~56 M rows)


def read_participant(files, chunk_rows=None, max_rows=None):
    """-> DataFrame(t[datetime64[ns]], x, y, z), strictly increasing in time.
    Reads in chunks and converts timestamps immediately, so memory stays at
    ~20 bytes/row instead of holding millions of Python strings."""
    chunk_rows = chunk_rows or CHUNK_ROWS
    T, XYZ = [], []
    n_read = 0
    for f in files:
        if max_rows and n_read >= max_rows:
            break
        head = pd.read_csv(f, nrows=0)
        cols = {c.lower(): c for c in head.columns}
        tcol = next((cols[n] for n in TS_NAMES if n in cols), None)
        if tcol is None or not all(a in cols for a in "xyz"):
            raise ValueError("%s: need timestamp + x,y,z columns, got %s" % (f, list(head.columns)))
        use = [tcol, cols["x"], cols["y"], cols["z"]]
        dt = {cols[a]: "f4" for a in "xyz"}
        for ch in pd.read_csv(f, usecols=use, dtype=dt, chunksize=chunk_rows):
            # utc=True accepts both '2000-01-07T17:30:00.013Z' and '2000-01-07 17:30:00.013'
            t = pd.to_datetime(ch[tcol], utc=True)
            T.append(t.values.astype("datetime64[ns]"))
            XYZ.append(ch[[cols["x"], cols["y"], cols["z"]]].values.astype("f4"))
            n_read += len(ch)
            if max_rows and n_read >= max_rows:
                break
    t = np.concatenate(T)
    xyz = np.concatenate(XYZ)
    if max_rows:
        t, xyz = t[:max_rows], xyz[:max_rows]
    if len(t) > 1 and not (np.diff(t.astype(np.int64)) > 0).all():
        order = np.argsort(t, kind="stable")
        t, xyz = t[order], xyz[order]
        keep = np.r_[True, np.diff(t.astype(np.int64)) > 0]  # drop duplicate timestamps
        t, xyz = t[keep], xyz[keep]
    return pd.DataFrame({"t": t, "x": xyz[:, 0], "y": xyz[:, 1], "z": xyz[:, 2]})


# ----------------------------------------------------------------------------
# signal -> windows
# ----------------------------------------------------------------------------
def make_windows(d, src_hz=SRC_HZ, max_gap=1.0, win_sec=10):
    """Returns X (n,300,3) float32, t0 (n,) datetime64[ns] window starts, and QC
    arrays computed on the RAW samples of each window."""
    WIN_SEC = win_sec
    WIN_OUT = TARGET_HZ * win_sec
    t = d["t"].values.astype("datetime64[ns]").astype(np.int64) / 1e9  # seconds
    xyz = d[["x", "y", "z"]].values.astype(np.float64)
    brk = np.where(np.diff(t) > max_gap)[0] + 1
    starts = np.r_[0, brk]
    ends = np.r_[brk, len(t)]
    Xs, T0, FLAT, SD, NRAW, ENMO = [], [], [], [], [], []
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
        bounds = np.searchsorted(ts, first + np.arange(n_win + 1) * WIN_SEC, side="left")
        for k in range(n_win):
            w = xs[bounds[k] : bounds[k + 1]]  # raw samples in [window start, next window start)
            NRAW.append(len(w))
            if len(w) > 0:
                ENMO.append(float(np.maximum(np.linalg.norm(w, axis=1) - 1.0, 0).mean() * 1000.0))
            else:
                ENMO.append(np.nan)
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
    qc = pd.DataFrame({"n_raw": NRAW, "flat_frac": FLAT, "sd_g": SD, "enmo_mg": ENMO})
    return X, t0, qc


@torch.no_grad()
def predict_windows(model, X, dev, bs=2048):
    out = []
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(X[i : i + bs]).to(dev, dtype=torch.float).permute(0, 2, 1)
        out.append(torch.softmax(model(xb), dim=1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 1))


def to_minutes(t0, prob, qc, hmm_labels, classes, seqn):
    pid = np.full(len(t0), seqn)
    m = aggregate_minutes(pid, t0, prob, hmm_labels)
    q = qc.copy()
    q["minute"] = pd.to_datetime(t0).floor("min")
    qm = q.groupby("minute").agg(
        enmo_mg=("enmo_mg", "mean"), sd_g=("sd_g", "mean"), flat_frac=("flat_frac", "mean"), n_raw=("n_raw", "sum")
    ).reset_index()
    m = m.merge(qm, on="minute", how="left")
    names = np.array(classes)
    m["pred"], m["pred_hmm"] = names[m["pred"].values], names[m["pred_hmm"].values]
    m = m.rename(columns=dict(pid="seqn", **{"p%d" % k: "p_" + c for k, c in enumerate(classes)}))
    cols = ["seqn", "minute", "n_windows", "pred", "pred_hmm"] + ["p_" + c for c in classes] + ["enmo_mg", "sd_g", "flat_frac", "n_raw"]
    return m[cols]


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_root", required=True)
    ap.add_argument("--model_dir", required=True, nargs="+", help="dir(s) with best.pt, label_mapping.json, hmm.npz (a *_final_fold0 run). Several models of the SAME window length share one read+resample pass; give one --out_dir per model, in the same order")
    ap.add_argument("--window_sec", type=int, required=True, choices=[10, 30], help="must match the model in --model_dir")
    ap.add_argument("--out_dir", required=True, nargs="+")
    ap.add_argument("--src_hz", type=int, default=SRC_HZ)
    ap.add_argument("--max_gap", type=float, default=1.0, help="seconds; larger gaps split the recording")
    ap.add_argument("--task_id", type=int, default=0)
    ap.add_argument("--n_tasks", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="debug: first N participants of this task")
    ap.add_argument("--gpu", type=int, default=0, help="-1 = cpu")
    a = ap.parse_args()

    if len(a.model_dir) != len(a.out_dir):
        raise SystemExit("need one --out_dir per --model_dir (%d vs %d)" % (len(a.model_dir), len(a.out_dir)))
    dev = torch.device("cuda:%d" % a.gpu if a.gpu >= 0 and torch.cuda.is_available() else "cpu")
    models = []  # (out_dir, classes, model, hmm)
    for mdir, odir in zip(a.model_dir, a.out_dir):
        os.makedirs(odir, exist_ok=True)
        mapping = json.load(open(os.path.join(mdir, "label_mapping.json")))
        classes = [c for c, _ in sorted(mapping.items(), key=lambda kv: kv[1])]
        meta = json.load(open(os.path.join(mdir, "model_meta.json")))
        if meta.get("window_sec") != a.window_sec:
            raise SystemExit("model in %s was trained with window_sec=%s, not %d" % (mdir, meta.get("window_sec"), a.window_sec))
        model = build_model(len(classes), a.window_sec)
        model.load_state_dict(torch.load(os.path.join(mdir, "best.pt"), map_location="cpu"))
        model.to(dev).eval()
        models.append((odir, classes, model, ActivityHMM.load(os.path.join(mdir, "hmm.npz"))))
        print("model classes:", classes, "device:", dev, "->", odir)

    parts = find_participants(a.raw_root)
    ids = sorted(parts)[a.task_id :: a.n_tasks]
    if a.limit:
        ids = ids[: a.limit]
    print("participants found: %d ; this task: %d" % (len(parts), len(ids)))
    done = []
    for k, seqn in enumerate(ids):
        todo = [m for m in models if not os.path.exists(os.path.join(m[0], "%s.csv.gz" % seqn))]
        if not todo:
            continue
        try:
            d = read_participant(parts[seqn])
            X, t0, qc = make_windows(d, a.src_hz, a.max_gap, a.window_sec)
            if len(X) == 0:
                print("[%d/%d] %s: no usable windows" % (k + 1, len(ids), seqn))
                continue
            pid_arr = np.full(len(t0), seqn)
            for odir, classes, model, hmm in todo:
                outp = os.path.join(odir, "%s.csv.gz" % seqn)
                prob = predict_windows(model, X, dev)
                hmm_lab = hmm.smooth(prob.argmax(1), pid_arr, t0, a.window_sec)
                m = to_minutes(t0, prob, qc, hmm_lab, classes, seqn)
                m.to_csv(outp + ".tmp", index=False, compression="gzip")
                os.replace(outp + ".tmp", outp)
            done.append(seqn)
            print("[%d/%d] %s: %d windows -> %d minutes (%d model(s))" % (k + 1, len(ids), seqn, len(X), len(m), len(todo)), flush=True)
        except Exception as e:  # keep going; failures are listed at the end
            print("[%d/%d] %s FAILED: %r" % (k + 1, len(ids), seqn, e), flush=True)
            for odir in a.out_dir:
                with open(os.path.join(odir, "failed_%d.txt" % a.task_id), "a") as f:
                    f.write("%s\t%r\n" % (seqn, e))
    for odir in a.out_dir:
        with open(os.path.join(odir, "done_%d.txt" % a.task_id), "w") as f:
            f.write("\n".join(done) + "\n")


if __name__ == "__main__":
    main()
