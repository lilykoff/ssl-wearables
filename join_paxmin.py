"""
Join NHANES minute-level summary data (PAXPREDM wear status, MIMS, ...) onto the
minute-level activity predictions from predict_nhanes.py. CPU only, fast.

Summary files: <summary_dir>/<SEQN>.csv.gz with at least the columns
  SEQN, time (ISO timestamp of the minute start, clock aligned), PAXPREDM, PAXMTSM
and optionally PAXAISMM, PAXTSM, PAXQFM. (e.g. pax_g/62326.csv.gz)
Prediction files: <pred_dir>/<SEQN>.csv.gz with a `minute` column.

Added columns
  paxpredm        PAXPREDM code: 1 wake wear, 2 sleep wear, 3 non-wear, 4 unknown
  wear_status     wake_wear / sleep_wear / nonwear / unknown (NaN if the minute is not in PAXMIN)
  nonwear         True where PAXPREDM == 3, False where 1/2/4, NaN if no match
  mims            PAXMTSM (triaxial MIMS; -0.01 means not computed -> NaN)
  idle_sleep_samples  PAXAISMM: 80 Hz samples of the minute logged in ActiGraph idle sleep mode
  paxtsm, paxqfm  seconds with data in the minute, number of data-quality flags

Also writes <out_dir>/join_report.csv with, per participant, how many prediction minutes
found a partner in the summary file (should be ~100 %) and a consistency check of our
raw-sample count against PAXTSM.

Usage: python join_paxmin.py --pred_dir PRED --summary_dir SUMMARY --out_dir OUT
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

WEAR = {1: "wake_wear", 2: "sleep_wear", 3: "nonwear", 4: "unknown"}


def read_summary(path):
    s = pd.read_csv(path)
    tcol = "time" if "time" in s.columns else "minute"
    s["minute"] = pd.to_datetime(s[tcol], utc=True).dt.tz_localize(None)  # naive UTC, like our minutes
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_dir", required=True)
    ap.add_argument("--summary_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--task_id", type=int, default=0)
    ap.add_argument("--n_tasks", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    files = sorted(glob.glob(os.path.join(a.pred_dir, "*.csv.gz")))[a.task_id :: a.n_tasks]
    report = []
    for k, f in enumerate(files):
        seqn = os.path.basename(f).split(".")[0]
        sp = os.path.join(a.summary_dir, "%s.csv.gz" % seqn)
        if not os.path.exists(sp):
            print("[%d/%d] %s: no summary file %s" % (k + 1, len(files), seqn, sp))
            report.append({"seqn": seqn, "status": "no_summary_file"})
            continue
        p = pd.read_csv(f, parse_dates=["minute"])
        s = read_summary(sp)
        have = [c for c in ("PAXPREDM", "PAXMTSM", "PAXAISMM", "PAXTSM", "PAXQFM") if c in s.columns]
        s = s[["minute"] + have].drop_duplicates("minute")
        m = p.merge(s, on="minute", how="left", indicator=True)
        matched = (m["_merge"] == "both").values
        m = m.drop(columns="_merge")
        if "PAXPREDM" in m:
            m["paxpredm"] = m["PAXPREDM"]
            m["wear_status"] = m["PAXPREDM"].map(WEAR)
            m["nonwear"] = np.where(matched, m["PAXPREDM"] == 3, np.nan)
        if "PAXMTSM" in m:
            m["mims"] = m["PAXMTSM"].where(m["PAXMTSM"] >= 0)  # -0.01 = not computed
        if "PAXAISMM" in m:
            m["idle_sleep_samples"] = m["PAXAISMM"]
        if "PAXTSM" in m:
            m["paxtsm"] = m["PAXTSM"]
        if "PAXQFM" in m:
            m["paxqfm"] = m["PAXQFM"]
        m = m.drop(columns=[c for c in ("PAXPREDM", "PAXMTSM", "PAXAISMM", "PAXTSM", "PAXQFM") if c in m.columns])
        m.to_csv(os.path.join(a.out_dir, "%s.csv.gz" % seqn), index=False, compression="gzip")

        full = m[matched & (m["n_windows"] == m["n_windows"].max())] if len(m) else m
        rep = {
            "seqn": seqn, "status": "ok", "n_pred_minutes": len(p), "n_summary_minutes": len(s),
            "n_matched": int(matched.sum()), "frac_matched": float(matched.mean()) if len(p) else np.nan,
        }
        if "paxtsm" in m and "n_raw" in m and matched.sum() > 10:
            mm = m[matched & m["paxtsm"].notna() & m["n_raw"].notna()]
            rep["median_n_raw_minus_80xpaxtsm"] = float((mm["n_raw"] - 80 * mm["paxtsm"]).median())
        if "nonwear" in m:
            rep["frac_nonwear"] = float(m.loc[matched, "nonwear"].astype(float).mean()) if matched.any() else np.nan
        report.append(rep)
        if (k + 1) % 50 == 0 or k + 1 == len(files):
            print("[%d/%d] %s: matched %d/%d minutes" % (k + 1, len(files), seqn, matched.sum(), len(p)), flush=True)
    pd.DataFrame(report).to_csv(os.path.join(a.out_dir, "join_report_%d.csv" % a.task_id), index=False)


if __name__ == "__main__":
    main()
