"""
Compare raw-signal characteristics of NHANES (ActiGraph GT3X+, 80 Hz) with Capture-24
(Axivity AX3, 100 Hz) after the SAME 30 Hz / 10 s windowing, to spot domain shift before
trusting predictions.

  python compare_devices.py nhanes    --raw_root ../nhanes_80hz/data/csv/pax_g --n 10 --out diag/nhanes.npz
  python compare_devices.py capture24 --data_dir data/capture24_30hz/w10 --out diag/capture24.npz
  python compare_devices.py report    --nhanes diag/nhanes.npz --capture24 diag/capture24.npz --out_dir diag

The first two can run independently and in either order. `report` accepts either one alone.

What it measures (on 10 s windows):
  * stationary windows (every axis SD < 15 mg): their mean acceleration vector = gravity direction
    in sensor coordinates, and its length (should be 1.00 g; deviations = calibration/scale error)
  * which axis carries gravity and with which sign (axis conventions; mostly neutralised by the
    random axis-swap/rotation augmentation used in training, but good to know)
  * movement intensity (ENMO, mg) and window SD distributions (are 'light' and 'vigorous'
    comparable between devices?)
  * NHANES only: fraction of consecutive identical raw samples (ActiGraph idle sleep mode)
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data_parsing"))

STAT_SD_G = 0.015
MAX_KEEP = 200000
rng = np.random.RandomState(0)


def window_stats(X):
    """X: (n, T, 3) windows in g. Returns dict of per-window arrays."""
    X = X.astype(np.float64)
    mean = X.mean(axis=1)  # (n,3)
    sd = X.std(axis=1)  # (n,3)
    norm = np.linalg.norm(X, axis=2)  # (n,T)
    enmo = np.maximum(norm - 1.0, 0).mean(axis=1) * 1000.0
    return {
        "mean": mean,
        "sd": sd,
        "enmo_mg": enmo,
        "norm_sd": norm.std(axis=1),
        "stationary": sd.max(axis=1) < STAT_SD_G,
    }


def thin(a, k=MAX_KEEP):
    if len(a) <= k:
        return a
    return a[np.sort(rng.choice(len(a), k, replace=False))]


def pack(parts, extra=None):
    """parts: list of per-batch window_stats dicts -> arrays for saving."""
    cat = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    st = cat["stationary"]
    out = {
        "n_windows": np.array(len(st)),
        "frac_stationary": np.array(st.mean()),
        "stat_vec": thin(cat["mean"][st]),
        "stat_norm": thin(np.linalg.norm(cat["mean"][st], axis=1)),
        "enmo_mg": thin(cat["enmo_mg"]),
        "norm_sd": thin(cat["norm_sd"]),
        "axis_sd": thin(cat["sd"]),
    }
    if extra:
        out.update(extra)
    return out


# ---------------------------------------------------------------------------
def run_nhanes(a):
    import predict_nhanes as pn

    parts = pn.find_participants(a.raw_root)
    ids = sorted(parts)[: a.n]
    batches, flats, per = [], [], {}
    for seqn in ids:
        d = pn.read_participant(parts[seqn], max_rows=int(a.hours * 3600 * a.src_hz))
        X, t0, qc = pn.make_windows(d, a.src_hz, 1.0, 10)
        if len(X) == 0:
            continue
        s = window_stats(X)
        batches.append(s)
        flats.append(qc["flat_frac"].values)
        per[seqn] = {
            "windows": int(len(X)),
            "frac_stationary": float(s["stationary"].mean()),
            "median_stationary_norm_g": float(np.median(np.linalg.norm(s["mean"][s["stationary"]], axis=1))) if s["stationary"].any() else None,
            "median_flat_frac": float(np.nanmedian(qc["flat_frac"].values)),
        }
        print(seqn, per[seqn], flush=True)
    out = pack(batches, {"flat_frac": thin(np.concatenate(flats))})
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez_compressed(a.out, **out)
    json.dump(per, open(a.out.replace(".npz", "_per_participant.json"), "w"), indent=1)


def run_capture24(a):
    X = np.load(os.path.join(a.data_dir, "X.npy"), mmap_mode="r")
    assert X.shape[1:] == (300, 3), "use the w10 folder (10 s windows at 30 Hz), got %s" % (X.shape,)
    idx = np.sort(rng.choice(len(X), min(a.max_windows, len(X)), replace=False))
    batches = []
    for i in range(0, len(idx), 20000):
        batches.append(window_stats(np.asarray(X[idx[i : i + 20000]])))
    out = pack(batches)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez_compressed(a.out, **out)
    print("windows analysed:", int(out["n_windows"]), "stationary fraction: %.3f" % float(out["frac_stationary"]))


# ---------------------------------------------------------------------------
def describe(name, d):
    v = d["stat_vec"]
    lines = ["== %s: %d windows analysed, %.1f%% stationary" % (name, int(d["n_windows"]), 100 * float(d["frac_stationary"]))]
    if len(v):
        n = d["stat_norm"]
        lines.append("   |gravity| of stationary windows: median %.3f g  (IQR %.3f-%.3f)  -> scale error ~ %+.1f%%" % (np.median(n), *np.percentile(n, [25, 75]), 100 * (np.median(n) - 1)))
        dom = np.abs(v).argmax(axis=1)
        for k, ax in enumerate("xyz"):
            m = dom == k
            if m.any():
                lines.append("   gravity mostly on %s: %4.1f%% of stationary windows (sign: %.0f%% positive, median %.2f g)" % (ax, 100 * m.mean(), 100 * (v[m, k] > 0).mean(), np.median(v[m, k])))
            else:
                lines.append("   gravity mostly on %s:  0.0%%" % ax)
        lines.append("   median resting vector (x,y,z): %s g" % np.round(np.median(v, axis=0), 2).tolist())
    e = d["enmo_mg"]
    lines.append("   ENMO mg percentiles 10/50/90/99: %s" % np.round(np.percentile(e, [10, 50, 90, 99]), 1).tolist())
    lines.append("   SD of |acc| (g) percentiles 10/50/90/99: %s" % np.round(np.percentile(d["norm_sd"], [10, 50, 90, 99]), 3).tolist())
    if "flat_frac" in d:
        f = d["flat_frac"][~np.isnan(d["flat_frac"])]
        lines.append("   raw samples identical to previous sample: median %.1f%%, 90th pct %.1f%%, windows with >50%%: %.1f%%" % (100 * np.median(f), 100 * np.percentile(f, 90), 100 * (f > 0.5).mean()))
    return "\n".join(lines)


def run_report(a):
    sets = []
    for name, path in (("NHANES (GT3X+ wrist)", a.nhanes), ("Capture-24 (AX3 wrist)", a.capture24)):
        if path:
            sets.append((name, dict(np.load(path))))
    text = "\n\n".join(describe(n, d) for n, d in sets)
    print(text)
    os.makedirs(a.out_dir, exist_ok=True)
    open(os.path.join(a.out_dir, "device_comparison.txt"), "w").write(text + "\n")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping figure")
        return
    col = ["tab:blue", "tab:orange"]
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    for (name, d), c in zip(sets, col):
        v = d["stat_vec"]
        if len(v):
            ax[0, 0].scatter(v[::10, 0], v[::10, 1], s=3, alpha=0.3, c=c, label=name)
            ax[0, 1].scatter(v[::10, 1], v[::10, 2], s=3, alpha=0.3, c=c)
            ax[0, 2].hist(d["stat_norm"], bins=np.linspace(0.8, 1.2, 81), alpha=0.5, color=c, density=True, label=name)
        ax[1, 0].hist(np.log10(d["enmo_mg"] + 1), bins=60, alpha=0.5, color=c, density=True)
        ax[1, 1].hist(np.log10(d["norm_sd"] + 1e-3), bins=60, alpha=0.5, color=c, density=True)
        if "flat_frac" in d:
            ax[1, 2].hist(d["flat_frac"][~np.isnan(d["flat_frac"])], bins=50, color=c, alpha=0.7)
    ax[0, 0].set(title="resting vector: x vs y (g)", xlabel="x", ylabel="y"); ax[0, 0].legend(markerscale=4)
    ax[0, 1].set(title="resting vector: y vs z (g)", xlabel="y", ylabel="z")
    ax[0, 2].set(title="|gravity| of stationary windows (g)"); ax[0, 2].legend()
    ax[1, 0].set(title="log10(ENMO mg + 1), all windows")
    ax[1, 1].set(title="log10(SD of |acc|), all windows")
    ax[1, 2].set(title="NHANES: fraction repeated samples per window", yscale="log")
    fig.tight_layout()
    fig.savefig(os.path.join(a.out_dir, "device_comparison.png"), dpi=130)
    print("wrote", os.path.join(a.out_dir, "device_comparison.png"))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("nhanes")
    p.add_argument("--raw_root", required=True)
    p.add_argument("--n", type=int, default=10, help="first N participants")
    p.add_argument("--hours", type=float, default=48, help="hours of recording to read per participant")
    p.add_argument("--src_hz", type=int, default=80)
    p.add_argument("--out", required=True)
    p = sub.add_parser("capture24")
    p.add_argument("--data_dir", required=True, help="the w10 folder")
    p.add_argument("--max_windows", type=int, default=300000)
    p.add_argument("--out", required=True)
    p = sub.add_parser("report")
    p.add_argument("--nhanes")
    p.add_argument("--capture24")
    p.add_argument("--out_dir", required=True)
    a = ap.parse_args()
    {"nhanes": run_nhanes, "capture24": run_capture24, "report": run_report}[a.cmd](a)


if __name__ == "__main__":
    main()
