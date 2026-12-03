"""
Fine-tune the pre-trained harnet10 (UK Biobank SSL) on Capture-24.

Unlike downstream_task_evaluation*.py this script
  * splits strictly by subject (train / val / test),
  * has a `final` mode that trains on all subjects (minus a validation set for
    early stopping) and always saves the model,
  * saves everything needed for inference (best.pt, label_mapping.json,
    model_meta.json),
  * reports window-level AND minute-level metrics.

Data: output of data_parsing/make_capture24_30hz.py (X is already (N,300,3)).

Examples
--------
# 5-fold subject-wise CV, fold 2, Walmsley labels
python finetune_capture24.py --data_dir D --label Walmsley2020 \
    --weights model_check_point/mtl_best.mdl --out_dir runs/walmsley_fold2 \
    --mode cv --fold 2 --n_folds 5 --gpu 0

# final model on everyone
python finetune_capture24.py ... --mode final
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn import metrics

from sslearning.models.accNet import Resnet
from sslearning.activity_utils import ActivityHMM, aggregate_minutes
PERMS = torch.tensor(
    [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]]
)


# ----------------------------------------------------------------------------
# model
# ----------------------------------------------------------------------------
def build_model(n_classes, window_sec):
    """window_sec = 10 -> harnet10 architecture (input 300), 30 -> harnet30 (input 900)."""
    return Resnet(
        output_size=n_classes, is_eva=True, resnet_version=1, epoch_len=window_sec
    )


def load_pretrained(model, path, device="cpu"):
    sd = torch.load(path, map_location=device)
    sd = {(k[len("module."):] if k.startswith("module.") else k): v for k, v in sd.items()}
    own = model.state_dict()
    keep = {
        k: v
        for k, v in sd.items()
        if k in own and k.split(".")[0] != "classifier" and own[k].shape == v.shape
    }
    own.update(keep)
    model.load_state_dict(own)
    n_fe = sum(1 for k in own if k.split(".")[0] == "feature_extractor")
    n_loaded = sum(1 for k in keep if k.split(".")[0] == "feature_extractor")
    print("Loaded %d / %d feature_extractor tensors from %s" % (n_loaded, n_fe, path))
    if n_loaded != n_fe:
        raise RuntimeError("Pre-trained weights did not load completely")


# ----------------------------------------------------------------------------
# augmentation (on GPU, per sample): random axis permutation + random rotation
# Same idea as RandomSwitchAxis + RotationAxis in sslearning/data/datautils.py
# ----------------------------------------------------------------------------
def augment(x):
    B, _, T = x.shape
    dev = x.device
    idx = PERMS.to(dev)[torch.randint(0, 6, (B,), device=dev)]  # (B,3)
    x = torch.gather(x, 1, idx.unsqueeze(-1).expand(-1, -1, T))

    axis = torch.randn(B, 3, device=dev)
    axis = axis / axis.norm(dim=1, keepdim=True).clamp_min(1e-8)
    ang = (torch.rand(B, device=dev) * 2 - 1) * np.pi
    K = torch.zeros(B, 3, 3, device=dev)
    K[:, 0, 1], K[:, 0, 2] = -axis[:, 2], axis[:, 1]
    K[:, 1, 0], K[:, 1, 2] = axis[:, 2], -axis[:, 0]
    K[:, 2, 0], K[:, 2, 1] = -axis[:, 1], axis[:, 0]
    eye = torch.eye(3, device=dev).unsqueeze(0)
    s = torch.sin(ang).view(B, 1, 1)
    c = (1 - torch.cos(ang)).view(B, 1, 1)
    R = eye + s * K + c * torch.bmm(K, K)
    return torch.bmm(R, x)


# ----------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------
def split_subjects(pids, mode, fold, n_folds, val_frac, seed):
    subj = np.array(sorted(np.unique(pids)))
    rng = np.random.RandomState(seed)
    subj = subj[rng.permutation(len(subj))]
    if mode == "cv":
        test = np.array_split(subj, n_folds)[fold]
        rest = np.array([s for s in subj if s not in set(test)])
    else:
        test = np.array([], dtype=subj.dtype)
        rest = subj
    n_val = max(1, int(round(val_frac * len(rest))))
    val = rest[:n_val]
    train = rest[n_val:]
    return train, val, test


def batches(n, bs, shuffle, rng=None):
    order = rng.permutation(n) if shuffle else np.arange(n)
    for i in range(0, n, bs):
        yield order[i : i + bs]


def to_gpu(Xnp, idx, dev):
    xb = torch.from_numpy(Xnp[idx]).to(dev, dtype=torch.float)
    return xb.permute(0, 2, 1).contiguous()  # (B,300,3) -> (B,3,300)


@torch.no_grad()
def predict(model, X, dev, bs=2048):
    model.eval()
    out = []
    for idx in batches(len(X), bs, False):
        out.append(torch.softmax(model(to_gpu(X, idx, dev)), dim=1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 1))


# ----------------------------------------------------------------------------
# metrics
# ----------------------------------------------------------------------------
def summarize(y, p, classes, pids=None):
    labels = list(range(len(classes)))
    r = {
        "n": int(len(y)),
        "accuracy": float(metrics.accuracy_score(y, p)),
        "balanced_accuracy": float(metrics.balanced_accuracy_score(y, p)),
        "macro_f1": float(metrics.f1_score(y, p, labels=labels, average="macro", zero_division=0)),
        "kappa": float(metrics.cohen_kappa_score(y, p)),
        "per_class_f1": dict(
            zip(classes, [float(v) for v in metrics.f1_score(y, p, labels=labels, average=None, zero_division=0)])
        ),
        "confusion_matrix(rows=true)": metrics.confusion_matrix(y, p, labels=labels).tolist(),
    }
    if pids is not None:
        f1s = [
            metrics.f1_score(y[pids == s], p[pids == s], labels=labels, average="macro", zero_division=0)
            for s in np.unique(pids)
        ]
        r["per_subject_macro_f1_mean"] = float(np.mean(f1s))
        r["per_subject_macro_f1_sd"] = float(np.std(f1s))
    return r


def minute_scores(pid, tm, y, prob, hmm_labels, classes, window_sec):
    """Score at minute level. A minute needs (almost) all of its windows:
    6 per minute -> at least 5; 2 per minute -> both."""
    n_per_min = 60 // window_sec
    min_w = n_per_min if n_per_min <= 2 else n_per_min - 1
    m = aggregate_minutes(pid, tm, prob, hmm_labels, y=y, min_windows=min_w)
    out = {"minute_level": summarize(m["y_true"].values, m["pred"].values, classes, m["pid"].values)}
    if hmm_labels is not None:
        out["minute_level_hmm"] = summarize(m["y_true"].values, m["pred_hmm"].values, classes, m["pid"].values)
    return out


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--label", required=True, choices=["Walmsley2020", "Willetts2018"])
    ap.add_argument("--window_sec", type=int, required=True, choices=[10, 30], help="must match the data in --data_dir and --weights (10: mtl_best.mdl, 30: mtl_30_best.mdl)")
    ap.add_argument("--weights", required=True, help="pre-trained mtl_best.mdl (10 s) or mtl_30_best.mdl (30 s)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--mode", choices=["cv", "final"], default="cv")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--n_folds", type=int, default=5)
    ap.add_argument("--val_frac", type=float, default=0.125)
    ap.add_argument("--split_seed", type=int, default=41)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--no_aug", action="store_true")
    ap.add_argument("--no_class_weights", action="store_true")
    ap.add_argument("--max_windows", type=int, default=0, help="debug: subsample windows")
    ap.add_argument("--gpu", type=int, default=0, help="-1 = cpu")
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    torch.manual_seed(a.seed)
    rng = np.random.RandomState(a.seed)
    dev = torch.device("cuda:%d" % a.gpu if a.gpu >= 0 and torch.cuda.is_available() else "cpu")
    print("device:", dev)

    X = np.load(os.path.join(a.data_dir, "X.npy"))
    Ystr = np.load(os.path.join(a.data_dir, "Y_%s.npy" % a.label), allow_pickle=True).astype(str)
    pid = np.load(os.path.join(a.data_dir, "pid.npy"), allow_pickle=True).astype(str)
    tm = np.load(os.path.join(a.data_dir, "time.npy"), allow_pickle=True)
    input_len = 30 * a.window_sec
    assert X.shape[1:] == (input_len, 3), "expected (N,%d,3) for window_sec=%d, got %s" % (input_len, a.window_sec, X.shape)
    if a.max_windows and a.max_windows < len(X):
        sel = np.sort(rng.choice(len(X), a.max_windows, replace=False))
        X, Ystr, pid, tm = X[sel], Ystr[sel], pid[sel], tm[sel]

    classes = [str(c) for c in sorted(np.unique(Ystr))]  # same order as sklearn LabelEncoder
    cmap = {c: i for i, c in enumerate(classes)}
    y = np.array([cmap[c] for c in Ystr], dtype=np.int64)
    print("classes:", cmap)
    print(pd.Series(Ystr).value_counts().to_string())

    tr_s, va_s, te_s = split_subjects(pid, a.mode, a.fold, a.n_folds, a.val_frac, a.split_seed)
    tr, va, te = (np.where(np.isin(pid, s))[0] for s in (tr_s, va_s, te_s))
    print("subjects train/val/test: %d/%d/%d ; windows %d/%d/%d" % (len(tr_s), len(va_s), len(te_s), len(tr), len(va), len(te)))

    counts = np.bincount(y[tr], minlength=len(classes)).astype(float)
    w = np.where(counts > 0, len(tr) / np.maximum(counts, 1), 0.0)  # inverse frequency (as in repo)
    weight = None if a.no_class_weights else torch.tensor(w, dtype=torch.float, device=dev)
    print("class weights:", dict(zip(classes, np.round(w, 3))))
    loss_fn = nn.CrossEntropyLoss(weight=weight)

    model = build_model(len(classes), a.window_sec)
    load_pretrained(model, a.weights)
    model.to(dev)
    opt = optim.Adam(model.parameters(), lr=a.lr, amsgrad=True)

    Xtr, ytr = X[tr], y[tr]
    Xva, yva = X[va], y[va]
    best, bad, log = -1.0, 0, []
    ckpt = os.path.join(a.out_dir, "best.pt")
    for ep in range(a.epochs):
        t0 = time.time()
        model.train()
        losses = []
        for idx in batches(len(Xtr), a.batch_size, True, rng):
            xb = to_gpu(Xtr, idx, dev)
            yb = torch.from_numpy(ytr[idx]).to(dev)
            if not a.no_aug:
                xb = augment(xb)
            loss = loss_fn(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        pv = predict(model, Xva, dev)
        vf1 = metrics.f1_score(yva, pv.argmax(1), labels=list(range(len(classes))), average="macro", zero_division=0)
        vloss = float(-np.log(pv[np.arange(len(yva)), yva] + 1e-12).mean()) if len(yva) else float("nan")  # unweighted NLL
        log.append({"epoch": ep, "train_loss": float(np.mean(losses)), "val_loss": vloss, "val_macro_f1": float(vf1), "sec": time.time() - t0})
        print("epoch %d  train_loss %.4f  val_loss %.4f  val_macro_f1 %.4f  (%.0fs)" % (ep, np.mean(losses), vloss, vf1, time.time() - t0), flush=True)
        pd.DataFrame(log).to_csv(os.path.join(a.out_dir, "training_log.csv"), index=False)
        if vf1 > best:
            best, bad = vf1, 0
            torch.save(model.state_dict(), ckpt)
        else:
            bad += 1
            if bad >= a.patience:
                print("early stopping")
                break

    # --- reload best checkpoint; fit HMM on the validation-subject predictions ---
    model.load_state_dict(torch.load(ckpt, map_location=dev))
    pv = predict(model, Xva, dev)
    hmm = ActivityHMM().fit(pv, yva, pid[va], tm[va], a.window_sec)
    hmm.save(os.path.join(a.out_dir, "hmm.npz"))
    print("HMM emission (rows = true class):\n", np.round(hmm.emission, 3), "\nHMM transition:\n", np.round(hmm.transition, 3))

    # --- save inference metadata ---
    json.dump(cmap, open(os.path.join(a.out_dir, "label_mapping.json"), "w"), indent=2)
    meta = {
        "arch": "Resnet(is_eva=True, resnet_version=1, epoch_len=%d)" % a.window_sec,
        "window_sec": a.window_sec,
        "input": "(B,3,%d): %d s @ 30 Hz, units g, channels x,y,z; resample with anti-aliased resample_poly" % (input_len, a.window_sec),
        "classes": classes, "label_scheme": a.label, "mode": a.mode, "fold": a.fold,
        "best_val_macro_f1": best, "args": vars(a),
        "train_subjects": list(map(str, tr_s)), "val_subjects": list(map(str, va_s)), "test_subjects": list(map(str, te_s)),
    }
    json.dump(meta, open(os.path.join(a.out_dir, "model_meta.json"), "w"), indent=2)

    # --- test evaluation with the best checkpoint ---
    if a.mode == "cv":
        Xte, yte, pte, tte = X[te], y[te], pid[te], tm[te]
        prob = predict(model, Xte, dev)
        pred = prob.argmax(1)
        pred_hmm = hmm.smooth(pred, pte, tte, a.window_sec)
        res = {
            "window_level": summarize(yte, pred, classes, pte),
            "window_level_hmm": summarize(yte, pred_hmm, classes, pte),
        }
        res.update(minute_scores(pte, tte, yte, prob, pred_hmm, classes, a.window_sec))
        json.dump(res, open(os.path.join(a.out_dir, "test_metrics.json"), "w"), indent=2)
        np.savez_compressed(os.path.join(a.out_dir, "test_predictions.npz"), pid=pte, time=tte, y_true=yte, prob=prob.astype(np.float32), pred_hmm=pred_hmm, classes=np.array(classes))
        print(json.dumps({k: {m: v[m] for m in ("n", "accuracy", "macro_f1", "kappa")} for k, v in res.items()}, indent=2))
    print("done ->", a.out_dir)


if __name__ == "__main__":
    main()
