"""
Small helpers shared by finetune_capture24.py and predict_nhanes.py:

* ActivityHMM   - HMM smoothing of window-level predictions (Viterbi), fitted on
                  validation-set predictions (same idea as OxWearables/ssl-ukb:
                  emission = mean predicted probabilities per true class,
                  transition = observed label transitions, uniform prior).
* aggregate_minutes - window-level predictions -> minute-level predictions.
"""
import numpy as np
import pandas as pd


def _log(x):
    return np.log(x + 1e-16)


class ActivityHMM:
    def __init__(self, n_classes=None):
        self.K = n_classes
        self.emission = None  # (K,K): P(observed label j | true class i)
        self.transition = None  # (K,K): P(next = j | current = i)

    # ------------------------------------------------------------------
    @staticmethod
    def _order(pid, tstart):
        return np.lexsort((tstart.astype("datetime64[ns]").astype(np.int64), pid))

    @staticmethod
    def _adjacent(pid, tstart, step_sec):
        """bool (n-1,): window i+1 directly follows window i (same subject, +step_sec)."""
        t = tstart.astype("datetime64[ns]").astype(np.int64) / 1e9
        return (pid[1:] == pid[:-1]) & (np.abs(np.diff(t) - step_sec) < 0.5)

    def fit(self, prob, y_true, pid, tstart, step_sec):
        """prob: (n,K) softmax outputs on a validation set; y_true: (n,) ints."""
        K = prob.shape[1]
        self.K = K
        o = self._order(pid, tstart)
        prob, y_true, pid, tstart = prob[o], y_true[o], pid[o], tstart[o]
        E = np.full((K, K), 1.0 / K)
        for k in range(K):
            if (y_true == k).any():
                E[k] = prob[y_true == k].mean(axis=0)
        adj = self._adjacent(pid, tstart, step_sec)
        counts = np.zeros((K, K))
        np.add.at(counts, (y_true[:-1][adj], y_true[1:][adj]), 1)
        counts += 1e-3  # avoid exact zeros for unseen transitions
        self.emission = E
        self.transition = counts / counts.sum(axis=1, keepdims=True)
        return self

    # ------------------------------------------------------------------
    def _viterbi(self, obs):
        K, n = self.K, len(obs)
        logE, logT = _log(self.emission), _log(self.transition)
        delta = np.full((n, K), 0.0)
        psi = np.zeros((n, K), dtype=np.int64)
        delta[0] = np.log(1.0 / K) + logE[:, obs[0]]  # uniform prior
        for t in range(1, n):
            sc = delta[t - 1][:, None] + logT  # (from, to)
            psi[t] = sc.argmax(axis=0)
            delta[t] = sc.max(axis=0) + logE[:, obs[t]]
        path = np.zeros(n, dtype=np.int64)
        path[-1] = delta[-1].argmax()
        for t in range(n - 2, -1, -1):
            path[t] = psi[t + 1, path[t + 1]]
        return path

    def smooth(self, obs, pid, tstart, step_sec):
        """obs: (n,) hard predicted labels. Runs are split wherever windows are not
        consecutive (subject change or a time gap). Returns smoothed labels in the
        ORIGINAL order."""
        obs = np.asarray(obs, dtype=np.int64)
        o = self._order(pid, tstart)
        ob, p, t = obs[o], pid[o], tstart[o]
        out = np.zeros(len(obs), dtype=np.int64)
        if len(obs) == 0:
            return out
        brk = np.where(~self._adjacent(p, t, step_sec))[0] + 1
        for s, e in zip(np.r_[0, brk], np.r_[brk, len(ob)]):
            out[s:e] = self._viterbi(ob[s:e])
        res = np.zeros_like(out)
        res[o] = out
        return res

    # ------------------------------------------------------------------
    def save(self, path):
        np.savez(path, emission=self.emission, transition=self.transition)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        h = cls(d["emission"].shape[0])
        h.emission, h.transition = d["emission"], d["transition"]
        return h


def aggregate_minutes(pid, tstart, prob, hmm_labels=None, y=None, min_windows=1):
    """Window-level -> minute-level.

    pred      = argmax of the mean window probabilities in the minute
    pred_hmm  = most frequent HMM-smoothed window label (ties -> higher mean prob)
    y_true    = the minute's true label (only minutes with ONE true label are kept)
    Only minutes with >= min_windows windows are returned.
    """
    K = prob.shape[1]
    df = pd.DataFrame(prob, columns=list(range(K)))
    df["pid"] = pid
    df["minute"] = pd.to_datetime(tstart).floor("min")
    if hmm_labels is not None:
        for k in range(K):
            df["h%d" % k] = (np.asarray(hmm_labels) == k).astype(float)
    if y is not None:
        df["_y"] = y
    g = df.groupby(["pid", "minute"])
    mean = g[list(range(K))].mean()
    out = pd.DataFrame(index=mean.index)
    out["n_windows"] = g.size()
    out["pred"] = mean.values.argmax(axis=1)
    if hmm_labels is not None:
        cnt = g[["h%d" % k for k in range(K)]].sum().values
        out["pred_hmm"] = (cnt + 0.5 * mean.values).argmax(axis=1)  # prob only breaks ties
    if y is not None:
        ok = g["_y"].nunique() == 1
        out["y_true"] = g["_y"].first().astype(int)
        out = out[ok]
        mean = mean[ok]
    keep = out["n_windows"] >= min_windows
    out, mean = out[keep], mean[keep]
    for k in range(K):
        out["p%d" % k] = mean[k].values
    return out.reset_index()
