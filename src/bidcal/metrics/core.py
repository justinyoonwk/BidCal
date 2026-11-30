"""Shared evaluation code. Every experiment in the project computes metrics through here.

Definitions
-----------
logloss : mean binary cross-entropy  -[y log p + (1-y) log(1-p)], p clipped to [1e-7, 1-1e-7]
NE      : logloss / H(ctr), H = entropy of a constant predictor at the eval set's empirical CTR
          (He et al. 2014). NE < 1 means better than predicting the base rate.
ECE     : expected calibration error with equal-mass bins (default 20 bins by predicted
          probability quantile): sum_b (n_b/n) * |mean(p)_b - mean(y)_b|.
          Equal-mass bins are used because CTR predictions are concentrated near 0, where
          equal-width bins would put nearly all samples in one bin.
calib   : mean(p) / mean(y)  (1.0 = calibrated on average; >1 over-predicts)

Bootstrap: Poisson(1) weights per sample (equivalent to the multinomial bootstrap for large
n), with the score order computed once, so each replicate is O(n). Paired bootstrap uses the
same weights for every model so differences get a valid CI.
"""
from __future__ import annotations

import numpy as np

EPS = 1e-7


def _clip(p):
    return np.clip(p.astype(np.float64), EPS, 1 - EPS)


def logloss(y, p, w=None):
    p = _clip(p)
    ll = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    return float(np.average(ll, weights=w))


def entropy(rate):
    rate = min(max(rate, EPS), 1 - EPS)
    return float(-(rate * np.log(rate) + (1 - rate) * np.log(1 - rate)))


def ne(y, p, w=None):
    return logloss(y, p, w) / entropy(float(np.average(y, weights=w)))


class _Sorted:
    """Precomputed tie groups of the scores for fast (weighted) AUC."""

    def __init__(self, p):
        self.uniq, self.inv = np.unique(p, return_inverse=True)

    def auc(self, y, w=None):
        w = np.ones_like(y, dtype=np.float64) if w is None else w
        k = len(self.uniq)
        pos = np.bincount(self.inv, weights=w * y, minlength=k)
        neg = np.bincount(self.inv, weights=w * (1 - y), minlength=k)
        neg_before = np.cumsum(neg) - neg
        num = np.sum(pos * (neg_before + 0.5 * neg))
        return float(num / (pos.sum() * neg.sum()))


def auc(y, p, w=None):
    return _Sorted(p).auc(y, w)


def ece_bins(p, n_bins=20):
    qs = np.quantile(p, np.linspace(0, 1, n_bins + 1))
    qs[0], qs[-1] = -np.inf, np.inf
    return np.clip(np.searchsorted(qs, p, side="right") - 1, 0, n_bins - 1)


def ece(y, p, w=None, n_bins=20, bins=None):
    bins = ece_bins(p, n_bins) if bins is None else bins
    w = np.ones_like(p, dtype=np.float64) if w is None else w
    nb = bins.max() + 1
    sw = np.bincount(bins, weights=w, minlength=nb)
    sp = np.bincount(bins, weights=w * p, minlength=nb)
    sy = np.bincount(bins, weights=w * y, minlength=nb)
    m = sw > 0
    return float(np.sum(np.abs(sp[m] - sy[m])) / sw.sum())


def reliability(y, p, n_bins=20):
    """Per-bin (mean predicted, observed rate, count) for reliability diagrams."""
    bins = ece_bins(p, n_bins)
    cnt = np.bincount(bins, minlength=n_bins)
    mp = np.bincount(bins, weights=p, minlength=n_bins) / np.maximum(cnt, 1)
    my = np.bincount(bins, weights=y, minlength=n_bins) / np.maximum(cnt, 1)
    return mp, my, cnt


def calib_ratio(y, p, w=None):
    return float(np.average(p, weights=w) / np.average(y, weights=w))


def evaluate(y, p):
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    return {"auc": auc(y, p), "logloss": logloss(y, p), "ne": ne(y, p), "ece": ece(y, p),
            "calib": calib_ratio(y, p), "n": int(len(y)), "ctr": float(y.mean())}


def bootstrap(y, preds: dict, n_boot=200, seed=0, alpha=0.05, baseline=None):
    """Point estimate + percentile CI for each model; paired CI of differences vs baseline."""
    y = np.asarray(y, dtype=np.float64)
    rng = np.random.default_rng(seed)
    prep = {k: (_Sorted(np.asarray(p)), np.asarray(p, dtype=np.float64),
                ece_bins(np.asarray(p, dtype=np.float64))) for k, p in preds.items()}
    reps = {k: {m: [] for m in ("auc", "logloss", "ne", "ece", "calib")} for k in preds}
    for _ in range(n_boot):
        w = rng.poisson(1.0, size=len(y)).astype(np.float64)
        for k, (srt, p, bins) in prep.items():
            r = reps[k]
            r["auc"].append(srt.auc(y, w))
            r["logloss"].append(logloss(y, p, w))
            r["ne"].append(ne(y, p, w))
            r["ece"].append(ece(y, p, w, bins=bins))
            r["calib"].append(calib_ratio(y, p, w))
    out = {}
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    for k, (srt, p, _) in prep.items():
        point = evaluate(y, p)
        res = {"point": point}
        for m, vals in reps[k].items():
            v = np.array(vals)
            res[m + "_ci"] = [float(np.percentile(v, lo)), float(np.percentile(v, hi))]
        if baseline is not None and k != baseline:
            for m in ("auc", "logloss", "ece"):
                d = np.array(reps[k][m]) - np.array(reps[baseline][m])
                res[f"d_{m}_vs_{baseline}_ci"] = [float(np.percentile(d, lo)),
                                                   float(np.percentile(d, hi))]
        out[k] = res
    return out
