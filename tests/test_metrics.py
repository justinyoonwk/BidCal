import numpy as np
from sklearn.metrics import log_loss, roc_auc_score

from bidcal.metrics import core as M


def test_auc_matches_sklearn_with_ties():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 5000).astype(float)
    p = np.round(rng.random(5000), 2)  # many ties
    assert abs(M.auc(y, p) - roc_auc_score(y, p)) < 1e-12


def test_weighted_auc_equals_repeated_rows():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 300).astype(float)
    p = rng.random(300)
    w = rng.integers(0, 4, 300)
    rep = np.repeat(np.arange(300), w)
    assert abs(M.auc(y, p, w.astype(float)) - roc_auc_score(y[rep], p[rep])) < 1e-12


def test_logloss_ne():
    rng = np.random.default_rng(3)
    y = (rng.random(10000) < 0.1).astype(float)
    p = np.clip(rng.random(10000) * 0.2, 1e-3, 1)
    assert abs(M.logloss(y, p) - log_loss(y, p)) < 1e-9
    const = np.full_like(p, y.mean())
    assert abs(M.ne(y, const) - 1.0) < 1e-9


def test_ece_zero_for_perfect_bins():
    p = np.repeat([0.1, 0.5], 1000)
    y = np.concatenate([np.r_[np.ones(100), np.zeros(900)], np.r_[np.ones(500), np.zeros(500)]])
    assert M.ece(y, p, n_bins=2) < 1e-12
    assert abs(M.calib_ratio(y, p) - 1.0) < 1e-12
