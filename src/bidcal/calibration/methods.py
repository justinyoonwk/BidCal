"""Post-hoc calibration fitted on the valid day and applied to the test day.

platt       : p' = sigmoid(a * logit(p) + b), fitted by logistic regression (2 params)
temperature : p' = sigmoid(logit(p) / T), 1 param, no bias term. It cannot fix a shift of the
              mean (e.g. from negative downsampling), only over/under-confidence.
isotonic    : monotone step function of p fitted by PAV (sklearn); flexible, may create ties
downsample  : q = p / (p + (1 - p) / w), the closed-form correction for negative sampling rate w
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from sklearn.isotonic import IsotonicRegression

EPS = 1e-7


def logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), EPS, 1 - EPS)
    return np.log(p) - np.log1p(-p)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def _nll(z, y):
    # mean BCE on logits, numerically stable
    return float(np.mean(np.logaddexp(0, z) - y * z))


class Platt:
    def fit(self, p, y):
        z, y = logit(p), np.asarray(y, dtype=np.float64)

        def f(w):
            zz = w[0] * z + w[1]
            s = sigmoid(zz)
            g = s - y
            return _nll(zz, y), np.array([np.mean(g * z), np.mean(g)])

        self.a, self.b = minimize(f, x0=np.array([1.0, 0.0]), jac=True, method="L-BFGS-B").x
        return self

    def __call__(self, p):
        return sigmoid(self.a * logit(p) + self.b)


class Temperature:
    def fit(self, p, y):
        z, y = logit(p), np.asarray(y, dtype=np.float64)
        r = minimize_scalar(lambda lt: _nll(z / np.exp(lt), y), bounds=(-3, 3), method="bounded")
        self.T = float(np.exp(r.x))
        return self

    def __call__(self, p):
        return sigmoid(logit(p) / self.T)


class Isotonic:
    def fit(self, p, y):
        self.m = IsotonicRegression(y_min=EPS, y_max=1 - EPS, out_of_bounds="clip")
        self.m.fit(np.asarray(p, dtype=np.float64), np.asarray(y, dtype=np.float64))
        return self

    def __call__(self, p):
        return self.m.predict(np.asarray(p, dtype=np.float64))


def downsample_correct(p, rate):
    p = np.asarray(p, dtype=np.float64)
    return p / (p + (1.0 - p) / rate)


METHODS = {"platt": Platt, "temperature": Temperature, "isotonic": Isotonic}
