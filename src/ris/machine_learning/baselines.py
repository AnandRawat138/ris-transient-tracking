"""Conventional surrogate baselines: linear, random forest, XGBoost, Gaussian process.

All models share the interface   fit(X, Y) / predict(X) -> (mean, std or None).
"""
from __future__ import annotations

import logging

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.linear_model import LinearRegression
from sklearn.multioutput import MultiOutputRegressor

from .features import Standardizer

log = logging.getLogger(__name__)


class LinearSurrogate:
    name = "Linear regression"

    def fit(self, X, Y):
        self.m = LinearRegression().fit(X, Y)
        return self

    def predict(self, X):
        return self.m.predict(X), None


class RandomForestSurrogate:
    name = "Random forest"

    def __init__(self, seed=0, n_estimators=300):
        self.m = RandomForestRegressor(n_estimators=n_estimators, min_samples_leaf=2, n_jobs=-1, random_state=seed)

    def fit(self, X, Y):
        self.m.fit(X, Y)
        return self

    def predict(self, X):
        per_tree = np.stack([t.predict(X) for t in self.m.estimators_])
        return per_tree.mean(0), per_tree.std(0)


class XGBSurrogate:
    name = "XGBoost"

    def __init__(self, seed=0, device="cpu"):
        import xgboost as xgb

        self.m = MultiOutputRegressor(xgb.XGBRegressor(n_estimators=800, max_depth=8, learning_rate=0.05,
                                                       subsample=0.8, colsample_bytree=1.0, random_state=seed,
                                                       tree_method="hist", device=device, n_jobs=-1))

    def fit(self, X, Y):
        self.m.fit(X, Y)
        return self

    def predict(self, X):
        return self.m.predict(X), None


class GPSurrogate:
    """Exact GP on a random subset (exact GP is O(n^3); subset size is reported)."""
    name = "Gaussian process"

    def __init__(self, seed=0, max_train=2500):
        self.seed, self.max_train = seed, max_train

    def fit(self, X, Y):
        rng = np.random.default_rng(self.seed)
        idx = rng.choice(len(X), size=min(self.max_train, len(X)), replace=False)
        self.n_used = len(idx)
        self.sx, self.sy = Standardizer().fit(X[idx]), Standardizer().fit(Y[idx])
        k = ConstantKernel(1.0) * RBF(length_scale=np.ones(X.shape[1])) + WhiteKernel(1e-3)
        self.m = GaussianProcessRegressor(kernel=k, normalize_y=False, n_restarts_optimizer=1, random_state=self.seed)
        self.m.fit(self.sx.transform(X[idx]), self.sy.transform(Y[idx]))
        return self

    def predict(self, X):
        mu, sd = self.m.predict(self.sx.transform(X), return_std=True)
        if sd.ndim == 1:
            sd = np.repeat(sd[:, None], mu.shape[1], 1)
        return self.sy.inverse(mu), sd * self.sy.sd
