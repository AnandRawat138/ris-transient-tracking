"""Feature/target construction shared by all surrogate models."""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = ["f_ghz", "log_C", "R_ohm", "patch_mm", "pol_y", "ground"]
TARGETS = ["gamma_re", "gamma_im", "T_re", "T_im"]


def make_features(df: pd.DataFrame) -> np.ndarray:
    return np.column_stack([
        df["freq_hz"].to_numpy() / 1e9,
        np.log(df["C_pF"].to_numpy()),
        df["R_ohm"].to_numpy(),
        df["patch_mm"].to_numpy(),
        (df["polarization"] == "y").to_numpy().astype(float),
        (df["variant"] == "reflective").to_numpy().astype(float),
    ]).astype(np.float64)


def make_targets(df: pd.DataFrame) -> np.ndarray:
    return df[TARGETS].to_numpy(dtype=np.float64)


class Standardizer:
    def fit(self, x):
        self.mu = x.mean(0)
        sd = x.std(0)
        # a feature that is constant in the training set (e.g. only ground-backed states in
        # a small subset) must not be divided by ~0: that maps unseen values to ~1e12 and
        # made unconstrained models explode in the first E3 run
        self.sd = np.where(sd > 1e-8, sd, 1.0)
        return self

    def transform(self, x):
        return (x - self.mu) / self.sd

    def inverse(self, z):
        return z * self.sd + self.mu


def spectra_by_state(df: pd.DataFrame):
    """Group rows into (n_states, n_freq) blocks; requires a common frequency grid."""
    states = df["state_id"].unique()
    d = df.sort_values(["state_id", "freq_hz"])
    n_f = d.groupby("state_id").size()
    if n_f.nunique() != 1:
        raise ValueError("states have different frequency grids")
    nf = int(n_f.iloc[0])
    X = make_features(d).reshape(len(states), nf, -1)
    Y = make_targets(d).reshape(len(states), nf, -1)
    ids = d["state_id"].to_numpy().reshape(len(states), nf)[:, 0]
    return X, Y, ids
