"""Grouped, leakage-free train/validation/test splitting.

All frequency samples of one surface state (state_id) stay in the same partition:
neighbouring frequency points are almost identical, so a random per-row split would
leak test information into training and inflate accuracy.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def grouped_split(df: pd.DataFrame, group_col: str = "state_id", fractions=(0.7, 0.15, 0.15),
                  seed: int = 0, stratify_col: str | None = "variant") -> dict[str, np.ndarray]:
    if abs(sum(fractions) - 1) > 1e-9:
        raise ValueError("fractions must sum to 1")
    rng = np.random.default_rng(seed)
    groups = df[[group_col] + ([stratify_col] if stratify_col else [])].drop_duplicates(group_col)
    assign = {}
    strata = groups.groupby(stratify_col) if stratify_col else [(None, groups)]
    for _, g in strata:
        ids = g[group_col].to_numpy().copy()
        rng.shuffle(ids)
        n = len(ids)
        n_tr = int(round(fractions[0] * n))
        n_va = int(round(fractions[1] * n))
        for i, sid in enumerate(ids):
            assign[sid] = "train" if i < n_tr else "val" if i < n_tr + n_va else "test"
    lab = df[group_col].map(assign).to_numpy()
    return {k: np.flatnonzero(lab == k) for k in ("train", "val", "test")}


def holdout_split(df: pd.DataFrame, test_mask: np.ndarray, val_fraction: float = 0.15, seed: int = 0,
                  group_col: str = "state_id") -> dict[str, np.ndarray]:
    """Explicit hold-out (e.g. unseen patch size or capacitance range) + grouped val split."""
    test_idx = np.flatnonzero(test_mask)
    rest = df.iloc[np.flatnonzero(~test_mask)]
    ids = rest[group_col].unique().copy()
    np.random.default_rng(seed).shuffle(ids)
    val_ids = set(ids[: int(round(val_fraction * len(ids)))])
    is_val = df[group_col].isin(val_ids).to_numpy() & ~test_mask
    return {"train": np.flatnonzero(~test_mask & ~is_val), "val": np.flatnonzero(is_val), "test": test_idx}


def assert_no_leakage(df: pd.DataFrame, split: dict[str, np.ndarray], group_col: str = "state_id") -> None:
    sets = {k: set(df.iloc[v][group_col]) for k, v in split.items()}
    for a in sets:
        for b in sets:
            if a < b and sets[a] & sets[b]:
                raise AssertionError(f"group leakage between {a} and {b}: {list(sets[a] & sets[b])[:5]}")
