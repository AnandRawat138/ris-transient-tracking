"""Data quality checks: missing values, duplicates, physical consistency, outliers."""
from __future__ import annotations

import numpy as np
import pandas as pd


def quality_report(df: pd.DataFrame, passivity_tol: float = 0.02, key=("state_id", "freq_hz")) -> dict:
    rep: dict = {"n_records": int(len(df))}
    rep["missing_values"] = {c: int(v) for c, v in df.isna().sum().items() if v > 0}
    rep["duplicate_keys"] = int(df.duplicated(list(key)).sum())
    # identical spectra under different state ids (e.g. a config simulated twice)
    cfg_cols = [c for c in ("variant", "polarization", "patch_mm", "C_pF", "R_ohm", "L_nH") if c in df]
    if cfg_cols:
        per_state = df.groupby("state_id")[cfg_cols].first()
        rep["duplicate_configurations"] = int(per_state.duplicated().sum())
    p = df["gamma_amp"] ** 2 + df["T_amp"] ** 2
    rep["passivity_max"] = float(p.max())
    rep["passivity_violations"] = int((p > 1 + passivity_tol).sum())
    rep["passivity_tolerance"] = passivity_tol
    rep["amp_out_of_bounds"] = int(((df["gamma_amp"] < 0) | (df["gamma_amp"] > 1 + passivity_tol)).sum())
    # Outliers: robust z-score of the frequency-derivative of Gamma per state (spikes)
    out = []
    for sid, d in df.sort_values("freq_hz").groupby("state_id"):
        g = d["gamma_re"].to_numpy() + 1j * d["gamma_im"].to_numpy()
        dg = np.abs(np.diff(g))
        med = np.median(dg)
        mad = np.median(np.abs(dg - med)) + 1e-12
        z = (dg - med) / (1.4826 * mad)
        if np.any(z > 50):
            out.append({"state_id": sid, "max_robust_z": float(z.max())})
    rep["spectral_spike_states"] = out
    rep["passed"] = (not rep["missing_values"] and rep["duplicate_keys"] == 0 and rep["passivity_violations"] == 0)
    return rep


def descriptive_statistics(df: pd.DataFrame) -> pd.DataFrame:
    num = df.select_dtypes("number")
    return num.describe().T
