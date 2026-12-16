"""Build the processed long-format dataset from validated solver runs."""
from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .schema import DATA_DICTIONARY, REQUIRED, SOURCES

log = logging.getLogger(__name__)


def openems_runs_to_frame(run_dir: Path, uncertainty_abs: float) -> pd.DataFrame:
    """Convert openEMS run files (.npz + .json) into schema records.

    ``uncertainty_abs`` is the method error floor established by the analytical
    validation (results/metrics/openems_validation.json), not a measurement uncertainty.
    """
    frames = []
    for meta_p in sorted(Path(run_dir).glob("*.json")):
        meta = json.loads(meta_p.read_text())
        z = np.load(meta_p.with_suffix(".npz"))
        s = meta["spec"]
        g, t, f = z["gamma"], z["T"], z["freq_hz"]
        df = pd.DataFrame({
            "experiment_id": "openems_sweep_" + meta["dataset_version"],
            "state_id": meta["run_id"],
            "source": meta["source"],
            "solver": meta["provenance"]["solver_version"],
            "dataset_version": meta["dataset_version"],
            "variant": meta["variant"],
            "polarization": s["polarization"],
            "patch_mm": s["patch_mm"], "period_mm": s["period_mm"], "substrate_h_mm": s["substrate_h_mm"],
            "eps_r": s["eps_r"], "tan_delta": s["tan_delta"],
            "C_pF": s["C_pF"], "R_ohm": s["R_ohm"], "L_nH": s["L_nH"],
            "freq_hz": f,
            "gamma_re": g.real, "gamma_im": g.imag, "T_re": t.real, "T_im": t.imag,
        })
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"no runs in {run_dir}")
    out = pd.concat(frames, ignore_index=True)
    return add_derived(out, uncertainty_abs)


def add_derived(df: pd.DataFrame, uncertainty_abs: float | None = None) -> pd.DataFrame:
    g = df["gamma_re"] + 1j * df["gamma_im"]
    t = df["T_re"] + 1j * df["T_im"]
    df = df.copy()
    df["gamma_amp"] = np.abs(g)
    df["gamma_phase_rad"] = np.angle(g)
    df["T_amp"] = np.abs(t)
    df["absorbed"] = 1 - np.abs(g) ** 2 - np.abs(t) ** 2
    if uncertainty_abs is not None:
        df["uncertainty_abs"] = uncertainty_abs
    return df


def dataset_hash(df: pd.DataFrame) -> str:
    """Content hash (order independent) used as a dataset version fingerprint."""
    cols = sorted(df.columns)
    h = pd.util.hash_pandas_object(df[cols].sort_values(cols[:3] + ["freq_hz"] if "freq_hz" in cols else cols[:3])
                                   .reset_index(drop=True), index=False)
    return hashlib.sha256(h.values.tobytes()).hexdigest()[:16]


def check_schema(df: pd.DataFrame) -> list[str]:
    issues = [f"missing required column: {c}" for c in REQUIRED if c not in df.columns]
    if "source" in df:
        bad = set(df["source"].unique()) - set(SOURCES)
        if bad:
            issues.append(f"unknown source categories: {bad}")
    return issues


def save_processed(df: pd.DataFrame, out_dir: Path, name: str, provenance: dict) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    issues = check_schema(df)
    if issues:
        raise ValueError("; ".join(issues))
    ver = dataset_hash(df)
    df.to_parquet(out_dir / f"{name}.parquet", index=False) if _has_parquet() else df.to_csv(out_dir / f"{name}.csv.gz", index=False)
    card = {"name": name, "content_hash": ver, "n_records": int(len(df)), "n_states": int(df["state_id"].nunique()),
            "sources": df["source"].value_counts().to_dict(), "provenance": provenance,
            "columns": {c: DATA_DICTIONARY.get(c, ("?", "?", "derived/extra", False))[2] for c in df.columns}}
    (out_dir / f"{name}.card.json").write_text(json.dumps(card, indent=2, default=str))
    return card


def _has_parquet() -> bool:
    try:
        import pyarrow  # noqa: F401
        return True
    except ImportError:
        return False


def load_processed(out_dir: Path, name: str) -> pd.DataFrame:
    p = Path(out_dir) / f"{name}.parquet"
    return pd.read_parquet(p) if p.exists() else pd.read_csv(Path(out_dir) / f"{name}.csv.gz")
