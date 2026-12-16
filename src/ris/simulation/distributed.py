"""Distributed simulation workflow: export job definitions, import and validate results.

1. Development workstation:  export_hfss_job(...) -> hfss_job.json  (+ copies the
   self-contained PyAEDT script next to it)
2. Simulation workstation:   python hfss_unitcell_pyaedt.py --job hfss_job.json --out hfss_results
3. Development workstation:  import_solver_results(dir, solver="hfss"|"cst"|"external")
   validates every file (frequency grid, finite values, passivity) and writes an
   import report; only validated runs are copied into data/simulation/<solver>/.

CST Studio Suite 2025: no automation is provided (not testable here). Export
S-parameters from CST as Touchstone (File > Export > Touchstone) or CSV
(re/im or dB/deg columns) and use import_solver_results(dir, solver="cst").
"""
from __future__ import annotations

import dataclasses
import json
import shutil
import time
from pathlib import Path

import numpy as np

from .formats import import_any

HERE = Path(__file__).resolve().parent


def export_hfss_job(specs, sweep: dict, out_dir: Path) -> Path:
    """Write an HFSS job file from UnitCellSpec objects (ground-backed and/or not)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = []
    seen = set()
    for s in specs:
        d = dataclasses.asdict(s)
        # HFSS solves both polarisations at once (2 Floquet modes): drop pol from identity
        d.pop("polarization", None)
        key = json.dumps(d, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        d["run_id"] = "hfss_" + s.run_id()
        runs.append(d)
    job = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "sweep": sweep, "runs": runs,
           "note": "Generated on the development workstation; execute with hfss_unitcell_pyaedt.py"}
    p = out_dir / "hfss_job.json"
    p.write_text(json.dumps(job, indent=2))
    shutil.copy(HERE / "hfss_unitcell_pyaedt.py", out_dir / "hfss_unitcell_pyaedt.py")
    return p


def validate_spectrum(freq_hz, gamma, trans=None, passivity_tol: float = 0.02) -> list[str]:
    """Return a list of problems (empty if valid)."""
    issues = []
    f = np.asarray(freq_hz)
    if f.ndim != 1 or len(f) < 2:
        issues.append("frequency vector must be 1-D with >= 2 points")
    elif not np.all(np.diff(f) > 0):
        issues.append("frequency not strictly increasing")
    g = np.asarray(gamma)
    if not np.all(np.isfinite(g)):
        issues.append("non-finite reflection values")
    p = np.abs(g) ** 2 + (np.abs(np.asarray(trans)) ** 2 if trans is not None else 0)
    if np.any(p > 1 + passivity_tol):
        issues.append(f"passivity violated: max |G|^2+|T|^2 = {p.max():.4f} > 1+{passivity_tol}")
    return issues


def import_solver_results(src_dir: Path, solver: str, dest_root: Path, passivity_tol: float = 0.02) -> dict:
    """Import Touchstone/CSV/HDF5/JSON/NPZ results with validation and provenance."""
    src_dir, dest = Path(src_dir), Path(dest_root) / solver
    dest.mkdir(parents=True, exist_ok=True)
    report = {"solver": solver, "source_dir": str(src_dir), "imported": [], "rejected": [],
              "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    for f in sorted(src_dir.iterdir()):
        if f.suffix.lower() not in (".s1p", ".s2p", ".csv", ".h5", ".hdf5", ".npz") and not (
                f.suffix == ".json" and "records" in f.read_text(errors="ignore")[:2000]):
            continue
        try:
            rs = import_any(f)
            df = rs.frame
            g = df["gamma_re"].to_numpy() + 1j * df["gamma_im"].to_numpy()
            t = (df["T_re"].to_numpy() + 1j * df["T_im"].to_numpy()) if "T_re" in df else None
            issues = validate_spectrum(df["freq_hz"].to_numpy(), g, t, passivity_tol)
        except Exception as exc:
            report["rejected"].append({"file": f.name, "issues": [repr(exc)]})
            continue
        if issues:
            report["rejected"].append({"file": f.name, "issues": issues})
            continue
        meta_p = f.with_suffix(".json")
        meta = json.loads(meta_p.read_text()) if meta_p.exists() and meta_p != f else {}
        shutil.copy(f, dest / f.name)
        if meta:
            shutil.copy(meta_p, dest / meta_p.name)
        report["imported"].append({"file": f.name, "has_metadata": bool(meta), "provenance": rs.provenance})
    (dest / "import_report.json").write_text(json.dumps(report, indent=2))
    return report
