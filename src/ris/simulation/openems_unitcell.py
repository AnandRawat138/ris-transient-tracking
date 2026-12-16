"""openEMS FDTD model of a varactor-loaded split-patch metasurface unit cell.

Method (normal incidence, infinite periodic array)
--------------------------------------------------
* The unit cell is enclosed by PEC walls normal to the incident E-field and PMC
  walls normal to the incident H-field. For a cell that is mirror-symmetric about
  both wall planes this is exactly equivalent to an infinite periodic array under
  normal plane-wave incidence (image theory). The split patch used here satisfies
  that symmetry. Oblique incidence is NOT covered (stated limitation).
* A soft plane-wave source is placed above the surface; Mur absorbing boundaries
  terminate the +/- z ends.
* Two runs share an identical mesh: a reference run (no structure) giving the
  incident wave V_inc, and a device run giving V_tot. Line-integral voltage
  probes along the E-field direction are used.
      Gamma_probe = (V_tot(z_r) - V_inc(z_r)) / V_inc(z_r)
      Gamma_surf  = Gamma_probe * exp(+j 2 k0 (z_r - z_ref))      (e^{+jwt} convention)
      T           = V_tot(z_t) / V_inc(z_t)
  z_ref is the top face of the substrate (patch plane).
* The varactor is a series R-L-C lumped element across the gap.

Everything returned is a *simulation result* of this stated model.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import os
import platform
import shutil
import time
from pathlib import Path

import numpy as np
import yaml

log = logging.getLogger(__name__)
C0 = 299_792_458.0
EPS0 = 8.8541878128e-12
REPO = Path(__file__).resolve().parents[3]


def _prepare_openems_import() -> None:
    """Point CSXCAD/openEMS bindings at the matching DLL folder before import."""
    if os.environ.get("OPENEMS_INSTALL_PATH"):
        return
    cfg = yaml.safe_load((REPO / "configs" / "solvers.yaml").read_text())
    path = cfg.get("openems", {}).get("install_path")
    if path and Path(path).exists():
        os.environ["OPENEMS_INSTALL_PATH"] = path


def openems_available() -> tuple[bool, str]:
    """Return (available, message). Never raises."""
    _prepare_openems_import()
    try:
        import CSXCAD  # noqa: F401
        import openEMS  # noqa: F401
        return True, f"openEMS {getattr(openEMS, '__version__', '?')}, CSXCAD {getattr(CSXCAD, '__version__', '?')}"
    except Exception as exc:  # ImportError or DLL errors
        return False, f"openEMS unavailable: {exc}"


@dataclasses.dataclass(frozen=True)
class UnitCellSpec:
    period_mm: float = 12.0
    patch_mm: float = 10.0
    gap_mm: float = 0.5
    substrate_h_mm: float = 1.6
    eps_r: float = 4.3
    tan_delta: float = 0.025
    f_loss_hz: float = 5.5e9
    ground: bool = True
    structure: str = "split_patch"      # split_patch | bare_substrate | pec_plate | empty
    C_pF: float = 0.5
    R_ohm: float = 2.5
    L_nH: float = 0.4
    polarization: str = "y"             # incident E-field direction: 'x' or 'y'

    def validate(self) -> None:
        if self.polarization not in ("x", "y"):
            raise ValueError("polarization must be 'x' or 'y'")
        if self.structure not in ("split_patch", "bare_substrate", "pec_plate", "empty"):
            raise ValueError(f"unknown structure {self.structure}")
        if not (0 < self.patch_mm < self.period_mm):
            raise ValueError("patch must be smaller than period")
        if not (0 < self.gap_mm < self.patch_mm):
            raise ValueError("invalid gap")
        if self.C_pF <= 0 or self.R_ohm < 0 or self.L_nH < 0:
            raise ValueError("lumped element values must be positive")
        if self.eps_r < 1 or not (0 <= self.tan_delta < 1):
            raise ValueError("invalid substrate parameters")

    def run_id(self) -> str:
        d = json.dumps(dataclasses.asdict(self), sort_keys=True)
        return hashlib.sha1(d.encode()).hexdigest()[:12]


@dataclasses.dataclass(frozen=True)
class FDTDSettings:
    f_min_hz: float = 3.0e9
    f_max_hz: float = 8.0e9
    n_points: int = 251
    max_timesteps: int = 120_000
    end_criteria: float = 1e-5
    mesh_xy_mm: float = 0.25
    mesh_air_max_mm: float = 1.0
    num_threads: int = 0
    substrate_cells: int = 8
    # False reproduces the faulty behaviour (openEMS material-dependent default timestep);
    # kept ONLY to make the documented pitfall reproducible. Never use False for data.
    force_vacuum_cfl: bool = True


def _mesh_lines(spec: UnitCellSpec, st: FDTDSettings):
    _prepare_openems_import()
    from CSXCAD.SmoothMeshLines import SmoothMeshLines

    a, h = spec.period_mm, spec.substrate_h_mm
    n = int(round(a / st.mesh_xy_mm))
    xy = np.linspace(-a / 2, a / 2, n + 1)
    # guarantee geometric edges are mesh lines
    extra = [spec.patch_mm / 2, -spec.patch_mm / 2, spec.gap_mm / 2, -spec.gap_mm / 2, 0.0]
    xy = np.unique(np.round(np.concatenate([xy, extra]), 6))
    z_fixed = np.concatenate([[-45.0, -25.0, 0.0], np.linspace(0, h, st.substrate_cells + 1), [h + 25.0, h + 35.0, h + 45.0]])
    z = SmoothMeshLines(np.unique(np.round(z_fixed, 6)), st.mesh_air_max_mm, 1.3)
    return xy, xy.copy(), np.asarray(z)


def vacuum_cfl_timestep(xs, ys, zs, unit: float, factor: float = 0.97) -> float:
    dx, dy, dz = (np.diff(np.asarray(v)) * unit for v in (xs, ys, zs))
    inv = np.sqrt(1 / dx.min() ** 2 + 1 / dy.min() ** 2 + 1 / dz.min() ** 2)
    return float(factor / (C0 * inv))


def simulate(spec: UnitCellSpec, st: FDTDSettings, work_dir: Path, keep_fields: bool = False) -> dict:
    """Run one openEMS simulation and return probe voltage spectra (complex)."""
    spec.validate()
    _prepare_openems_import()
    from CSXCAD import ContinuousStructure
    from openEMS import openEMS
    from openEMS.utilities import DFT_time2freq

    unit = 1e-3
    a, h = spec.period_mm, spec.substrate_h_mm
    f0 = 0.5 * (st.f_min_hz + st.f_max_hz)
    fc = 0.5 * (st.f_max_hz - st.f_min_hz) + 1.0e9
    freqs = np.linspace(st.f_min_hz, st.f_max_hz, st.n_points)

    fdtd = openEMS(NrTS=st.max_timesteps, EndCriteria=st.end_criteria)
    fdtd.SetGaussExcite(f0, fc)
    if spec.polarization == "y":  # E || y: PEC walls at y=const, PMC at x=const
        bc = ["PMC", "PMC", "PEC", "PEC", "MUR", "MUR"]
        evec, line_dir = [0, 1, 0], 1
    else:
        bc = ["PEC", "PEC", "PMC", "PMC", "MUR", "MUR"]
        evec, line_dir = [1, 0, 0], 0
    fdtd.SetBoundaryCond(bc)
    csx = ContinuousStructure()
    fdtd.SetCSX(csx)
    grid = csx.GetGrid()
    grid.SetDeltaUnit(unit)
    xs, ys, zs = _mesh_lines(spec, st)
    grid.SetLines("x", xs)
    grid.SetLines("y", ys)
    grid.SetLines("z", zs)
    # Force one timestep for every run on this mesh: the vacuum CFL limit of the smallest
    # cell (strictest possible, hence stable for any material). openEMS's own criteria are
    # material dependent, which gave the reference (air) and device runs different
    # timesteps and broke the reference-subtraction de-embedding (found by the
    # mesh-convergence test, see documentation/solver_validation.md).
    if st.force_vacuum_cfl:
        fdtd.SetTimeStep(vacuum_cfl_timestep(xs, ys, zs, unit))

    half = a / 2
    if spec.structure in ("split_patch", "bare_substrate"):
        kappa = 2 * np.pi * spec.f_loss_hz * EPS0 * spec.eps_r * spec.tan_delta
        sub = csx.AddMaterial("substrate", epsilon=spec.eps_r, kappa=kappa)
        sub.AddBox([-half, -half, 0], [half, half, h], priority=1)
        if spec.ground:
            csx.AddMetal("ground").AddBox([-half, -half, 0], [half, half, 0], priority=10)
    if spec.structure == "split_patch":
        p, g = spec.patch_mm / 2, spec.gap_mm / 2
        patch = csx.AddMetal("patch")
        patch.AddBox([-p, g, h], [p, p, h], priority=10)
        patch.AddBox([-p, -p, h], [p, -g, h], priority=10)
        var = csx.AddLumpedElement("varactor", ny="y", caps=True, R=spec.R_ohm,
                                   C=spec.C_pF * 1e-12, L=spec.L_nH * 1e-9, LEtype=1)
        w = 0.25
        var.AddBox([-w, -g, h], [w, g, h], priority=5)
    if spec.structure == "pec_plate":
        csx.AddMetal("plate").AddBox([-half, -half, h], [half, half, h], priority=10)

    zsrc, zr, zt = h + 35.0, h + 25.0, -25.0
    exc = csx.AddExcitation("plane_wave", exc_type=0, exc_val=evec)
    exc.AddBox([-half, -half, zsrc], [half, half, zsrc])

    def line(z):
        if line_dir == 1:
            return [0, -half, z], [0, half, z]
        return [-half, 0, z], [half, 0, z]

    csx.AddProbe("v_refl", 0).AddBox(*line(zr))
    csx.AddProbe("v_tran", 0).AddBox(*line(zt))

    work_dir = Path(work_dir)
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True)
    cwd = os.getcwd()
    t0 = time.perf_counter()
    try:
        ec = fdtd.Run(str(work_dir), verbose=0, numThreads=st.num_threads)
    finally:
        os.chdir(cwd)
    wall = time.perf_counter() - t0
    if ec not in (None, 0):
        raise RuntimeError(f"openEMS setup failed with code {ec}")

    out = {}
    for name in ("v_refl", "v_tran"):
        fn = work_dir / name
        if not fn.exists():
            raise RuntimeError(f"probe file {fn} missing: simulation did not produce output")
        data = np.loadtxt(fn, comments="%")
        out[name] = DFT_time2freq(data[:, 0], data[:, 1], freqs, signal_type="pulse")
        out[name + "_t"] = data
    n_ts = int(out["v_refl_t"].shape[0])
    if not keep_fields:
        for sub in ("et", "ht"):
            shutil.rmtree(work_dir / sub, ignore_errors=True)
    return {
        "freq_hz": freqs,
        "v_refl": out["v_refl"],
        "v_tran": out["v_tran"],
        "z_ref_mm": h,
        "z_r_mm": zr,
        "z_t_mm": zt,
        "wall_time_s": wall,
        "n_probe_samples": n_ts,
        "n_cells": int(len(xs) * len(ys) * len(zs)),
        "final_time_s": float(out["v_refl_t"][-1, 0]),
        "probe_dt_s": float(out["v_refl_t"][1, 0] - out["v_refl_t"][0, 0]),
    }


def reflection_transmission(dev: dict, ref: dict) -> tuple[np.ndarray, np.ndarray]:
    """De-embedded surface reflection and transmission from a device and a reference run."""
    f = dev["freq_hz"]
    if not np.allclose(f, ref["freq_hz"]):
        raise ValueError("frequency grids differ between device and reference run")
    if not np.isclose(dev["probe_dt_s"], ref["probe_dt_s"], rtol=1e-9, atol=0.0):
        raise ValueError("device and reference runs used different time steps; de-embedding invalid")
    k0 = 2 * np.pi * f / C0
    d = (dev["z_r_mm"] - dev["z_ref_mm"]) * 1e-3
    gamma = (dev["v_refl"] - ref["v_refl"]) / ref["v_refl"] * np.exp(1j * 2 * k0 * d)
    trans = dev["v_tran"] / ref["v_tran"]
    return gamma, trans


def provenance() -> dict:
    ok, msg = openems_available()
    return {
        "solver": "openEMS (FDTD)",
        "solver_version": msg,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "method": "PEC/PMC unit cell, normal incidence, soft plane-wave source, reference-run de-embedding",
    }
