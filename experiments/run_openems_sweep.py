"""Generate the full-wave (openEMS) unit-cell dataset defined in configs/unit_cell.yaml.

Resumable: finished runs (result .npz present) are skipped. Each run stores
  data/simulation/openems/runs/<run_id>.npz   complex Gamma, T, probe time series
  data/simulation/openems/runs/<run_id>.json  full spec + solver provenance
  data/simulation/openems/touchstone/<run_id>.s2p
and a manifest CSV is rebuilt at the end.

Usage: python experiments/run_openems_sweep.py [--limit N]
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from ris.simulation.openems_unitcell import (FDTDSettings, UnitCellSpec, openems_available,  # noqa: E402
                                             provenance, reflection_transmission, simulate)
from ris.simulation.formats import write_touchstone  # noqa: E402

OUT = REPO / "data" / "simulation" / "openems"
LOG = REPO / "results" / "logs" / "openems_sweep.log"


def build_specs(cfg: dict) -> list[tuple[str, UnitCellSpec]]:
    g, sub, var = cfg["geometry_mm"], cfg["substrate"], cfg["varactor_model"]
    c_all = np.round(np.geomspace(var["C_min_pF"], var["C_max_pF"], var["n_C"]), 4).tolist()
    specs = []
    for sw in cfg["sweeps"]:
        cs = c_all if sw["C"] == "all" else sw["C"]
        rs = var["R_values_ohm"] if sw["R"] == "all" else sw["R"]
        for patch in g["patch_values"]:
            for c in cs:
                for r in rs:
                    specs.append((sw["variant"], UnitCellSpec(
                        period_mm=g["period"], patch_mm=patch, gap_mm=g["gap"], substrate_h_mm=g["substrate_h"],
                        eps_r=sub["eps_r"], tan_delta=sub["tan_delta"], f_loss_hz=sub["f_loss_hz"],
                        ground=sw["ground"], C_pF=float(c), R_ohm=float(r), L_nH=var["L_s_nH"],
                        polarization=sw["polarization"])))
    return specs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    LOG.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, handlers=[logging.FileHandler(LOG), logging.StreamHandler()],
                        format="%(asctime)s %(levelname)s %(message)s")
    ok, msg = openems_available()
    logging.info(msg)
    if not ok:
        return 1
    cfg = yaml.safe_load((REPO / "configs" / "unit_cell.yaml").read_text())
    f = cfg["frequency"]
    fd = cfg["fdtd"]
    st = FDTDSettings(f_min_hz=f["f_min_hz"], f_max_hz=f["f_max_hz"], n_points=f["n_points"],
                      max_timesteps=fd["max_timesteps"], end_criteria=fd["end_criteria"],
                      mesh_xy_mm=fd["mesh_xy_mm"], mesh_air_max_mm=fd["mesh_air_max_mm"],
                      substrate_cells=fd["substrate_cells"])
    specs = build_specs(cfg)[: args.limit]
    runs = OUT / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    (OUT / "touchstone").mkdir(exist_ok=True)
    work = OUT / "_work"
    refs = {}
    prov = provenance()
    for i, (variant, spec) in enumerate(specs):
        rid = spec.run_id()
        if (runs / f"{rid}.npz").exists():
            continue
        pol = spec.polarization
        if pol not in refs:
            refs[pol] = simulate(dataclasses.replace(spec, structure="empty"), st, work / f"ref_{pol}")
        t0 = time.time()
        try:
            dev = simulate(spec, st, work / "dev")
            gam, tr = reflection_transmission(dev, refs[pol])
        except Exception as exc:  # record failure, continue sweep
            logging.error("run %s failed: %s", rid, exc)
            continue
        # raw values stored unmodified (no clipping / zeroing of numerical residuals)
        np.savez_compressed(runs / f"{rid}.npz", freq_hz=dev["freq_hz"], gamma=gam, T=tr,
                            probe_refl_t=np.loadtxt(work / "dev" / "v_refl", comments="%"))
        meta = {"run_id": rid, "variant": variant, "spec": dataclasses.asdict(spec),
                "fdtd": dataclasses.asdict(st), "provenance": prov, "source": "full_wave_simulation",
                "dataset_version": cfg["dataset_version"], "wall_time_s": dev["wall_time_s"],
                "n_cells": dev["n_cells"], "final_time_s": dev["final_time_s"], "probe_dt_s": dev["probe_dt_s"]}
        (runs / f"{rid}.json").write_text(json.dumps(meta, indent=2))
        write_touchstone(OUT / "touchstone" / f"{rid}.s2p", dev["freq_hz"], gam, tr,
                         comment=f"openEMS unit cell {rid} {variant} pol={pol} C={spec.C_pF}pF R={spec.R_ohm}ohm")
        logging.info("[%d/%d] %s %s pol=%s patch=%.1f C=%.3f R=%.1f  %.1fs  max|G|^2+|T|^2=%.4f",
                     i + 1, len(specs), rid, variant, pol, spec.patch_mm, spec.C_pF, spec.R_ohm, time.time() - t0,
                     float(np.max(np.abs(gam) ** 2 + np.abs(tr) ** 2)))
    rows = [json.loads(p.read_text()) for p in sorted(runs.glob("*.json"))]
    man = pd.json_normalize(rows)
    man.to_csv(OUT / "manifest.csv", index=False)
    logging.info("manifest: %d runs", len(man))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
