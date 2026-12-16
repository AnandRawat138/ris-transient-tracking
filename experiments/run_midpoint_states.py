"""Extra openEMS runs at the geometric mid-points between the simulated capacitances of
the element family used in the communication study (patch 10 mm, R = 2.5 ohm, y-pol,
reflective). Purpose: (1) quantify the error of interpolating Gamma in log(C), and
(2) give a denser 'true' Gamma(C) for transition simulations than the surrogate's
training grid. Results are stored with the sweep runs (variant = 'reflective_midpoint').
"""
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from ris.simulation.openems_unitcell import (FDTDSettings, UnitCellSpec, provenance,  # noqa: E402
                                             reflection_transmission, simulate)

cfg = yaml.safe_load((REPO / "configs/unit_cell.yaml").read_text())
v = cfg["varactor_model"]
c_all = np.round(np.geomspace(v["C_min_pF"], v["C_max_pF"], v["n_C"]), 4)
mids = np.round(np.sqrt(c_all[:-1] * c_all[1:]), 4)
fd, fq = cfg["fdtd"], cfg["frequency"]
st = FDTDSettings(f_min_hz=fq["f_min_hz"], f_max_hz=fq["f_max_hz"], n_points=fq["n_points"],
                  max_timesteps=fd["max_timesteps"], end_criteria=fd["end_criteria"], mesh_xy_mm=fd["mesh_xy_mm"],
                  mesh_air_max_mm=fd["mesh_air_max_mm"], substrate_cells=fd["substrate_cells"])
runs = REPO / "data/simulation/openems/midpoints"
runs.mkdir(parents=True, exist_ok=True)
work = REPO / "data/simulation/openems/_work"
base = UnitCellSpec(patch_mm=10.0, R_ohm=2.5, polarization="y", ground=True)
ref = simulate(dataclasses.replace(base, structure="empty"), st, work / "ref_mid")
for c in mids:
    spec = dataclasses.replace(base, C_pF=float(c))
    rid = spec.run_id()
    if (runs / f"{rid}.npz").exists():
        continue
    dev = simulate(spec, st, work / "dev_mid")
    g, t = reflection_transmission(dev, ref)
    np.savez_compressed(runs / f"{rid}.npz", freq_hz=dev["freq_hz"], gamma=g, T=t,
                        probe_refl_t=np.loadtxt(work / "dev_mid" / "v_refl", comments="%"))
    (runs / f"{rid}.json").write_text(json.dumps({"run_id": rid, "variant": "reflective_midpoint",
                                                  "spec": dataclasses.asdict(spec), "fdtd": dataclasses.asdict(st),
                                                  "provenance": provenance(), "source": "full_wave_simulation",
                                                  "dataset_version": cfg["dataset_version"] + "-mid",
                                                  "wall_time_s": dev["wall_time_s"]}, indent=2))
    print(f"C={c} done {dev['wall_time_s']:.1f}s")
np.save(work / "ref_mid_v_refl.npy", np.loadtxt(work / "ref_mid" / "v_refl", comments="%"))
