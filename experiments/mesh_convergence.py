"""E0b: mesh convergence of the grounded-slab reflection versus substrate cells.

--faulty-timestep reproduces the documented pitfall (openEMS default, material-dependent
timestep => different dt in reference and device runs). The de-embedding consistency
check is bypassed in that mode on purpose; output goes to a separate file."""
import json, sys
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(REPO / "src"))
from ris.electromagnetic import analytical as an
from ris.simulation.openems_unitcell import FDTDSettings, UnitCellSpec, reflection_transmission, simulate

W = REPO / "data" / "simulation" / "openems" / "_work"
FAULTY = '--faulty-timestep' in sys.argv
out = {}
for n in (2, 4, 8, 16):
    st = FDTDSettings(max_timesteps=60000, substrate_cells=n, force_vacuum_cfl=not FAULTY)
    ref = simulate(UnitCellSpec(structure="empty"), st, W / f"conv_ref_{n}")
    b = UnitCellSpec(structure="bare_substrate")
    dev = simulate(b, st, W / f"conv_slab_{n}")
    if FAULTY:
        ref = dict(ref, probe_dt_s=dev['probe_dt_s'])  # bypass check to expose the error
    g, _ = reflection_transmission(dev, ref)
    ge = an.grounded_slab_reflection(dev["freq_hz"], b.substrate_h_mm * 1e-3, b.eps_r, b.tan_delta, b.f_loss_hz)
    out[n] = {"max_abs_err": float(np.max(np.abs(g - ge))), "rms_abs_err": float(np.sqrt(np.mean(np.abs(g - ge) ** 2))),
              "wall_time_s": dev["wall_time_s"], "n_cells": dev["n_cells"]}
    print(n, out[n])
(REPO / ("results/metrics/openems_mesh_convergence_FAULTY_timestep.json" if FAULTY else "results/metrics/openems_mesh_convergence.json")).write_text(json.dumps(out, indent=2))
