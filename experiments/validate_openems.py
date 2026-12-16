"""E0: verify the openEMS unit-cell methodology against closed-form solutions.

Runs (identical mesh): empty reference (x and y pol), PEC plate, bare grounded FR-4
slab, free-standing FR-4 slab. Compares with exact analytical results and writes
results/metrics/openems_validation.json. Run:  python experiments/validate_openems.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from ris.electromagnetic import analytical as an  # noqa: E402
from ris.simulation.openems_unitcell import (FDTDSettings, UnitCellSpec, openems_available,  # noqa: E402
                                             provenance, reflection_transmission, simulate)

WORK = REPO / "data" / "simulation" / "openems" / "_work"
OUT = REPO / "results" / "metrics" / "openems_validation.json"


def main():
    ok, msg = openems_available()
    print(msg)
    if not ok:
        return 1
    st = FDTDSettings(max_timesteps=60000)
    res = {"provenance": provenance(), "cases": {}}
    ref = simulate(UnitCellSpec(structure="empty"), st, WORK / "ref_y")
    print(f"reference run: {ref['wall_time_s']:.1f} s, {ref['n_cells']} cells")
    base = UnitCellSpec()
    h = base.substrate_h_mm * 1e-3
    cases = {
        "pec_plate": (UnitCellSpec(structure="pec_plate"),
                      lambda f: (-np.ones_like(f, dtype=complex), np.zeros_like(f, dtype=complex))),
        "grounded_slab": (UnitCellSpec(structure="bare_substrate", ground=True),
                          lambda f: (an.grounded_slab_reflection(f, h, base.eps_r, base.tan_delta, base.f_loss_hz),
                                     np.zeros_like(f, dtype=complex))),
        "free_slab": (UnitCellSpec(structure="bare_substrate", ground=False),
                      lambda f: an.free_standing_slab(f, h, base.eps_r, base.tan_delta, base.f_loss_hz)),
    }
    for name, (spec, exact) in cases.items():
        dev = simulate(spec, st, WORK / name)
        g, t = reflection_transmission(dev, ref)
        ge, te = exact(dev["freq_hz"])
        res["cases"][name] = {
            "wall_time_s": dev["wall_time_s"],
            "max_abs_err_gamma": float(np.max(np.abs(g - ge))),
            "rms_abs_err_gamma": float(np.sqrt(np.mean(np.abs(g - ge) ** 2))),
            "max_abs_err_T": float(np.max(np.abs(t - te))),
            "max_phase_err_gamma_deg": float(np.max(np.abs(np.angle(g / ge, deg=True)))),
            "max_passivity_excess": float(np.max(np.abs(g) ** 2 + np.abs(t) ** 2 - 1)),
        }
        np.savez(WORK / f"{name}_spectra.npz", f=dev["freq_hz"], gamma=g, T=t, gamma_exact=ge, T_exact=te)
        print(name, json.dumps(res["cases"][name], indent=1))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
