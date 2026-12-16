"""PyAEDT (Ansys HFSS) model of the varactor-loaded split-patch unit cell.

STATUS: WRITTEN BUT NOT EXECUTED. The development workstation has no HFSS licence.
Nothing produced by this script exists in the repository until a researcher runs it
on an HFSS workstation and imports the results (experiments/import_solver_results.py).

This file is SELF-CONTAINED: copy it together with a job file to the simulation
workstation. It does not import the ``ris`` package.

Model (identical to the openEMS model in openems_unitcell.py, so the two solvers can be
cross-validated):
  * square cell of period a, FR-4 substrate (eps_r, tan_delta), PEC ground (reflective
    variant) or no ground (transmissive variant)
  * split square patch (side P, gap g normal to y) as PerfectE sheets
  * varactor = series R-L-C lumped boundary on a 0.5 mm x g sheet across the gap,
    current direction along y
  * master/slave lattice pairs on the side walls (true periodic boundary), Floquet port
    on top (and bottom for the transmissive variant), 2 modes (TE00/TM00) so both
    polarisations are obtained in one solve; de-embedded to the patch plane
  * discrete/interpolating frequency sweep matching the openEMS grid

Requirements on the simulation workstation
------------------------------------------
  * Ansys Electronics Desktop 2024 R2 (version string "2024.2") or newer, licensed HFSS
  * Python 3.10-3.12 with  pip install "ansys-aedt-core>=0.10"   (old package name: pyaedt)

Usage on the simulation workstation
-----------------------------------
  python hfss_unitcell_pyaedt.py --job hfss_job.json --out hfss_results --version 2024.2
  python hfss_unitcell_pyaedt.py --check            # only checks PyAEDT/AEDT availability

Outputs:  <out>/<run_id>.s1p|.s2p  (Floquet-mode S-parameters exported by HFSS)
          <out>/<run_id>.json       (spec, solver version, mesh/convergence settings)
          <out>/hfss_manifest.json
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
import traceback
from pathlib import Path

SUPPORTED_AEDT = ("2024.2", "2025.1", "2025.2", "2026.1")


def _import_hfss():
    """Import the HFSS class from ansys-aedt-core (new) or pyaedt (legacy)."""
    try:
        from ansys.aedt.core import Hfss  # ansys-aedt-core >= 0.10
        import ansys.aedt.core as pkg
        return Hfss, f"ansys-aedt-core {pkg.__version__}"
    except ImportError:
        pass
    try:
        from pyaedt import Hfss  # legacy name (<= 0.9)
        import pyaedt as pkg
        return Hfss, f"pyaedt {pkg.__version__} (legacy API: keyword names may differ)"
    except ImportError as exc:
        raise RuntimeError("Neither ansys-aedt-core nor pyaedt is installed: pip install ansys-aedt-core") from exc


def check_environment(version: str) -> dict:
    info = {"python": platform.python_version(), "platform": platform.platform(), "requested_aedt": version}
    try:
        _, pk = _import_hfss()
        info["pyaedt"] = pk
    except RuntimeError as exc:
        info["pyaedt"] = None
        info["error"] = str(exc)
    if version not in SUPPORTED_AEDT:
        info["warning"] = f"AEDT {version} not in tested-target list {SUPPORTED_AEDT}"
    return info


def build_cell(hfss, spec: dict, sweep: dict) -> dict:
    """Create geometry, materials, boundaries, ports and setup for one cell."""
    m = hfss.modeler
    m.model_units = "mm"
    a, P, g, h = spec["period_mm"], spec["patch_mm"], spec["gap_mm"], spec["substrate_h_mm"]
    air_above = 0.5 * 299.792458 / (sweep["f_min_hz"] / 1e9)  # lambda_max / 2 [mm]
    hfss["a"] = f"{a}mm"
    hfss["P"] = f"{P}mm"
    hfss["g"] = f"{g}mm"
    hfss["h"] = f"{h}mm"
    hfss["Hair"] = f"{air_above:.3f}mm"
    hfss["Cvar"] = f"{spec['C_pF']}pF"
    hfss["Rs"] = f"{spec['R_ohm']}ohm"
    hfss["Ls"] = f"{spec['L_nH']}nH"

    # Material: FR-4 with the SAME eps_r / tan_delta as the openEMS model.
    # (HFSS uses a frequency-independent tan_delta here; openEMS uses constant
    #  conductivity matched at f_loss. Differences away from f_loss are expected and are
    #  part of the cross-solver comparison.)
    mat_name = "FR4_ris_model"
    if mat_name not in hfss.materials.material_keys:
        mat = hfss.materials.add_material(mat_name)
        mat.permittivity = spec["eps_r"]
        mat.dielectric_loss_tangent = spec["tan_delta"]

    sub = m.create_box(origin=["-a/2", "-a/2", "0mm"], sizes=["a", "a", "h"], name="substrate", material=mat_name)
    z_bottom = "-Hair" if not spec["ground"] else "0mm"
    height = "h+2*Hair" if not spec["ground"] else "h+Hair"
    air = m.create_box(origin=["-a/2", "-a/2", z_bottom], sizes=["a", "a", height], name="airbox", material="vacuum")

    if spec["ground"]:
        gnd = m.create_rectangle(orientation="XY", origin=["-a/2", "-a/2", "0mm"], sizes=["a", "a"], name="ground")
        hfss.assign_perfecte_to_sheets(gnd, name="PEC_ground")
    p1 = m.create_rectangle(orientation="XY", origin=["-P/2", "g/2", "h"], sizes=["P", "P/2-g/2"], name="patch_top")
    p2 = m.create_rectangle(orientation="XY", origin=["-P/2", "-P/2", "h"], sizes=["P", "P/2-g/2"], name="patch_bot")
    hfss.assign_perfecte_to_sheets([p1, p2], name="PEC_patch")

    # Varactor sheet: 0.5 mm wide across the gap; current flows along +y.
    var = m.create_rectangle(orientation="XY", origin=["-0.25mm", "-g/2", "h"], sizes=["0.5mm", "g"], name="varactor")
    hfss.assign_lumped_rlc_to_sheet(
        assignment=var.name,
        start_direction=[[0, -g / 2, h], [0, g / 2, h]],   # integration line (mm)
        name="Varactor_RLC",
        rlc_type="Serial",
        resistance=spec["R_ohm"],
        inductance=spec["L_nH"] * 1e-9,
        capacitance=spec["C_pF"] * 1e-12,
    )

    # Periodic boundaries: master/slave pairs on the four side faces of the air box.
    hfss.auto_assign_lattice_pairs(assignment=air.name)

    # Floquet port(s). Two modes (TE00, TM00) -> both incident polarisations.
    top = air.top_face_z
    deembed_top = f"{air_above:.3f}mm"  # de-embed to the patch plane z = h
    # lattice vectors left to PyAEDT's automatic detection from the lattice pairs
    hfss.create_floquet_port(assignment=top, modes=2, name="FP_top", deembed_distance=deembed_top)
    if not spec["ground"]:
        bot = air.bottom_face_z
        # Reference plane z = 0 (bottom of substrate). The importer converts the HFSS
        # transmission to the openEMS convention (normalised to free space over h) by
        # multiplying by exp(+j k0 h).
        hfss.create_floquet_port(assignment=bot, modes=2, name="FP_bottom",
                                 deembed_distance=f"{air_above:.3f}mm")

    f_mid = 0.5 * (sweep["f_min_hz"] + sweep["f_max_hz"]) / 1e9
    setup = hfss.create_setup(name="Setup1")
    setup.props["Frequency"] = f"{sweep['f_max_hz'] / 1e9}GHz"   # adapt at highest frequency
    setup.props["MaximumPasses"] = sweep.get("max_passes", 20)
    setup.props["MaximumDeltaS"] = sweep.get("delta_s", 0.005)
    setup.props["MinimumConvergedPasses"] = 2
    hfss.create_linear_count_sweep(setup="Setup1", units="GHz", start_frequency=sweep["f_min_hz"] / 1e9,
                                   stop_frequency=sweep["f_max_hz"] / 1e9, num_of_freq_points=sweep["n_points"],
                                   name="Sweep1", sweep_type="Interpolating", save_fields=False)
    return {"air_above_mm": air_above, "f_mid_ghz": f_mid}


def run_job(job: dict, out: Path, version: str, non_graphical: bool = True) -> int:
    Hfss, pk = _import_hfss()
    out.mkdir(parents=True, exist_ok=True)
    manifest = {"pyaedt": pk, "requested_aedt": version, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "runs": []}
    for k, spec in enumerate(job["runs"]):
        rid = spec["run_id"]
        if (out / f"{rid}.json").exists():
            continue
        proj = str(out / "aedt" / f"{rid}.aedt")
        t0 = time.time()
        hfss = None
        try:
            hfss = Hfss(project=proj, design=f"cell_{rid}", solution_type="Modal", version=version,
                        non_graphical=non_graphical, new_desktop=True, close_on_exit=True)
            info = build_cell(hfss, spec, job["sweep"])
            ok = hfss.analyze_setup("Setup1")
            if not ok:
                raise RuntimeError("analyze_setup returned False")
            ts = hfss.export_touchstone(setup="Setup1", sweep="Sweep1", output_file=str(out / f"{rid}.s{2 if not spec['ground'] else 1}p"))
            meta = {"run_id": rid, "spec": spec, "sweep": job["sweep"], "solver": "Ansys HFSS",
                    "aedt_version": getattr(hfss, "aedt_version_id", version), "pyaedt": pk,
                    "touchstone": str(ts), "wall_time_s": time.time() - t0, "source": "full_wave_simulation",
                    "port_modes": "Floquet TE00/TM00; check mode-to-polarisation mapping in the AEDT GUI",
                    **info}
            (out / f"{rid}.json").write_text(json.dumps(meta, indent=2))
            manifest["runs"].append({"run_id": rid, "status": "ok"})
            print(f"[{k + 1}/{len(job['runs'])}] {rid} ok ({time.time() - t0:.0f}s)")
        except Exception as exc:
            manifest["runs"].append({"run_id": rid, "status": "failed", "error": repr(exc)})
            traceback.print_exc()
        finally:
            if hfss is not None:
                try:
                    hfss.save_project()
                    hfss.release_desktop(close_projects=True, close_desktop=True)
                except Exception:
                    pass
    (out / "hfss_manifest.json").write_text(json.dumps(manifest, indent=2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--job", type=Path)
    ap.add_argument("--out", type=Path, default=Path("hfss_results"))
    ap.add_argument("--version", default="2024.2")
    ap.add_argument("--graphical", action="store_true")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check or a.job is None:
        print(json.dumps(check_environment(a.version), indent=2))
        return 0
    job = json.loads(a.job.read_text())
    return run_job(job, a.out, a.version, non_graphical=not a.graphical)


if __name__ == "__main__":
    sys.exit(main())
