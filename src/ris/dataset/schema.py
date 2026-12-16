"""Dataset schema and data dictionary.

Data provenance categories (column ``source``) -- never mixed silently:
  analytical          closed-form / equivalent-circuit model output
  full_wave_simulation openEMS / HFSS / CST results
  experimental        laboratory measurements (VNA, SDR)          [none exist yet]
  software_test       synthetic data for software testing ONLY; must never be used
                      for scientific claims (enforced in training code)
"""
from __future__ import annotations

SOURCES = ("analytical", "full_wave_simulation", "experimental", "software_test")
SCIENTIFIC_SOURCES = ("analytical", "full_wave_simulation", "experimental")

# name: (dtype, unit, description, required)
DATA_DICTIONARY = {
    "experiment_id": ("str", "-", "Identifier of the experiment / sweep that produced the record", True),
    "state_id": ("str", "-", "Surface-state (configuration) identifier; grouping key for splits", True),
    "source": ("str", "-", f"Provenance category, one of {SOURCES}", True),
    "solver": ("str", "-", "Solver or instrument name and version", True),
    "dataset_version": ("str", "-", "Dataset version tag", True),
    "variant": ("str", "-", "reflective (ground-backed) or transmissive (no ground)", True),
    "polarization": ("str", "-", "Incident E-field direction ('x' or 'y')", True),
    "patch_mm": ("float", "mm", "Patch side length", True),
    "period_mm": ("float", "mm", "Unit-cell period", True),
    "substrate_h_mm": ("float", "mm", "Substrate thickness", True),
    "eps_r": ("float", "-", "Substrate relative permittivity (model value)", True),
    "tan_delta": ("float", "-", "Substrate loss tangent (model value)", True),
    "C_pF": ("float", "pF", "Varactor capacitance of the state", True),
    "R_ohm": ("float", "ohm", "Varactor series resistance", True),
    "L_nH": ("float", "nH", "Varactor series inductance", True),
    "freq_hz": ("float", "Hz", "Frequency", True),
    "gamma_re": ("float", "-", "Re{reflection coefficient}, referenced to patch plane", True),
    "gamma_im": ("float", "-", "Im{reflection coefficient}", True),
    "T_re": ("float", "-", "Re{transmission coefficient} normalised to free space", True),
    "T_im": ("float", "-", "Im{transmission coefficient}", True),
    "gamma_amp": ("float", "-", "|Gamma|", True),
    "gamma_phase_rad": ("float", "rad", "arg(Gamma) in (-pi, pi]", True),
    "T_amp": ("float", "-", "|T|", True),
    "absorbed": ("float", "-", "1 - |Gamma|^2 - |T|^2 (fraction of incident power dissipated)", True),
    "uncertainty_abs": ("float", "-", "Estimated absolute uncertainty of Gamma (method error floor or measurement)", True),
    "transition_timestamp": ("str", "ISO-8601", "Timestamp of the state transition (dynamic records only)", False),
    "snr_db": ("float", "dB", "Communication SNR (communication records only)", False),
    "ber": ("float", "-", "Bit error rate (communication records only)", False),
}

REQUIRED = [k for k, v in DATA_DICTIONARY.items() if v[3]]


def data_dictionary_markdown() -> str:
    rows = ["| Field | Type | Unit | Required | Description |", "|---|---|---|---|---|"]
    for k, (t, u, d, r) in DATA_DICTIONARY.items():
        rows.append(f"| `{k}` | {t} | {u} | {'yes' if r else 'no'} | {d} |")
    return "\n".join(rows)
