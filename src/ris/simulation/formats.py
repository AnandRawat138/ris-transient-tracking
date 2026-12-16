"""Readers/writers for exchanged electromagnetic data: Touchstone, CSV, HDF5, JSON, NumPy.

All importers return a ``SpectralRecordSet``: a long-format pandas DataFrame with the
columns of ``ris.dataset.schema.SPECTRAL_COLUMNS`` (at least freq_hz and complex
reflection), plus a provenance dict. Validation happens in ``ris.dataset.validation``.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


@dataclass
class SpectralRecordSet:
    frame: pd.DataFrame
    provenance: dict = field(default_factory=dict)


def write_touchstone(path, freq_hz, s11, s21=None, comment: str = "", z0: float = 376.730313668):
    """Write a 1-port (.s1p) or 2-port (.s2p, reciprocal & symmetric assumption stated) file.

    The reference impedance is the free-space wave impedance because the coefficients
    are plane-wave reflection/transmission coefficients, not circuit S-parameters.
    For .s2p, S12 = S21 (reciprocity) and S22 = S11 are written ONLY as placeholders;
    the comment header states this. Use S11/S21 only.
    """
    path = Path(path)
    f = np.asarray(freq_hz)
    lines = [f"! {comment}", "! Plane-wave coefficients from unit-cell simulation; Z0 = eta0 (free space)"]
    if s21 is None:
        lines.append(f"# Hz S RI R {z0:.6f}")
        for fi, a in zip(f, s11):
            lines.append(f"{fi:.6e} {a.real:.9e} {a.imag:.9e}")
    else:
        lines.append("! S12:=S21 and S22:=S11 are placeholders (reciprocity/symmetry NOT verified).")
        lines.append(f"# Hz S RI R {z0:.6f}")
        for fi, a, b in zip(f, s11, s21):
            lines.append(f"{fi:.6e} {a.real:.9e} {a.imag:.9e} {b.real:.9e} {b.imag:.9e} "
                         f"{b.real:.9e} {b.imag:.9e} {a.real:.9e} {a.imag:.9e}")
    path.write_text("\n".join(lines) + "\n")


def read_touchstone(path) -> SpectralRecordSet:
    """Read .s1p/.s2p with scikit-rf (handles RI/MA/DB and unit prefixes)."""
    import skrf

    nw = skrf.Network(str(path))
    df = pd.DataFrame({"freq_hz": nw.f, "gamma_re": nw.s[:, 0, 0].real, "gamma_im": nw.s[:, 0, 0].imag})
    if nw.nports >= 2:
        df["T_re"], df["T_im"] = nw.s[:, 1, 0].real, nw.s[:, 1, 0].imag
    return SpectralRecordSet(df, {"format": "touchstone", "file": str(path), "z0": float(np.real(nw.z0[0, 0]))})


_ALIASES = {
    "freq_hz": ["freq_hz", "frequency_hz", "f_hz", "freq", "frequency"],
    "gamma_re": ["gamma_re", "s11_re", "re(s11)", "re_s11"],
    "gamma_im": ["gamma_im", "s11_im", "im(s11)", "im_s11"],
    "s11_db": ["s11_db", "db(s11)", "|s11| [db]", "mag_s11_db"],
    "s11_deg": ["s11_deg", "ang_deg(s11)", "arg(s11) [deg]", "phase_s11_deg"],
}


def _find(cols, names):
    low = {c.lower().strip(): c for c in cols}
    for n in names:
        if n in low:
            return low[n]
    return None


def read_csv_export(path, freq_unit: str | None = None) -> SpectralRecordSet:
    """Read a generic CSV export (e.g. HFSS/CST 'export to CSV').

    Accepts real/imag columns or dB/degree columns. Frequency unit is inferred from the
    header ('GHz'/'MHz') unless ``freq_unit`` is given.
    """
    raw = pd.read_csv(path)
    fcol = _find(raw.columns, _ALIASES["freq_hz"]) or next((c for c in raw.columns if "freq" in c.lower()), None)
    if fcol is None:
        raise ValueError(f"{path}: no frequency column found in {list(raw.columns)}")
    unit = freq_unit or ("GHz" if "ghz" in fcol.lower() else "MHz" if "mhz" in fcol.lower() else "Hz")
    scale = {"Hz": 1.0, "MHz": 1e6, "GHz": 1e9}[unit]
    df = pd.DataFrame({"freq_hz": raw[fcol].astype(float) * scale})
    re_c, im_c = _find(raw.columns, _ALIASES["gamma_re"]), _find(raw.columns, _ALIASES["gamma_im"])
    db_c, deg_c = _find(raw.columns, _ALIASES["s11_db"]), _find(raw.columns, _ALIASES["s11_deg"])
    if re_c and im_c:
        df["gamma_re"], df["gamma_im"] = raw[re_c].astype(float), raw[im_c].astype(float)
    elif db_c and deg_c:
        mag = 10 ** (raw[db_c].astype(float) / 20)
        ph = np.deg2rad(raw[deg_c].astype(float))
        df["gamma_re"], df["gamma_im"] = mag * np.cos(ph), mag * np.sin(ph)
    else:
        raise ValueError(f"{path}: need (re, im) or (dB, deg) reflection columns")
    return SpectralRecordSet(df, {"format": "csv", "file": str(path), "freq_unit": unit})


def write_hdf5(path, frame: pd.DataFrame, provenance: dict):
    import h5py

    with h5py.File(path, "w") as h:
        for c in frame.columns:
            col = frame[c]
            h.create_dataset(c, data=col.astype(str).to_numpy().astype("S") if col.dtype == object else col.to_numpy())
        h.attrs["provenance"] = json.dumps(provenance)


def read_hdf5(path) -> SpectralRecordSet:
    import h5py

    with h5py.File(path, "r") as h:
        d = {k: h[k][()] for k in h.keys()}
        prov = json.loads(h.attrs.get("provenance", "{}"))
    d = {k: (v.astype(str) if v.dtype.kind == "S" else v) for k, v in d.items()}
    return SpectralRecordSet(pd.DataFrame(d), prov)


def read_json(path) -> SpectralRecordSet:
    obj = json.loads(Path(path).read_text())
    return SpectralRecordSet(pd.DataFrame(obj["records"]), obj.get("provenance", {}))


def read_numpy(path) -> SpectralRecordSet:
    """.npz with freq_hz and complex 'gamma' (and optional 'T')."""
    z = np.load(path)
    df = pd.DataFrame({"freq_hz": z["freq_hz"], "gamma_re": z["gamma"].real, "gamma_im": z["gamma"].imag})
    if "T" in z:
        df["T_re"], df["T_im"] = z["T"].real, z["T"].imag
    return SpectralRecordSet(df, {"format": "npz", "file": str(path)})


def import_any(path) -> SpectralRecordSet:
    p = Path(path)
    ext = p.suffix.lower()
    if ext in (".s1p", ".s2p"):
        return read_touchstone(p)
    if ext == ".csv":
        return read_csv_export(p)
    if ext in (".h5", ".hdf5"):
        return read_hdf5(p)
    if ext == ".json":
        return read_json(p)
    if ext == ".npz":
        return read_numpy(p)
    raise ValueError(f"unsupported format: {ext}")
