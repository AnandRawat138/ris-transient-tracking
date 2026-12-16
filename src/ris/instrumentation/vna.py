"""Vector network analyser interface, calibration records, repeatability and uncertainty.

STATUS: the SCPI driver is written against vendor documentation patterns and has NOT
been tested on hardware (none is connected to the development workstation). Use the
``check_connection`` step and verify every command against your instrument's
programming manual before trusting data. ``DemoVNA`` produces SIMULATED SOFTWARE-TEST
DATA only; every record it returns is labelled source='software_test', demo=True.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

# SCPI command profiles (to be verified per instrument/firmware)
PROFILES = {
    "keysight_pna": {
        "start": ":SENS1:FREQ:STAR {f}", "stop": ":SENS1:FREQ:STOP {f}", "points": ":SENS1:SWE:POIN {n}",
        "ifbw": ":SENS1:BAND {bw}", "single": ":INIT1:CONT OFF;:INIT1:IMM;*OPC?",
        "select": ":CALC1:PAR:SEL '{name}'", "define": ":CALC1:PAR:DEF:EXT '{name}','{sp}'",
        "data": ":CALC1:DATA? SDATA", "format": ":FORM:DATA ASCii,0",
    },
    "rs_znb": {
        "start": "SENS1:FREQ:STAR {f}", "stop": "SENS1:FREQ:STOP {f}", "points": "SENS1:SWE:POIN {n}",
        "ifbw": "SENS1:BAND {bw}", "single": "INIT1:CONT OFF;:INIT1:IMM;*OPC?",
        "select": "CALC1:PAR:SEL '{name}'", "define": "CALC1:PAR:SDEF '{name}','{sp}'",
        "data": "CALC1:DATA? SDAT", "format": "FORM:DATA ASCii",
    },
}


@dataclass
class SweepSettings:
    f_start_hz: float = 3e9
    f_stop_hz: float = 8e9
    n_points: int = 251
    ifbw_hz: float = 1e3
    sparam: str = "S11"

    def validate(self):
        if not (0 < self.f_start_hz < self.f_stop_hz):
            raise ValueError("invalid frequency range")
        if not (2 <= self.n_points <= 100001):
            raise ValueError("invalid number of points")
        if self.sparam not in ("S11", "S21", "S12", "S22"):
            raise ValueError("sparam must be S11/S21/S12/S22")


@dataclass
class Measurement:
    freq_hz: np.ndarray
    s: np.ndarray
    sparam: str
    timestamp_utc: str
    monotonic_s: float
    instrument: str
    source: str                     # 'experimental' or 'software_test'
    demo: bool
    state_label: str = ""
    calibration_id: str | None = None
    meta: dict = field(default_factory=dict)


class VNA:
    """pyvisa-based driver. Every call is logged; no silent retries."""

    def __init__(self, resource: str, profile: str = "keysight_pna", timeout_ms: int = 30000):
        if profile not in PROFILES:
            raise ValueError(f"unknown profile {profile}")
        self.resource, self.p, self.timeout = resource, PROFILES[profile], timeout_ms
        self.inst = None
        self.idn = None

    def connect(self):
        import pyvisa

        rm = pyvisa.ResourceManager()
        self.inst = rm.open_resource(self.resource)
        self.inst.timeout = self.timeout
        self.idn = self.inst.query("*IDN?").strip()
        log.info("connected: %s", self.idn)
        return self.idn

    def check_connection(self) -> dict:
        """Instrument connection test: *IDN?, error queue, optional clock."""
        out = {"resource": self.resource, "ok": False}
        try:
            out["idn"] = self.connect()
            out["error_queue"] = self.inst.query("SYST:ERR?").strip()
            try:
                out["instrument_time"] = self.inst.query("SYST:TIME?").strip()
            except Exception:
                out["instrument_time"] = None
            out["ok"] = True
        except Exception as exc:
            out["error"] = repr(exc)
        return out

    def configure(self, s: SweepSettings):
        s.validate()
        w = self.inst.write
        w(self.p["start"].format(f=s.f_start_hz))
        w(self.p["stop"].format(f=s.f_stop_hz))
        w(self.p["points"].format(n=s.n_points))
        w(self.p["ifbw"].format(bw=s.ifbw_hz))
        w(self.p["define"].format(name="ris_meas", sp=s.sparam))
        w(self.p["select"].format(name="ris_meas"))
        w(self.p["format"])
        self.settings = s

    def measure(self, state_label: str, calibration_id: str | None) -> Measurement:
        s = self.settings
        self.inst.query(self.p["single"])
        raw = np.array(self.inst.query(self.p["data"]).strip().split(","), dtype=float)
        if raw.size != 2 * s.n_points:
            raise RuntimeError(f"expected {2 * s.n_points} values, got {raw.size}")
        return Measurement(np.linspace(s.f_start_hz, s.f_stop_hz, s.n_points), raw[0::2] + 1j * raw[1::2], s.sparam,
                           _utc(), time.monotonic(), self.idn or "?", "experimental", False, state_label,
                           calibration_id, {"settings": asdict(s)})


class DemoVNA:
    """SIMULATED SOFTWARE-TEST instrument. Returns full-wave dataset spectra plus noise
    so the GUI and analysis code can be exercised. NOT a measurement."""

    def __init__(self, spectra: dict[str, tuple[np.ndarray, np.ndarray]], noise_std: float = 0.005, seed: int = 0):
        self.spectra, self.noise, self.rng = spectra, noise_std, np.random.default_rng(seed)
        self.idn = "DEMO-VNA (simulated software-test data)"

    def check_connection(self):
        return {"resource": "demo", "ok": True, "idn": self.idn, "demo": True}

    def configure(self, s: SweepSettings):
        s.validate()
        self.settings = s

    def measure(self, state_label: str, calibration_id: str | None = None) -> Measurement:
        f0, g0 = self.spectra[state_label]
        s = self.settings
        f = np.linspace(s.f_start_hz, s.f_stop_hz, s.n_points)
        g = np.interp(f, f0, g0.real) + 1j * np.interp(f, f0, g0.imag)
        g = g + self.noise / np.sqrt(2) * (self.rng.standard_normal(f.size) + 1j * self.rng.standard_normal(f.size))
        return Measurement(f, g, s.sparam, _utc(), time.monotonic(), self.idn, "software_test", True, state_label,
                           calibration_id, {"note": "SIMULATED SOFTWARE-TEST DATA - not a measurement"})


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


@dataclass
class CalibrationRecord:
    cal_id: str
    date_utc: str
    cal_type: str                 # e.g. 'SOLT 1-port', 'TRL', 'response/through'
    cal_kit: str
    operator: str
    f_start_hz: float
    f_stop_hz: float
    valid_hours: float = 8.0
    temperature_c: float | None = None
    notes: str = ""

    def is_valid(self, at: datetime | None = None) -> bool:
        at = at or datetime.now(timezone.utc)
        return at <= datetime.fromisoformat(self.date_utc) + timedelta(hours=self.valid_hours)


class CalibrationRegistry:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.records = [CalibrationRecord(**r) for r in json.loads(self.path.read_text())] if self.path.exists() else []

    def add(self, rec: CalibrationRecord):
        if any(r.cal_id == rec.cal_id for r in self.records):
            raise ValueError("duplicate calibration id")
        self.records.append(rec)
        self.path.write_text(json.dumps([asdict(r) for r in self.records], indent=2))

    def latest_valid(self) -> CalibrationRecord | None:
        v = [r for r in self.records if r.is_valid()]
        return max(v, key=lambda r: r.date_utc) if v else None


def repeatability(meas: list[Measurement], coverage_k: float = 2.0) -> dict:
    """GUM Type-A evaluation over repeated sweeps of the same state.

    Returns mean, standard uncertainty of the mean (re/im, per frequency) and the
    expanded uncertainty U = k*u of |S| (first-order propagation)."""
    if len(meas) < 2:
        raise ValueError("need >= 2 repeated sweeps")
    S = np.stack([m.s for m in meas])
    n = S.shape[0]
    mean = S.mean(0)
    u_re = S.real.std(0, ddof=1) / np.sqrt(n)
    u_im = S.imag.std(0, ddof=1) / np.sqrt(n)
    mag = np.abs(mean) + 1e-15
    u_mag = np.sqrt((mean.real / mag * u_re) ** 2 + (mean.imag / mag * u_im) ** 2)
    return {"n": n, "freq_hz": meas[0].freq_hz, "mean": mean, "u_re": u_re, "u_im": u_im, "U_mag": coverage_k * u_mag,
            "k": coverage_k, "max_sweep_to_sweep_dev": float(np.max(np.abs(S - mean))),
            "sources": sorted({m.source for m in meas})}


def export_measurements(meas: list[Measurement], path: Path):
    """CSV with full metadata; demo data are flagged in every row."""
    import pandas as pd

    rows = []
    for m in meas:
        for f, s in zip(m.freq_hz, m.s):
            rows.append({"timestamp_utc": m.timestamp_utc, "monotonic_s": m.monotonic_s, "instrument": m.instrument,
                         "source": m.source, "demo": m.demo, "state_label": m.state_label,
                         "calibration_id": m.calibration_id, "sparam": m.sparam, "freq_hz": f,
                         "re": s.real, "im": s.imag})
    pd.DataFrame(rows).to_csv(path, index=False)
