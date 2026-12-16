"""Dynamic surface characterisation.

Two physically distinct time scales are separated:
 1. Electromagnetic ring-down of a fixed state (ns): extracted from the FDTD reflected
    time signal (genuine full-wave result).
 2. Bias-network state transition (us): MODELLED as a first-order response of the
    varactor capacitance,  C(t) = C_b + (C_a - C_b) exp(-(t - t0)/tau),  with per-element
    random variation of tau and onset jitter. tau is a parameter of the driver circuit
    and must be MEASURED on hardware (pending). No transient measurement exists.

``StateHistory`` keeps a timestamped, append-only log of every commanded state.
"""
from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


def em_ringdown_time(t_s: np.ndarray, v_tot: np.ndarray, v_inc: np.ndarray | None = None, level_db: float = -40.0):
    """Time after the reflected-signal peak at which its envelope falls below level_db.

    Envelope via the analytic signal. Returns (ringdown_s, decay_rate_np_per_s or nan).
    ringdown_s is NaN if the level is never reached within the record (censored); use
    ``censored_lower_bound`` = t_end - t_peak in that case.
    """
    from scipy.signal import hilbert

    if v_inc is not None and len(v_inc) < len(v_tot):
        # the empty reference run stops earlier (its energy decays faster); after it ends
        # the incident pulse has decayed (-50 dB energy criterion), so zero-padding is exact
        # to that level. Truncating the device signal instead would cut the resonance tail.
        v_inc = np.concatenate([v_inc, np.zeros(len(v_tot) - len(v_inc))])
    s = v_tot - (v_inc[: len(v_tot)] if v_inc is not None else 0)
    env = np.abs(hilbert(s))
    k = int(np.argmax(env))
    thr = env[k] * 10 ** (level_db / 20)
    below = np.flatnonzero(env[k:] < thr)
    t_rd = float(t_s[k + below[0]] - t_s[k]) if below.size else float("nan")
    # log-linear fit of the envelope decay between -6 dB and level_db+10 dB
    seg = (env[k:] < env[k] * 10 ** (-6 / 20)) & (env[k:] > thr * 10 ** (10 / 20))
    idx = k + np.flatnonzero(seg)
    rate = float(-np.polyfit(t_s[idx], np.log(env[idx]), 1)[0]) if idx.size > 5 else float("nan")
    return t_rd, rate


@dataclass
class TransitionModel:
    tau_s: float = 5e-6            # nominal bias time constant (ASSUMPTION, to be measured)
    tau_rel_std: float = 0.10      # element-to-element variation (ASSUMPTION)
    onset_jitter_s: float = 0.5e-6  # driver timing skew across elements (ASSUMPTION)
    seed: int = 0

    def capacitance_trajectories(self, C_from, C_to, t, t0=0.0, rng=None):
        rng = rng or np.random.default_rng(self.seed)
        C_from, C_to = np.asarray(C_from, float), np.asarray(C_to, float)
        n = C_from.size
        tau = self.tau_s * np.clip(1 + self.tau_rel_std * rng.standard_normal(n), 0.2, None)
        on = t0 + self.onset_jitter_s * rng.random(n)
        dt = np.clip(t[None, :] - on[:, None], 0, None)
        # interpolate in log C (varactor C-V is strongly nonlinear; log interpolation keeps C > 0)
        w = np.exp(-dt / tau[:, None])
        return np.exp(np.log(C_to)[:, None] + (np.log(C_from) - np.log(C_to))[:, None] * w)   # (n, len(t))

    def settling_time(self, tol=0.02):
        """Nominal time for |C - C_b| to fall below tol*|C_a - C_b| (single element)."""
        return self.tau_s * np.log(1 / tol) + self.onset_jitter_s


def response_settling(t, metric, final_value, tol):
    """First time after which |metric - final| stays below tol."""
    bad = np.flatnonzero(np.abs(np.asarray(metric) - final_value) > tol)
    return float(t[bad[-1] + 1]) if bad.size and bad[-1] + 1 < len(t) else (float(t[0]) if not bad.size else float("nan"))


class StateHistory:
    """Append-only timestamped log of commanded surface states (CSV + JSON payload)."""

    FIELDS = ["timestamp_utc", "monotonic_s", "sequence_id", "step", "state_label", "source", "payload_json"]

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            with self.path.open("w", newline="") as fh:
                csv.writer(fh).writerow(self.FIELDS)

    def record(self, sequence_id: str, step: int, state_label: str, source: str, payload: dict):
        if source not in ("software_test", "simulation", "hardware"):
            raise ValueError("source must be software_test, simulation or hardware")
        row = [time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()) + f".{int(time.time() * 1e6) % 1000000:06d}Z",
               f"{time.monotonic():.6f}", sequence_id, step, state_label, source, json.dumps(payload)]
        with self.path.open("a", newline="") as fh:
            csv.writer(fh).writerow(row)
        return row

    def read(self):
        with self.path.open() as fh:
            return list(csv.DictReader(fh))


def load_sequence(path: Path) -> list[dict]:
    """Predefined laboratory state sequence (JSON list of {label, C_pF or config, dwell_s})."""
    seq = json.loads(Path(path).read_text())
    for i, s in enumerate(seq):
        if "label" not in s or "dwell_s" not in s:
            raise ValueError(f"sequence step {i} needs 'label' and 'dwell_s'")
        if s["dwell_s"] <= 0:
            raise ValueError(f"sequence step {i}: dwell_s must be > 0")
    return seq


__all__ = ["em_ringdown_time", "TransitionModel", "response_settling", "StateHistory", "load_sequence", "asdict"]
