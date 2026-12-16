"""RIS-assisted narrowband/OFDM channel built from unit-cell reflection data.

Assumptions (all stated in the paper):
  * Far-field per-element model following the free-space RIS path-loss model of
    Tang et al. (2021), with isotropic element patterns (cos^q factor q = 0).
  * Local periodicity approximation: every element reflects as the infinite periodic
    array in the same state (mutual coupling between *different* neighbouring states
    is not modelled).
  * Quasi-static transitions: during a bias transition each element's reflection is
    Gamma(C(t)), valid when the bias time constant >> electromagnetic ring-down time
    (checked against the FDTD ring-down in characterization.transient).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import PchipInterpolator

C0 = 299_792_458.0


class StateResponse:
    """Gamma(C, f) for one element family (fixed patch, R, polarisation) from data."""

    def __init__(self, C_pF: np.ndarray, freq_hz: np.ndarray, gamma: np.ndarray):
        o = np.argsort(C_pF)
        self.C = np.asarray(C_pF)[o]
        self.f = np.asarray(freq_hz)
        self.G = np.asarray(gamma)[o]            # (n_C, n_f)
        lc = np.log(self.C)
        self._re = PchipInterpolator(lc, self.G.real, axis=0, extrapolate=False)
        self._im = PchipInterpolator(lc, self.G.imag, axis=0, extrapolate=False)

    def gamma(self, C_pF, f_hz):
        """Gamma at arbitrary capacitances (array) and frequencies (array) -> (len(C), len(f))."""
        C = np.clip(np.asarray(C_pF, dtype=float), self.C[0], self.C[-1])
        g = self._re(np.log(C)) + 1j * self._im(np.log(C))          # (len(C), n_f_data)
        f = np.atleast_1d(f_hz)
        out = np.empty((g.shape[0], len(f)), complex)
        for k in range(g.shape[0]):
            out[k] = np.interp(f, self.f, g[k].real) + 1j * np.interp(f, self.f, g[k].imag)
        return out


@dataclass
class Geometry:
    nx: int = 16
    ny: int = 16
    period_m: float = 12e-3
    tx: tuple = (-1.5, 0.0, 2.0)      # metres; RIS centred at origin in z = 0 plane
    rx: tuple = (1.2, 0.8, 1.5)
    g_tx_dbi: float = 6.0
    g_rx_dbi: float = 3.0
    direct_attenuation_db: float = 25.0  # obstructed direct path (scenario parameter)


def element_positions(geo: Geometry):
    xs = (np.arange(geo.nx) - (geo.nx - 1) / 2) * geo.period_m
    ys = (np.arange(geo.ny) - (geo.ny - 1) / 2) * geo.period_m
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    return np.column_stack([X.ravel(), Y.ravel(), np.zeros(X.size)])


def cascaded_coefficients(geo: Geometry, f_hz, rx=None):
    """Per-element cascaded coefficient a_i(f) (without Gamma) and the direct path h_d(f)."""
    rx = np.asarray(rx if rx is not None else geo.rx)
    p = element_positions(geo)
    f = np.atleast_1d(f_hz)
    lam = C0 / f
    rt = np.linalg.norm(p - np.asarray(geo.tx), axis=1)
    rr = np.linalg.norm(p - rx, axis=1)
    gt, gr = 10 ** (geo.g_tx_dbi / 10), 10 ** (geo.g_rx_dbi / 10)
    dxdy = geo.period_m ** 2
    g_el = 4 * np.pi * dxdy / lam ** 2
    amp = np.sqrt(gt * gr * g_el[None, :] * dxdy * lam[None, :] ** 2 / (64 * np.pi ** 3)) / (rt * rr)[:, None]
    a = amp * np.exp(-1j * 2 * np.pi * f[None, :] * (rt + rr)[:, None] / C0)        # (N, n_f)
    rd = np.linalg.norm(np.asarray(geo.tx) - rx)
    hd = np.sqrt(gt * gr) * lam / (4 * np.pi * rd) * np.exp(-1j * 2 * np.pi * f * rd / C0)
    hd = hd * 10 ** (-geo.direct_attenuation_db / 20)
    return a, hd


def best_states(a_fc: np.ndarray, hd_fc: complex, sr: StateResponse, fc: float, candidates=None):
    """Per-element discrete state choice that co-phases each element with the direct path.

    Uses the *available* simulated states only (finite phase resolution and the
    amplitude-phase coupling of the real unit cell are therefore included).
    """
    Cs = sr.C if candidates is None else np.asarray(candidates)
    G = sr.gamma(Cs, [fc])[:, 0]                       # (n_states,)
    ref = np.exp(1j * np.angle(hd_fc)) if abs(hd_fc) > 0 else 1.0
    score = np.real(a_fc[:, None] * G[None, :] * np.conj(ref))
    return Cs[np.argmax(score, axis=1)]


def ris_channel(a, hd, gamma_elems):
    """h(f) = h_d(f) + sum_i a_i(f) Gamma_i(f).   gamma_elems: (N, n_f)."""
    return hd + np.sum(a * gamma_elems, axis=0)
