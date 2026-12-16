"""Analytical electromagnetic models (normal incidence, e^{+j omega t} convention).

1. Grounded dielectric slab (exact transmission-line solution) -- used to verify the
   openEMS unit-cell de-embedding and loss model.
2. Equivalent-circuit model (ECM) of a varactor-loaded patch array on a grounded
   slab: a shunt series-RLC sheet impedance in parallel with the shorted slab.
   Its geometric parameters (L_p, C_g) are NOT derived here from first principles;
   they are fitted to full-wave training data (see ``fit_ecm``) and the fit is reported.
"""
from __future__ import annotations

import dataclasses

import numpy as np
from scipy.optimize import least_squares

C0 = 299_792_458.0
EPS0 = 8.8541878128e-12
MU0 = 4e-7 * np.pi
ETA0 = np.sqrt(MU0 / EPS0)


def complex_permittivity(f_hz, eps_r: float, tan_delta: float, f_loss_hz: float | None = None):
    """Complex relative permittivity.

    If ``f_loss_hz`` is given the loss is modelled as a constant conductivity chosen so
    that tan(delta) equals ``tan_delta`` at ``f_loss_hz`` (this is what the FDTD model
    uses); otherwise tan(delta) is constant over frequency.
    """
    f = np.asarray(f_hz, dtype=float)
    if f_loss_hz is None:
        return eps_r * (1 - 1j * tan_delta) * np.ones_like(f)
    sigma = 2 * np.pi * f_loss_hz * EPS0 * eps_r * tan_delta
    return eps_r - 1j * sigma / (2 * np.pi * f * EPS0)


def grounded_slab_impedance(f_hz, h_m: float, eps_c):
    k0 = 2 * np.pi * np.asarray(f_hz) / C0
    k1 = k0 * np.sqrt(eps_c)
    eta1 = ETA0 / np.sqrt(eps_c)
    return 1j * eta1 * np.tan(k1 * h_m)


def gamma_from_impedance(z_in):
    return (z_in - ETA0) / (z_in + ETA0)


def grounded_slab_reflection(f_hz, h_m, eps_r, tan_delta, f_loss_hz=None):
    eps_c = complex_permittivity(f_hz, eps_r, tan_delta, f_loss_hz)
    return gamma_from_impedance(grounded_slab_impedance(f_hz, h_m, eps_c))


def free_standing_slab(f_hz, h_m, eps_r, tan_delta, f_loss_hz=None):
    """Reflection/transmission of an ungrounded slab (transmission normalised to free space)."""
    f = np.asarray(f_hz, dtype=float)
    eps_c = complex_permittivity(f, eps_r, tan_delta, f_loss_hz)
    k0 = 2 * np.pi * f / C0
    n = np.sqrt(eps_c)
    r12 = (1 - n) / (1 + n)
    ph = np.exp(-1j * k0 * n * h_m)
    den = 1 - r12 ** 2 * ph ** 2
    gamma = r12 * (1 - ph ** 2) / den
    t = (1 - r12 ** 2) * ph / den * np.exp(1j * k0 * h_m)  # remove free-space path
    return gamma, t


@dataclasses.dataclass
class ECMParams:
    L_p_nH: float = 2.0     # patch-array sheet inductance (fitted)
    C_g_pF: float = 0.1     # geometric gap capacitance in parallel with varactor (fitted)
    scale: float = 1.0      # varactor-to-sheet impedance transformation factor (fitted)


def ecm_sheet_impedance(f_hz, C_var_pF, R_s, L_s_nH, p: ECMParams):
    w = 2 * np.pi * np.asarray(f_hz)
    c_tot = (C_var_pF + p.C_g_pF) * 1e-12
    z_var = R_s + 1j * w * L_s_nH * 1e-9 + 1 / (1j * w * c_tot)
    return p.scale * z_var + 1j * w * p.L_p_nH * 1e-9


def ecm_reflection(f_hz, C_var_pF, R_s, L_s_nH, h_m, eps_r, tan_delta, p: ECMParams,
                   f_loss_hz=None, ground=True):
    eps_c = complex_permittivity(f_hz, eps_r, tan_delta, f_loss_hz)
    z_sheet = ecm_sheet_impedance(f_hz, C_var_pF, R_s, L_s_nH, p)
    if ground:
        z_sub = grounded_slab_impedance(f_hz, h_m, eps_c)
        z_in = z_sheet * z_sub / (z_sheet + z_sub)
        return gamma_from_impedance(z_in)
    raise NotImplementedError("ECM implemented for the ground-backed (reflective) variant only")


def fit_ecm(records: list[dict], h_m, eps_r, tan_delta, f_loss_hz=None, x0: ECMParams | None = None):
    """Fit ECM parameters to complex reflection data.

    ``records``: list of dicts with keys f_hz, gamma (complex array), C_pF, R_ohm, L_nH.
    Returns (params, rms_complex_error).
    """
    x0 = x0 or ECMParams()

    def resid(x):
        p = ECMParams(*x)
        r = []
        for rec in records:
            g = ecm_reflection(rec["f_hz"], rec["C_pF"], rec["R_ohm"], rec["L_nH"], h_m, eps_r,
                               tan_delta, p, f_loss_hz)
            d = g - rec["gamma"]
            r.append(np.concatenate([d.real, d.imag]))
        return np.concatenate(r)

    sol = least_squares(resid, [x0.L_p_nH, x0.C_g_pF, x0.scale],
                        bounds=([0.01, 0.0, 0.01], [50.0, 5.0, 100.0]))
    rms = float(np.sqrt(np.mean(sol.fun ** 2)))
    return ECMParams(*sol.x), rms
