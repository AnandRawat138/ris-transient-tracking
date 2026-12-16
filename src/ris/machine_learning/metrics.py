"""Evaluation metrics for complex-valued electromagnetic surrogates."""
from __future__ import annotations

import time
import tracemalloc

import numpy as np
from scipy import stats


def _cplx(Y):
    return Y[:, 0] + 1j * Y[:, 1], Y[:, 2] + 1j * Y[:, 3]


def regression_metrics(Y, P) -> dict:
    err = P - Y
    ss_res = (err ** 2).sum(0)
    ss_tot = ((Y - Y.mean(0)) ** 2).sum(0)
    r2 = np.where(ss_tot > 1e-12, 1 - ss_res / np.maximum(ss_tot, 1e-12), np.nan)
    g, t = _cplx(Y)
    gp, tp = _cplx(P)
    amp_err = np.abs(np.abs(gp) - np.abs(g))
    # circular phase error: wrapped difference in (-pi, pi]; only where |Gamma| is
    # meaningful (phase is undefined as |Gamma| -> 0)
    sel = np.abs(g) > 0.1
    dphi = np.angle(gp[sel] * np.conj(g[sel]))
    return {
        "MAE": float(np.abs(err).mean()),
        "RMSE": float(np.sqrt((err ** 2).mean())),
        "R2_gamma": float(np.nanmean(r2[:2])),
        "R2_T": float(np.nanmean(r2[2:])) if np.isfinite(r2[2:]).any() else float("nan"),
        "complex_gamma_MAE": float(np.abs(gp - g).mean()),
        "amp_MAE": float(amp_err.mean()),
        "amp_MAE_dB_at_resonance_excluded": float(np.abs(20 * np.log10(np.abs(gp[sel]) + 1e-9)
                                                         - 20 * np.log10(np.abs(g[sel]))).mean()),
        "circ_phase_MAE_deg": float(np.rad2deg(np.abs(dphi)).mean()),
        "circ_phase_P95_deg": float(np.rad2deg(np.percentile(np.abs(dphi), 95))),
        "passivity_violation_rate": float(((np.abs(gp) ** 2 + np.abs(tp) ** 2) > 1.0 + 1e-6).mean()),
    }


def calibration(Y, mu, sd, levels=(0.5, 0.68, 0.8, 0.9, 0.95, 0.99)) -> dict:
    sd = np.maximum(sd, 1e-9)
    z = np.abs(Y - mu) / sd
    cov = {f"{lv:.2f}": float((z <= stats.norm.ppf(0.5 + lv / 2)).mean()) for lv in levels}
    nll = float(np.mean(0.5 * np.log(2 * np.pi * sd ** 2) + 0.5 * ((Y - mu) / sd) ** 2))
    ece = float(np.mean([abs(cov[f"{lv:.2f}"] - lv) for lv in levels]))
    # Spearman correlation between predicted std and absolute error (ranking quality)
    rho = stats.spearmanr(sd.ravel(), np.abs(Y - mu).ravel()).statistic
    return {"coverage": cov, "NLL": nll, "calibration_error": ece, "spearman_std_vs_error": float(rho),
            "mean_std": float(sd.mean())}


def timed_predict(predict_fn, X, repeats=5) -> dict:
    predict_fn(X[:10])  # warm-up
    ts = []
    tracemalloc.start()
    for _ in range(repeats):
        t0 = time.perf_counter()
        predict_fn(X)
        ts.append(time.perf_counter() - t0)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {"latency_total_s_median": float(np.median(ts)), "latency_per_sample_us": float(np.median(ts) / len(X) * 1e6),
            "peak_python_mem_MB": peak / 1e6}


def bootstrap_ci(values, n_boot=2000, alpha=0.05, seed=0, stat=np.mean):
    v = np.asarray(values)
    rng = np.random.default_rng(seed)
    bs = np.array([stat(rng.choice(v, len(v), replace=True)) for _ in range(n_boot)])
    return float(stat(v)), float(np.percentile(bs, 100 * alpha / 2)), float(np.percentile(bs, 100 * (1 - alpha / 2)))
