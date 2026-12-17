"""Experiments 5, 6, 10 (system part) and hardware-fault detection.

E5  dynamic characterisation
    (a) EM ring-down of every simulated state from the FDTD reflected time signal
    (b) log(C)-interpolation error against extra mid-point FDTD runs
    (c) modelled bias transition of a 16x16 RIS: settling of the designated link
E6  communication continuity before / during / after a predefined reconfiguration,
    scenarios: no RIS, fixed RIS, dynamic (genie / conventional / AI-assisted receivers)
E10 system ablations: AI receiver without temporal information, without uncertainty
    gating, without physics constraints (MLP surrogate)
EF  hardware fault (stuck element) detection from uniform-state reflection residuals

The *true* channel uses full-wave Gamma (PCHIP in log C over the 16 sweep + 15 mid-point
FDTD states). AI receivers use the trained surrogate, which saw only the 16 sweep states.
Usage: python experiments/exp_dynamic_comms.py [--quick]
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from ris.characterization.transient import StateHistory, TransitionModel, em_ringdown_time  # noqa: E402
from ris.communication.link import LinkConfig, scatter_component, simulate_link  # noqa: E402
from ris.communication.ris_channel import (Geometry, StateResponse, best_states, cascaded_coefficients,  # noqa: E402
                                           ris_channel)
from ris.dataset.build import load_processed  # noqa: E402
from ris.dataset.split import grouped_split  # noqa: E402
from ris.machine_learning.features import make_features, make_targets  # noqa: E402
from ris.machine_learning.metrics import bootstrap_ci  # noqa: E402
from ris.physics_informed.models import DeepEnsemble, PhysicsConfig, PointwiseNN, TrainConfig  # noqa: E402

sys.path.insert(0, str(REPO / "experiments"))
from exp_surrogates import fit_ecm_prior  # noqa: E402

OUT = REPO / "results" / "metrics" / "dynamic"
log = logging.getLogger("dyn")
FAMILY = dict(patch_mm=10.0, R_ohm=2.5, polarization="y", variant="reflective")


# ----------------------------------------------------------------------------- data
def family_truth(df):
    d = df
    for k, v in FAMILY.items():
        d = d[d[k] == v]
    C, G = [], []
    for sid, g in d.groupby("state_id"):
        g = g.sort_values("freq_hz")
        C.append(g.C_pF.iloc[0])
        G.append((g.gamma_re + 1j * g.gamma_im).to_numpy())
        f = g.freq_hz.to_numpy()
    mid = []
    for p in sorted((REPO / "data/simulation/openems/midpoints").glob("*.json")):
        m = json.loads(p.read_text())
        z = np.load(p.with_suffix(".npz"))
        mid.append((m["spec"]["C_pF"], z["gamma"]))
    return np.array(C), f, np.array(G), mid


def train_surrogate(df, phys: PhysicsConfig, quick, name, save=True):
    """Surrogate used by the AI receiver: trained on all sweep states (85/15 grouped
    train/val split for early stopping), ensemble of 5 for uncertainty."""
    sp = grouped_split(df, fractions=(0.85, 0.15, 0.0), seed=0)
    tr, va = df.iloc[sp["train"]], df.iloc[sp["val"]]
    prior_fn, _ = fit_ecm_prior(tr)
    use_prior = phys.ecm_prior
    fac = lambda s: PointwiseNN(phys, TrainConfig(epochs=60 if quick else 300, patience=30, seed=s), name=name)  # noqa: E731
    ens = DeepEnsemble(fac, 3 if quick else 5).fit(make_features(tr), make_targets(tr), make_features(va),
                                                    make_targets(va), prior=prior_fn(tr) if use_prior else None,
                                                    prior_v=prior_fn(va) if use_prior else None)
    if not save:
        return ens, (prior_fn if use_prior else None)
    (REPO / "models").mkdir(exist_ok=True)
    torch.save([m.model.state_dict() for m in ens.members], REPO / "models" / f"surrogate_{name}.pt")
    return ens, (prior_fn if use_prior else None)


def load_surrogate(df, phys: PhysicsConfig, name):
    """Rebuild the ensemble saved by train_surrogate (models/surrogate_<name>.pt) without
    retraining: the same deterministic split re-fits the input standardiser and ECM prior."""
    from ris.physics_informed.models import PCNN, DeepEnsemble, Standardizer, pick_device
    sp = grouped_split(df, fractions=(0.85, 0.15, 0.0), seed=0)
    tr = df.iloc[sp["train"]]
    prior_fn, _ = fit_ecm_prior(tr)
    X = make_features(tr)
    states = torch.load(REPO / "models" / f"surrogate_{name}.pt", map_location="cpu")
    tc = TrainConfig()
    dev = pick_device("cpu")
    members = []
    for sd in states:
        m = PointwiseNN(phys, tc, name=name)
        m.dev, m.sx = dev, Standardizer().fit(X)
        m.model = PCNN(X.shape[1], phys, tc.width, tc.depth).to(dev)
        m.model.load_state_dict(sd)
        members.append(m)
    ens = DeepEnsemble(None, len(members))
    ens.members, ens.name = members, f"{name} (ensemble x{len(members)}, loaded)"
    return ens, (prior_fn if phys.ecm_prior else None)


class SurrogateResponse:
    """Gamma(C, f) predicted by a surrogate ensemble for the comm element family."""

    def __init__(self, ens, prior_fn, template_row: pd.Series):
        self.ens, self.prior_fn, self.t = ens, prior_fn, template_row

    def gamma(self, C_pF, f_hz, return_std=False):
        C = np.atleast_1d(C_pF)
        f = np.atleast_1d(f_hz)
        rows = pd.DataFrame([{**self.t.to_dict(), "C_pF": c, "freq_hz": fi} for c in C for fi in f])
        X = make_features(rows)
        pr = self.prior_fn(rows) if self.prior_fn else None
        mu, sd = self.ens.predict(X, pr)
        g = (mu[:, 0] + 1j * mu[:, 1]).reshape(len(C), len(f))
        s = np.sqrt(sd[:, 0] ** 2 + sd[:, 1] ** 2).reshape(len(C), len(f))
        return (g, s) if return_std else g


# ----------------------------------------------------------------------------- E5
def e5_ringdown(df):
    rows = []
    for pol in ("y", "x"):
        refp = REPO / "data/simulation/openems/_work" / f"ref_{pol}" / "v_refl"
        if not refp.exists():
            continue
        ref = np.loadtxt(refp, comments="%")
        for p in sorted((REPO / "data/simulation/openems/runs").glob("*.json")):
            m = json.loads(p.read_text())
            if m["spec"]["polarization"] != pol:
                continue
            z = np.load(p.with_suffix(".npz"))
            sig = z["probe_refl_t"]
            n = min(len(sig), len(ref))
            if not np.allclose(sig[:n, 0], ref[:n, 0]):
                raise ValueError("time grids of device and reference differ")
            t_rd, rate = em_ringdown_time(sig[:, 0], sig[:, 1], ref[:, 1], level_db=-40)
            rows.append({"run_id": m["run_id"], "variant": m["variant"], "pol": pol, "C_pF": m["spec"]["C_pF"],
                         "R_ohm": m["spec"]["R_ohm"], "patch_mm": m["spec"]["patch_mm"], "ringdown_40dB_s": t_rd,
                         "decay_rate_np_s": rate, "fdtd_end_time_s": float(sig[-1, 0]),
                         "censored": bool(np.isnan(t_rd))})
    r = pd.DataFrame(rows)
    # censored states: report a lower bound from the exponential decay-rate fit if available
    r["ringdown_40dB_from_rate_s"] = np.log(100) / r.decay_rate_np_s
    r.to_csv(REPO / "results/tables/em_ringdown.csv", index=False)
    worst = np.nanmax(np.r_[r.ringdown_40dB_s.to_numpy(), r.ringdown_40dB_from_rate_s.to_numpy()])
    return {"n_states": len(r), "ringdown_40dB_ns_median": float(np.nanmedian(r.ringdown_40dB_s) * 1e9),
            "ringdown_40dB_ns_max": float(worst * 1e9),
            "n_censored": int(r.censored.sum()),
            "note": "max includes decay-rate-extrapolated values for censored states (conservative)"}


def e5_interp(C, f, G, mid):
    if not mid:
        return {"status": "pending: run experiments/run_midpoint_states.py"}
    sr = StateResponse(C, f, G)
    errs = []
    for c, g in mid:
        gi = sr.gamma([c], f)[0]
        errs.append({"C_pF": c, "max_abs_err": float(np.max(np.abs(gi - g))),
                     "err_at_5p8GHz": float(np.abs(gi - g)[np.argmin(np.abs(f - 5.8e9))])})
    e = pd.DataFrame(errs)
    e.to_csv(REPO / "results/tables/logC_interpolation_error.csv", index=False)
    return {"max_abs_err_band": float(e.max_abs_err.max()), "max_err_5p8GHz": float(e.err_at_5p8GHz.max()),
            "median_err_5p8GHz": float(e.err_at_5p8GHz.median())}


# ----------------------------------------------------------------------------- E6
def build_scenario(sr_true: StateResponse, geo: Geometry, cfg: LinkConfig, rx2):
    """Config A: whole aperture serves Rx1. Config B (multifunctional): the left half is
    re-steered to Rx2 (new function) while the right half keeps serving Rx1."""
    f = cfg.subcarrier_freqs
    a1, hd1 = cascaded_coefficients(geo, f)
    a2, hd2 = cascaded_coefficients(geo, f, rx=rx2)
    k0 = np.argmin(np.abs(f - cfg.fc_hz))
    CA = best_states(a1[:, k0], hd1[k0], sr_true, cfg.fc_hz)
    CB_for_rx2 = best_states(a2[:, k0], 0.0, sr_true, cfg.fc_hz)
    from ris.communication.ris_channel import element_positions
    left = element_positions(geo)[:, 0] < 0
    CB = np.where(left, CB_for_rx2, CA)
    return a1, hd1, CA, CB, left


def channel_trajectory(sr, a, hd, C_traj, f):
    """True channel per symbol: C_traj (N, n_sym)."""
    ns = C_traj.shape[1]
    H = np.empty((ns, len(f)), complex)
    # cache unique capacitance values (quantised) to keep this fast
    for s in range(ns):
        G = sr.gamma(C_traj[:, s], f)
        H[s] = ris_channel(a, hd, G)
    return H


def e6_comms(df, sr_true, sur_full, sur_mlp, quick, tau_list=(5e-6,), n_mc=None, modulation="QPSK"):
    geo = Geometry()
    cfg0 = LinkConfig(modulation=modulation, n_symbols=200 if quick else 400)
    f = cfg0.subcarrier_freqs
    rx2 = (0.9, -1.4, 1.2)
    a, hd, CA, CB, left = build_scenario(sr_true, geo, cfg0, rx2)
    t = np.arange(cfg0.n_symbols) * cfg0.symbol_time_s
    t0 = 0.25 * t[-1] + 0.37 * cfg0.symbol_time_s * cfg0.symbols_per_packet      # mid-packet
    n_mc = n_mc or (5 if quick else 30)
    hist = StateHistory(REPO / "results/logs/state_history_simulation.csv")
    hist.record("E6", 0, "A_serve_rx1", "simulation", {"C_pF": CA.round(4).tolist()})
    hist.record("E6", 1, "B_rx1_plus_rx2", "simulation", {"C_pF": CB.round(4).tolist(), "t0_s": t0})
    rows, traces = [], {}
    rng_cal = np.random.default_rng(7)
    # cascaded-coefficient knowledge for the AI receiver: 10 % amplitude, 10 deg phase error
    a_known = a * (1 + 0.1 * rng_cal.standard_normal((a.shape[0], 1))) * np.exp(
        1j * np.deg2rad(10) * rng_cal.standard_normal((a.shape[0], 1)))
    for tau in tau_list:
        for mc in range(n_mc):
            tm = TransitionModel(tau_s=tau, seed=mc)
            Ct = tm.capacitance_trajectories(CA, CB, t, t0=t0)
            H_ris = channel_trajectory(sr_true, a, hd, Ct, f)
            rng = np.random.default_rng(10_000 + mc)
            scat = scatter_component(cfg0, float(np.mean(np.abs(H_ris[0]) ** 2)), rng)
            H_dyn = H_ris + scat[None, :]
            H_fixed = np.repeat(H_dyn[:1], len(t), 0)
            H_none = np.repeat((hd + scat)[None, :], len(t), 0)
            # AI predictions of the RIS part (commanded schedule known; jitter/tau spread unknown)
            nominal = TransitionModel(tau_s=tau, tau_rel_std=0.0, onset_jitter_s=0.0)
            Cn = nominal.capacitance_trajectories(CA, CB, t, t0=t0)
            Cn_q = np.round(np.log(Cn), 3)
            preds = {}
            for tag, sur in (("pcnn", sur_full), ("mlp", sur_mlp)):
                uniq = np.unique(Cn_q)
                g_u, s_u = sur.gamma(np.exp(uniq), f, return_std=True)
                lut = {u: i for i, u in enumerate(uniq)}
                idx = np.vectorize(lut.get)(Cn_q)
                Gp = g_u[idx]                       # (N, n_sym, n_f)
                Sp = s_u[idx]
                Hp = np.einsum("nf,nsf->sf", a_known, Gp)
                Sh = np.sqrt(np.einsum("nf,nsf->sf", np.abs(a_known) ** 2, Sp ** 2))
                preds[tag] = (Hp, Sh)
            Hp, Sh = preds["pcnn"]
            # (i) temporal AI: full predicted trajectory
            H_ai = Hp
            # (ii) no temporal information: steady state A before t0, B after (step)
            step = np.where(t[:, None] < t0, Hp[:1], Hp[-1:])
            # (iii) no uncertainty gating vs gated: use the predicted change only where the
            #       predicted change exceeds 2 sigma of its uncertainty
            dH = Hp - Hp[:1]
            H_ai_gated = Hp[:1] + np.where(np.abs(dH) > 2 * Sh, dH, 0)
            H_mlp = preds["mlp"][0]
            cases = {
                "S1 no RIS": (H_none, None),
                "S2 fixed RIS (config A)": (H_fixed, None),
                "S3-5 dynamic A->B": (H_dyn, {"ai_temporal": H_ai, "ai_no_temporal": step,
                                              "ai_gated_uq": H_ai_gated, "ai_mlp_surrogate": H_mlp}),
            }
            for scen, (H, ai) in cases.items():
                cfg = dataclasses.replace(cfg0, seed=mc)
                res_list = [("", simulate_link(H, cfg))]
                if ai:
                    for tag, Hai in ai.items():
                        res_list.append((tag, simulate_link(H, cfg, H_ai=Hai)))
                for tag, res in res_list:
                    for rcv in res.ber:
                        if tag and rcv != "ai_assisted":
                            continue
                        name = f"{rcv}" if not tag else f"ai_assisted[{tag}]"
                        s = res.summary(rcv)
                        # before / during / after windows (relative to t0 and 5 tau settling)
                        evm = res.evm_rms[rcv]
                        win = {"before": t < t0, "during": (t >= t0) & (t < t0 + 5 * tau + 1e-6),
                               "after": t >= t0 + 5 * tau + 1e-6}
                        for wn, wm in win.items():
                            s[f"EVM_{wn}_percent"] = float(100 * np.sqrt(np.mean(evm[wm] ** 2))) if wm.any() else np.nan
                            s[f"SNR_{wn}_dB"] = float(np.mean(res.snr_true_db[wm])) if wm.any() else np.nan
                        rows.append({**s, "scenario": scen, "receiver": name, "tau_s": tau, "mc": mc})  # label must win over summary["receiver"]
                        if mc == 0 and tau == tau_list[0]:
                            traces[f"{scen}|{name}"] = {"t": t, "evm": evm, "snr": res.snr_true_db,
                                                        "corr": res.channel_corr}
            log.info("E6 tau=%.1fus mc=%d done", tau * 1e6, mc)
    r = pd.DataFrame(rows)
    # one file per (modulation, first tau): the tau-sensitivity call used to overwrite the
    # tau = 5 us QPSK traces with tau = 1 us ones
    np.savez_compressed(OUT / f"E6_traces_{modulation}_tau{tau_list[0] * 1e6:g}us.npz", **{k.replace("|", "__").replace(" ", "_"): np.vstack(
        [v["t"], v["evm"], v["snr"], v["corr"]]) for k, v in traces.items()}, t0=t0)
    return r, {"t0_s": t0, "CA": CA.tolist(), "CB": CB.tolist(), "n_elements": int(a.shape[0]),
               "n_left_resteered": int(left.sum()), "rx2": rx2}


def summarise_e6(r: pd.DataFrame):
    out = []
    metrics = ["BER", "PER", "throughput_Mbps", "EVM_rms_percent", "interruption_s", "mean_snr_db",
               "mean_sinr_db", "mean_capacity_bps_hz", "min_channel_corr", "EVM_before_percent",
               "EVM_during_percent", "EVM_after_percent", "SNR_before_dB", "SNR_during_dB", "SNR_after_dB"]
    for (sc, rc, tau), g in r.groupby(["scenario", "receiver", "tau_s"]):
        row = {"scenario": sc, "receiver": rc, "tau_us": tau * 1e6, "n_mc": len(g)}
        for m in metrics:
            v = g[m].dropna().to_numpy()
            if len(v):
                mean, lo, hi = bootstrap_ci(v)
                row[m] = mean
                row[m + "_ci95"] = [lo, hi]
        out.append(row)
    return out


# ----------------------------------------------------------------------------- fault detection
def fault_detection(sr_true, sur, f, n_trials, quick):
    """Uniform-state reflection of a 16x16 surface (local periodicity: specular Gamma =
    mean of element Gammas). k elements stuck at C_min or C_max. Residual test against
    the surrogate prediction with its predictive std plus measurement noise (0.01)."""
    rng = np.random.default_rng(3)
    N = 256
    sigma_meas = 0.01
    Cs = sr_true.C
    fs = f[::10]
    res = []
    g_pred, s_pred = sur.gamma(Cs, fs, return_std=True)
    g_true_states = sr_true.gamma(Cs, fs)
    for frac in (0.0, 1 / 256, 2 / 256, 4 / 256, 8 / 256, 16 / 256):
        k = int(round(frac * N))
        for tr in range(n_trials):
            i = rng.integers(len(Cs))
            stuck_C = rng.choice([Cs[0], Cs[-1]], size=k)
            g_meas = (N - k) / N * g_true_states[i] + (sr_true.gamma(stuck_C, fs).sum(0) / N if k else 0)
            g_meas = g_meas + sigma_meas / np.sqrt(2) * (rng.standard_normal(len(fs)) + 1j * rng.standard_normal(len(fs)))
            sig = np.sqrt(s_pred[i] ** 2 + sigma_meas ** 2)
            stat = float(np.mean(np.abs(g_meas - g_pred[i]) ** 2 / sig ** 2))
            res.append({"stuck_fraction": frac, "k_stuck": k, "trial": tr, "state_C": float(Cs[i]), "stat": stat})
    r = pd.DataFrame(res)
    thr = float(np.quantile(r[r.k_stuck == 0].stat, 0.99))   # 1 % false-alarm on fault-free trials
    summ = r.groupby("k_stuck").apply(lambda g: pd.Series({"detection_rate": float((g.stat > thr).mean())}),
                                      include_groups=False).reset_index()
    summ.to_csv(REPO / "results/tables/fault_detection.csv", index=False)
    return {"threshold": thr, "false_alarm_target": 0.01, "table": summ.to_dict("records"),
            "note": "threshold estimated on the same fault-free trials (optimistic); see limitations"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--saved-surrogates", action="store_true",
                    help="load models/surrogate_{PCNN,MLP}.pt instead of retraining")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(REPO / "results/logs/exp_dynamic.log"), logging.StreamHandler()])
    df = load_processed(REPO / "data/processed", "openems_v1")
    summary = {"E5_ringdown": e5_ringdown(df)}
    C, f, G, mid = family_truth(df)
    summary["E5_interpolation"] = e5_interp(C, f, G, mid)
    C_all = np.concatenate([C, [m[0] for m in mid]]) if mid else C
    G_all = np.concatenate([G, np.array([m[1] for m in mid])]) if mid else G
    sr_true = StateResponse(C_all, f, G_all)
    tm = TransitionModel()
    rd_max = summary["E5_ringdown"]["ringdown_40dB_ns_max"] * 1e-9
    summary["E5_quasi_static_check"] = {"tau_bias_s": tm.tau_s, "max_em_ringdown_s": rd_max,
                                        "ratio": tm.tau_s / rd_max}
    log.info("E5 %s", summary)
    fam = df[(df.patch_mm == 10.0) & (df.R_ohm == 2.5) & (df.polarization == "y") & (df.variant == "reflective")]
    template = fam.iloc[0][["patch_mm", "R_ohm", "L_nH", "polarization", "variant", "substrate_h_mm", "eps_r",
                            "tan_delta", "period_mm"]]
    if a.saved_surrogates:
        ens_p, prior_p = load_surrogate(df, PhysicsConfig(True, True, True), "PCNN")
        ens_m, _ = load_surrogate(df, PhysicsConfig(False, False, False), "MLP")
    else:
        ens_p, prior_p = train_surrogate(df, PhysicsConfig(True, True, True), a.quick, "PCNN")
        ens_m, _ = train_surrogate(df, PhysicsConfig(False, False, False), a.quick, "MLP")
    sur_p, sur_m = SurrogateResponse(ens_p, prior_p, template), SurrogateResponse(ens_m, None, template)
    # surrogate accuracy on the family incl. unseen mid-points (5.8 GHz)
    if mid:
        gp = sur_p.gamma([m[0] for m in mid], f)
        gm = sur_m.gamma([m[0] for m in mid], f)
        gt = np.array([m[1] for m in mid])
        summary["surrogate_on_midpoints"] = {"PCNN_mean_abs_err": float(np.mean(np.abs(gp - gt))),
                                             "MLP_mean_abs_err": float(np.mean(np.abs(gm - gt))),
                                             "logC_PCHIP_mean_abs_err": float(np.mean(np.abs(
                                                 StateResponse(C, f, G).gamma([m[0] for m in mid], f) - gt)))}
    r, scen = e6_comms(df, sr_true, sur_p, sur_m, a.quick)
    r.to_csv(OUT / "E6_runs.csv", index=False)
    summary["E6_scenario"] = scen
    summary["E6_summary"] = summarise_e6(r)
    if not a.quick:
        r2, _ = e6_comms(df, sr_true, sur_p, sur_m, a.quick, tau_list=(1e-6, 20e-6, 50e-6), n_mc=10)
        r2.to_csv(OUT / "E6_tau_sensitivity_runs.csv", index=False)
        summary["E6_tau_sensitivity"] = summarise_e6(r2)
        r3, _ = e6_comms(df, sr_true, sur_p, sur_m, a.quick, n_mc=10, modulation="16QAM")
        summary["E6_16QAM"] = summarise_e6(r3)
    summary["E_fault_detection"] = fault_detection(sr_true, sur_p, f, 50 if a.quick else 400, a.quick)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    log.info("done")


if __name__ == "__main__":
    main()
