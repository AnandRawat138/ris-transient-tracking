"""E6d: analytical error decomposition of the transition receivers, checked against the link
simulation.

Model. On a data subcarrier the equalised symbol is x H/H_hat + noise/H_hat, so the error
vector of a receiver splits into a static part and a deterministic transition part

    D_r^2(t) = mean_k |H_k(t) / H_hat_k(t) - 1|^2 ,   H_hat = noise-free estimate of receiver r,

    EVM_r,during^2  ~=  c_r + n_r <1/P>_during + <D_r^2>_during ,               (*)

where 1/P = mean_k 1/|H_k|^2 and the static error c_r + n_r / P (constant part: IQ imbalance,
phase noise; noise part, which grows as the channel gain falls) is fitted per run from the
static windows before and after the transition.

Each receiver removes a different part of the channel change dH(t) = H(t) - H(t_p) since the
packet pilot t_p:
    conventional        nothing                        -> residual dH
    pilot tones         the part linear in frequency   -> (I - P) dH         (P: linear LS fit at the 4 tones)
    schedule + LUT      the predicted change dH_hat    -> dH - dH_hat
    hybrid              both                           -> (I - P)(dH - dH_hat)
(all relative to H(t_p); the common phase error is removed as in the receivers).
For the first-order transition and a linear response the conventional residual is closed form:
    |dH(t)| ~= rho |H| (e^{-(t_p-t0)^+/tau} - e^{-(t-t0)/tau}),  rho = |H_B - H_A| / |H_A|.

Outputs: results/metrics/error_model/summary.json, results/tables/error_model.md
Usage: python experiments/exp_error_model.py [--n-mc 20] [--taus 1 5 20 50]
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "experiments"))

from exp_dynamic_comms import build_scenario, channel_trajectory, family_truth  # noqa: E402
from exp_receiver_baselines import predicted_ris_channel  # noqa: E402
from ris.characterization.transient import TransitionModel  # noqa: E402
from ris.communication.link import LinkConfig, scatter_component, simulate_link  # noqa: E402
from ris.communication.ris_channel import Geometry, StateResponse  # noqa: E402
from ris.dataset.build import load_processed  # noqa: E402

OUT = REPO / "results" / "metrics" / "error_model"
log = logging.getLogger("errmodel")
RX = ("conventional", "pilot_interp", "lut_temporal", "lut_temporal+pilot")


def linfit(r, k_p, nsc):
    k = np.arange(nsc)
    return np.polyval(np.polyfit(k_p, r.real, 1), k) + 1j * np.polyval(np.polyfit(k_p, r.imag, 1), k)


def distortion(H, Hp, cfg):
    """Noise-free D_r^2 per symbol for each receiver (pilot symbols interpolated)."""
    ns, nsc = H.shape
    dm = cfg.data_mask
    pm = ~dm
    k_p = np.flatnonzero(pm)
    sp = cfg.symbols_per_packet
    D = {r: np.full(ns, np.nan) for r in RX}
    for s in range(ns):
        p = s - s % sp
        if s == p:
            continue
        for r in RX:
            # schedule-aware: the predicted change is aligned to the pilot estimate as in the receiver
            rot = np.exp(1j * np.angle(np.sum(H[p] * np.conj(Hp[p]))))
            base = H[p] if r in ("conventional", "pilot_interp") else H[p] + rot * (Hp[s] - Hp[p])
            Hh = base * linfit(H[s][pm] / base[pm], k_p, nsc) if r.endswith("pilot") or r == "pilot_interp" else base
            Hh = Hh * np.exp(1j * np.angle(np.sum(H[s][pm] * np.conj(Hh[pm]))))
            D[r][s] = np.mean(np.abs(H[s][dm] / Hh[dm] - 1) ** 2)
    for r in RX:
        m = np.isnan(D[r])
        D[r][m] = np.interp(np.flatnonzero(m), np.flatnonzero(~m), D[r][~m])
    return D


def change_budget(HA, HB, HpA, HpB, cfg):
    """Relative size of the full A->B change left to each receiver (data subcarriers)."""
    dm = cfg.data_mask
    k_p = np.flatnonzero(~dm)
    nsc = HA.size
    dH = (HB - HA) / HA
    rot = np.exp(1j * np.angle(np.sum(HA * np.conj(HpA))))
    dHl = (HB - HA - rot * (HpB - HpA)) / HA

    def proj_res(v):
        return v - linfit(v[~dm], k_p, nsc)
    nrm = lambda v: float(np.sqrt(np.mean(np.abs(v[dm]) ** 2)))   # noqa: E731
    return {"conventional": nrm(dH), "pilot_interp": nrm(proj_res(dH)),
            "lut_temporal": nrm(dHl), "lut_temporal+pilot": nrm(proj_res(dHl))}


def run(a):
    df = load_processed(REPO / "data/processed", "openems_v1")
    C, f_data, G, mid = family_truth(df)
    C_all = np.concatenate([C, [m[0] for m in mid]]) if mid else C
    G_all = np.concatenate([G, np.array([m[1] for m in mid])]) if mid else G
    sr_true, sr_lut = StateResponse(C_all, f_data, G_all), StateResponse(C, f_data, G)
    geo = Geometry()
    cfg0 = LinkConfig(n_symbols=400, modulation=a.modulation)
    f = cfg0.subcarrier_freqs
    acoef, hd, CA, CB, _ = build_scenario(sr_true, geo, cfg0, (0.9, -1.4, 1.2))
    t = np.arange(cfg0.n_symbols) * cfg0.symbol_time_s
    t0 = 0.25 * t[-1] + 0.37 * cfg0.symbol_time_s * cfg0.symbols_per_packet
    rng_cal = np.random.default_rng(7)
    a_known = acoef * (1 + 0.1 * rng_cal.standard_normal((acoef.shape[0], 1))) * np.exp(
        1j * np.deg2rad(10) * rng_cal.standard_normal((acoef.shape[0], 1)))
    trk = {"pilot_interp": {"kind": "pilot_interp", "deg": 1},
           "lut_temporal+pilot": {"kind": "pilot_interp", "deg": 1, "side": "lut_temporal"}}
    rows, budget = [], None
    for tau in a.taus:
        tau_s = tau * 1e-6
        Cn = TransitionModel(tau_s=tau_s, tau_rel_std=0.0, onset_jitter_s=0.0).capacitance_trajectories(CA, CB, t, t0=t0)
        Hp = predicted_ris_channel(sr_lut.gamma, a_known, Cn, f)
        before = t < t0
        during = (t >= t0) & (t < t0 + 5 * tau_s + 1e-6)
        for mc in range(a.n_mc):
            tic = time.time()
            Ct = TransitionModel(tau_s=tau_s, seed=mc).capacitance_trajectories(CA, CB, t, t0=t0)
            H_ris = channel_trajectory(sr_true, acoef, hd, Ct, f)
            scat = scatter_component(cfg0, float(np.mean(np.abs(H_ris[0]) ** 2)), np.random.default_rng(10_000 + mc))
            H = H_ris + scat[None, :]
            if budget is None:
                budget = change_budget(H[0], H[-1], Hp[0], Hp[-1], cfg0)
            res = simulate_link(H, dataclasses.replace(cfg0, seed=mc), side_info={"lut_temporal": Hp}, trackers=trk)
            D = distortion(H, Hp, cfg0)
            # the static (noise) part scales with 1/|H|^2: SNR drops while elements pass through
            # intermediate states
            inv = np.mean(1 / np.abs(H[:, cfg0.data_mask]) ** 2, axis=1)     # per-subcarrier noise gain
            after = t >= t0 + 5 * tau_s + 1e-6
            Ib, Id, Ia = (float(np.mean(inv[w])) for w in (before, during, after))
            # closed-form (linearised) conventional residual for this run
            sp = cfg0.symbols_per_packet
            tp = t[(np.arange(len(t)) // sp) * sp]
            g = lambda x: np.exp(-np.clip(x - t0, 0, None) / tau_s)   # noqa: E731
            rho = budget["conventional"]
            Dlin = (rho * (g(tp) - g(t))) ** 2
            for r in RX:
                evm = res.evm_rms[r]
                rows.append({"tau_us": tau, "mc": mc, "receiver": r,
                             "evm_static": float(np.sqrt(np.mean(evm[before] ** 2))),
                             "evm_after": float(np.sqrt(np.mean(evm[after] ** 2))),
                             "Ib": Ib, "Id": Id, "Ia": Ia,
                             "evm_during_sim": float(np.sqrt(np.mean(evm[during] ** 2))),
                             "D_during": float(np.sqrt(np.mean(D[r][during]))),
                             "D_lin_during": float(np.sqrt(np.mean(Dlin[during]))) if r == "conventional" else None})
            log.info("tau=%g mc=%d %.1fs", tau, mc, time.time() - tic)
    return rows, budget


def summarise(rows, budget, a):
    import pandas as pd
    d = pd.DataFrame(rows)
    # static error = c + n / P: a constant part (IQ imbalance, phase noise) and a noise part,
    # fitted per run from the two static windows (before and after the transition)
    n = ((d.evm_after ** 2 - d.evm_static ** 2) / (d.Ia - d.Ib)).clip(lower=0)
    c = (d.evm_static ** 2 - n * d.Ib).clip(lower=0)
    d["floor_during"] = np.sqrt(c + n * d.Id)
    d["noise_share"] = n * d.Ib / d.evm_static ** 2
    d["evm_during_pred"] = np.sqrt(d.floor_during ** 2 + d.D_during ** 2)
    out = []
    for (tau, r), g in d.groupby(["tau_us", "receiver"], sort=False):
        o = {"tau_us": tau, "receiver": r, "n_mc": int(len(g)),
             "power_loss_db": 10 * float(np.log10(np.mean(g.Id / g.Ib))),
             "noise_share_before": float(np.mean(g.noise_share)),
             "floor_during_pct": 100 * float(np.sqrt(np.mean(g.floor_during ** 2))),
             "evm_static_pct": 100 * float(np.sqrt(np.mean(g.evm_static ** 2))),
             "D_pct": 100 * float(np.sqrt(np.mean(g.D_during ** 2))),
             "evm_pred_pct": 100 * float(np.sqrt(np.mean(g.evm_during_pred ** 2))),
             "evm_sim_pct": 100 * float(np.sqrt(np.mean(g.evm_during_sim ** 2)))}
        if r == "conventional":
            o["D_lin_pct"] = 100 * float(np.sqrt(np.mean(g.D_lin_during ** 2)))
        o["rel_err_pct"] = 100 * (o["evm_pred_pct"] - o["evm_sim_pct"]) / o["evm_sim_pct"]
        out.append(o)
    rel = np.array([o["rel_err_pct"] for o in out])
    run_rel = 100 * (d.evm_during_pred - d.evm_during_sim) / d.evm_during_sim
    s = {"modulation": a.modulation, "taus_us": a.taus, "n_mc": a.n_mc, "budget_pct": {k: 100 * v for k, v in budget.items()},
         "summary": out, "max_abs_rel_err_pct": float(np.max(np.abs(rel))), "mean_abs_rel_err_pct": float(np.mean(np.abs(rel))),
         "run_level_r": float(np.corrcoef(d.evm_during_pred, d.evm_during_sim)[0, 1]),
         "run_level_max_abs_rel_err_pct": float(np.max(np.abs(run_rel)))}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(s, indent=1))
    d.to_csv(OUT / "runs.csv", index=False)
    L = [f"# E6d error decomposition ({a.modulation}, {a.n_mc} runs per tau)", "",
         "Change left to each receiver (A->B, % of |H|): " + ", ".join(f"{k} {100*v:.1f}" for k, v in budget.items()), "",
         "| tau (us) | receiver | static EVM % (before) | D % | predicted % | simulated % | rel. err % |", "|---|---|---|---|---|---|---|"]
    for o in out:
        L.append(f"| {o['tau_us']:g} | {o['receiver']} | {o['evm_static_pct']:.2f} | {o['D_pct']:.2f} | "
                 f"{o['evm_pred_pct']:.2f} | {o['evm_sim_pct']:.2f} | {o['rel_err_pct']:+.1f} |")
    (REPO / "results/tables/error_model.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print("max |rel err| %.1f%%, run-level r = %.4f" % (s["max_abs_rel_err_pct"], s["run_level_r"]))


def ablation(a):
    """One run at tau = 1 us with all impairments off, then each one on alone: the noise-free
    model must equal the simulation when nothing else is present."""
    df = load_processed(REPO / "data/processed", "openems_v1")
    C, f_data, G, mid = family_truth(df)
    sr_true = StateResponse(np.concatenate([C, [m[0] for m in mid]]), f_data,
                            np.concatenate([G, np.array([m[1] for m in mid])]))
    sr_lut = StateResponse(C, f_data, G)
    off = dict(tx_power_dbm=70.0, inr_db=-100.0, phase_noise_linewidth_hz=0.0, iq_amp_imbalance_db=0.0,
               iq_phase_imbalance_deg=0.0)
    groups = {"none": (), "noise": ("tx_power_dbm", "inr_db"), "phase_noise": ("phase_noise_linewidth_hz",),
              "iq_imbalance": ("iq_amp_imbalance_db", "iq_phase_imbalance_deg")}
    trk = {"pilot_interp": {"kind": "pilot_interp", "deg": 1},
           "lut_temporal+pilot": {"kind": "pilot_interp", "deg": 1, "side": "lut_temporal"}}
    out = {}
    for name, keys in groups.items():
        kw = {k: v for k, v in off.items() if k not in keys}
        cfg = LinkConfig(n_symbols=400, modulation=a.modulation, seed=0, **kw)
        f = cfg.subcarrier_freqs
        acoef, hd, CA, CB, _ = build_scenario(sr_true, Geometry(), cfg, (0.9, -1.4, 1.2))
        t = np.arange(cfg.n_symbols) * cfg.symbol_time_s
        t0 = 0.25 * t[-1] + 0.37 * cfg.symbol_time_s * cfg.symbols_per_packet
        rc = np.random.default_rng(7)
        ak = acoef * (1 + 0.1 * rc.standard_normal((acoef.shape[0], 1))) * np.exp(
            1j * np.deg2rad(10) * rc.standard_normal((acoef.shape[0], 1)))
        tau = 1e-6
        Hp = predicted_ris_channel(sr_lut.gamma, ak, TransitionModel(tau_s=tau, tau_rel_std=0.0, onset_jitter_s=0.0)
                                   .capacitance_trajectories(CA, CB, t, t0=t0), f)
        Ct = TransitionModel(tau_s=tau, seed=0).capacitance_trajectories(CA, CB, t, t0=t0)
        H = channel_trajectory(sr_true, acoef, hd, Ct, f)
        H = H + scatter_component(cfg, float(np.mean(np.abs(H[0]) ** 2)), np.random.default_rng(10_000))[None, :]
        res = simulate_link(H, cfg, side_info={"lut_temporal": Hp}, trackers=trk)
        D = distortion(H, Hp, cfg)
        during = (t >= t0) & (t < t0 + 5 * tau + 1e-6)
        out[name] = {r: {"sim_pct": 100 * float(np.sqrt(np.mean(res.evm_rms[r][during] ** 2))),
                         "model_pct": 100 * float(np.sqrt(np.mean(D[r][during])))} for r in RX}
        log.info("%s %s", name, out[name])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "impairment_ablation.json").write_text(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-mc", type=int, default=20)
    ap.add_argument("--taus", type=float, nargs="+", default=[1.0, 5.0, 20.0, 50.0])
    ap.add_argument("--modulation", default="16QAM")
    ap.add_argument("--ablation", action="store_true", help="impairment ablation at tau = 1 us only")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if a.ablation:
        ablation(a)
        return
    rows, budget = run(a)
    summarise(rows, budget, a)


if __name__ == "__main__":
    main()
