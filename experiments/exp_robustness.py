"""E6c: robustness of the E6b receiver ranking to the assumptions a reviewer flagged.

Conditions (16QAM; same OFDM link, transition and channel model as E6/E6b):
  nominal           tau = 5 us, schedule exact, no coupling, default geometry
  sched_dt{+-x}     receiver's assumed switching instant off by x us (true t0 unchanged)
  taumis_{true}     true tau differs from the 5 us the receiver assumes
  tau{x}            wider tau range (receiver knows tau): 0.2 us and 200 us
  coupling_k{x}     nearest-neighbour mutual coupling in the TRUE channel (receiver models
                    ignore it): Gamma_eff,n = Gamma_n + k e^{-j k0 p} sum_{m in N(n)} (Gamma_m - Gamma_n),
                    i.e. coupling acts only where neighbouring states differ (zero on a uniform surface)
  geo_*             alternative Tx/Rx1/Rx2 geometries and a stronger direct path

The schedule-aware model is the lookup table (LUT); E6b showed the PCNN surrogate and the LUT
are statistically indistinguishable, so the surrogate is not retrained here.

Hyper-parameters of the RLS and Kalman trackers are *selected on separate calibration runs*
(nominal condition, seeds disjoint from evaluation) and then frozen for every condition.

Outputs: results/metrics/robustness/{runs.csv, packets.csv.gz, summary.json} and
results/tables/robustness.md.
Usage: python experiments/exp_robustness.py [--quick] [--n-mc 100] [--n-cal 50]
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
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "experiments"))

from exp_dynamic_comms import build_scenario, family_truth  # noqa: E402
from exp_receiver_baselines import KALMAN_QS, RLS_LAMBDAS, mcnemar, predicted_ris_channel, wilson  # noqa: E402
from ris.characterization.transient import TransitionModel  # noqa: E402
from ris.communication.link import LinkConfig, scatter_component, simulate_link  # noqa: E402
from ris.communication.ris_channel import C0, Geometry, StateResponse, ris_channel  # noqa: E402
from ris.dataset.build import load_processed  # noqa: E402
from ris.machine_learning.metrics import bootstrap_ci  # noqa: E402

OUT = REPO / "results" / "metrics" / "robustness"
log = logging.getLogger("robust")
MOD = "16QAM"

GEOMETRIES = {
    "default": (Geometry(), (0.9, -1.4, 1.2)),
    "geo_near": (Geometry(tx=(-1.0, 0.3, 1.2), rx=(0.6, -0.5, 1.0)), (-0.8, 1.0, 1.0)),
    "geo_far": (Geometry(tx=(-2.5, -0.5, 3.0), rx=(2.0, 1.5, 3.0)), (1.5, -2.0, 2.5)),
    "geo_normal": (Geometry(tx=(-0.6, 0.0, 3.0), rx=(0.4, 0.2, 2.5)), (1.5, 0.0, 1.5)),
    "geo_direct10dB": (Geometry(direct_attenuation_db=10.0), (0.9, -1.4, 1.2)),
}


def conditions():
    c = [dict(name="nominal")]
    c += [dict(name=f"sched_dt{d:+g}us", dt_rx=d * 1e-6) for d in (-8, -2, 2, 8)]
    c += [dict(name=f"taumis_{x:g}us", tau=x * 1e-6) for x in (1, 2.5, 10, 20)]       # receiver assumes 5 us
    c += [dict(name=f"tau{x:g}us", tau=x * 1e-6, tau_rx=x * 1e-6) for x in (0.2, 200)]
    c += [dict(name=f"coupling_k{k:g}", kappa=k) for k in (0.05, 0.1, 0.2)]
    c += [dict(name=g, geo=g) for g in GEOMETRIES if g != "default"]
    base = dict(tau=5e-6, tau_rx=5e-6, dt_rx=0.0, kappa=0.0, geo="default")
    out = []
    for x in c:
        y = {**base, **x}
        if x["name"].startswith("taumis"):
            y["tau_rx"] = 5e-6
        out.append(y)
    return out


def trackers():
    t = {"pilot_interp": {"kind": "pilot_interp", "deg": 1}}
    for lam in RLS_LAMBDAS:
        t[f"rls_l{lam:g}"] = {"kind": "rls", "lam": lam}
    for q in KALMAN_QS:
        t[f"kalman_q{q:g}"] = {"kind": "kalman", "q": q}
    t["lut_temporal+pilot"] = {"kind": "pilot_interp", "deg": 1, "side": "lut_temporal"}
    return t


def coupling_operator(geo: Geometry, f, kappa):
    """Return function G (N, F) -> G_eff for 4-neighbour coupling on the nx x ny grid."""
    if kappa == 0:
        return lambda G: G
    n = geo.nx * geo.ny
    A = np.zeros((n, n))
    for i in range(geo.nx):
        for j in range(geo.ny):
            k = i * geo.ny + j                         # element_positions uses meshgrid 'ij' ordering
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ii, jj = i + di, j + dj
                if 0 <= ii < geo.nx and 0 <= jj < geo.ny:
                    A[k, ii * geo.ny + jj] = 1.0
    deg = A.sum(1)
    ph = kappa * np.exp(-1j * 2 * np.pi * np.asarray(f) * geo.period_m / C0)      # (F,)
    return lambda G: G + ph[None, :] * (A @ G - deg[:, None] * G)


def true_channel(sr, a, hd, Ct, f, couple):
    H = np.empty((Ct.shape[1], len(f)), complex)
    Cq = np.round(np.log(Ct), 4)
    uniq, inv = np.unique(Cq, return_inverse=True)
    gu = sr.gamma(np.exp(uniq), f)
    inv = inv.reshape(Ct.shape)
    for s in range(Ct.shape[1]):
        H[s] = ris_channel(a, hd, couple(gu[inv[:, s]]))
    return H


def run(a, conds, seed0, n_mc, trk):
    df = load_processed(REPO / "data/processed", "openems_v1")
    C, f_data, G, mid = family_truth(df)
    C_all = np.concatenate([C, [m[0] for m in mid]]) if mid else C
    G_all = np.concatenate([G, np.array([m[1] for m in mid])]) if mid else G
    sr_true = StateResponse(C_all, f_data, G_all)
    sr_lut = StateResponse(C, f_data, G)
    cfg0 = LinkConfig(n_symbols=200 if a.quick else 400, modulation=MOD)
    f = cfg0.subcarrier_freqs
    t = np.arange(cfg0.n_symbols) * cfg0.symbol_time_s
    t0 = 0.25 * t[-1] + 0.37 * cfg0.symbol_time_s * cfg0.symbols_per_packet
    sp = cfg0.symbols_per_packet
    pkt_start = t[::sp]
    pkt_end = pkt_start + sp * cfg0.symbol_time_s
    scen = {}
    for g, (geo, rx2) in GEOMETRIES.items():
        acoef, hd, CA, CB, left = build_scenario(sr_true, geo, cfg0, rx2)
        rng_cal = np.random.default_rng(7)
        a_known = acoef * (1 + 0.1 * rng_cal.standard_normal((acoef.shape[0], 1))) * np.exp(
            1j * np.deg2rad(10) * rng_cal.standard_normal((acoef.shape[0], 1)))
        scen[g] = (geo, acoef, hd, CA, CB, a_known, int((CA != CB).sum()))
    run_rows, pkt_rows = [], []
    for c in conds:
        geo, acoef, hd, CA, CB, a_known, n_changed = scen[c["geo"]]
        couple = coupling_operator(geo, f, c["kappa"])
        t0_rx = t0 + c["dt_rx"]
        Cn = TransitionModel(tau_s=c["tau_rx"], tau_rel_std=0.0, onset_jitter_s=0.0).capacitance_trajectories(
            CA, CB, t, t0=t0_rx)
        Hp = predicted_ris_channel(sr_lut.gamma, a_known, Cn, f)
        side = {"lut_temporal": Hp, "lut_step": np.where(t[:, None] < t0_rx, Hp[:1], Hp[-1:])}
        tau = c["tau"]
        in_trans = (pkt_end > t0) & (pkt_start < t0 + 5 * tau)
        during = (t >= t0) & (t < t0 + max(5 * tau, cfg0.symbol_time_s) + 1e-9)
        tic = time.time()
        for mc in range(n_mc):
            seed = seed0 + mc
            Ct = TransitionModel(tau_s=tau, seed=seed).capacitance_trajectories(CA, CB, t, t0=t0)
            H_ris = true_channel(sr_true, acoef, hd, Ct, f, couple)
            rng = np.random.default_rng(10_000 + seed)
            H = H_ris + scatter_component(cfg0, float(np.mean(np.abs(H_ris[0]) ** 2)), rng)[None, :]
            res = simulate_link(H, dataclasses.replace(cfg0, seed=seed), side_info=side, trackers=trk)
            for rcv, evm in res.evm_rms.items():
                run_rows.append({"condition": c["name"], "mc": mc, "receiver": rcv,
                                 "EVM_during_percent": float(100 * np.sqrt(np.mean(evm[during] ** 2))),
                                 "EVM_rms_percent": float(100 * np.sqrt(np.mean(evm ** 2)))})
                pe = res.packet_error[rcv]
                for k in range(len(pe)):
                    pkt_rows.append((c["name"], mc, rcv, k, bool(in_trans[k]), bool(pe[k])))
        log.info("%s: %d runs, %.0f s (%d elements change state)", c["name"], n_mc, time.time() - tic, n_changed)
    return (pd.DataFrame(run_rows),
            pd.DataFrame(pkt_rows, columns=["condition", "mc", "receiver", "packet", "in_transition", "error"]))


FIXED = ["genie", "conventional", "pilot_interp", "lut_step", "lut_temporal", "lut_temporal+pilot"]


def summarise(runs, pkts, sel):
    keep = FIXED + [sel["rls"], sel["kalman"]]
    rows = []
    for (cond, rcv), g in runs[runs.receiver.isin(keep)].groupby(["condition", "receiver"], sort=False):
        m, lo, hi = bootstrap_ci(g.EVM_during_percent.to_numpy())
        p = pkts[(pkts.condition == cond) & (pkts.receiver == rcv) & pkts.in_transition]
        k, n = int(p.error.sum()), len(p)
        rows.append({"condition": cond, "receiver": rcv, "n_mc": int(g.mc.nunique()), "EVM_during": m,
                     "EVM_during_ci95": [lo, hi], "pkt_err_trans": k, "pkt_n_trans": n,
                     "PER_trans": k / n if n else np.nan, "PER_trans_ci95": list(wilson(k, n))})
    s = pd.DataFrame(rows)
    tests = []
    for cond, p in pkts[pkts.in_transition].groupby("condition", sort=False):
        for a_, b_ in (("lut_temporal+pilot", "pilot_interp"), ("lut_temporal", "pilot_interp"),
                       ("pilot_interp", sel["kalman"]), ("lut_temporal+pilot", sel["kalman"])):
            pa = p[p.receiver == a_].sort_values(["mc", "packet"])
            pb = p[p.receiver == b_].sort_values(["mc", "packet"])
            tests.append({"condition": cond, "a": a_, "b": b_, **mcnemar(pa.error.to_numpy(), pb.error.to_numpy())})
    return s, pd.DataFrame(tests)


def markdown(s, tests, sel, cal):
    L = ["# E6c: robustness of the receiver comparison (16QAM, simulation)", "",
         "Generated by `experiments/exp_robustness.py`. EVM during the transition: mean over runs "
         "[95 % bootstrap CI]; transition-packet errors pooled over runs. RLS/Kalman hyper-parameters "
         f"selected on {cal} separate calibration runs (nominal condition): {sel['rls']}, {sel['kalman']}.", ""]
    for cond, g in s.groupby("condition", sort=False):
        L += [f"## {cond} ({int(g.n_mc.max())} runs)", "", "| Receiver | EVM during (%) | lost transition packets |",
              "|---|---|---|"]
        for _, x in g.iterrows():
            L.append(f"| {x.receiver} | {x.EVM_during:.2f} [{x.EVM_during_ci95[0]:.2f}, {x.EVM_during_ci95[1]:.2f}] | "
                     f"{x.pkt_err_trans}/{x.pkt_n_trans} ({100 * x.PER_trans:.1f} %) |")
        L.append("")
        for _, x in tests[tests.condition == cond].iterrows():
            L.append(f"- {x.a} vs {x.b}: {x.a_only_errors} / {x.b_only_errors}, p = {x.p_exact:.3g}")
        L.append("")
    return "\n".join(L)


def coupling_size():
    """Size of the coupling perturbation: per-element |dGamma|/|Gamma| and the relative error it
    causes in the static channels and in the A->B channel change (default geometry, nominal f)."""
    df = load_processed(REPO / "data/processed", "openems_v1")
    C, f_data, G, mid = family_truth(df)
    sr = StateResponse(np.concatenate([C, [m[0] for m in mid]]), f_data, np.concatenate([G, np.array([m[1] for m in mid])]))
    cfg = LinkConfig()
    f = cfg.subcarrier_freqs
    geo, rx2 = GEOMETRIES["default"]
    a, hd, CA, CB, _ = build_scenario(sr, geo, cfg, rx2)
    GA, GB = sr.gamma(CA, f), sr.gamma(CB, f)
    HA0, HB0 = ris_channel(a, hd, GA), ris_channel(a, hd, GB)
    out = {}
    for k in (0.05, 0.1, 0.2):
        op = coupling_operator(geo, f, k)
        HA, HB = ris_channel(a, hd, op(GA)), ris_channel(a, hd, op(GB))
        out[f"{k:g}"] = {"element_rel": float(np.mean(np.abs(op(GB) - GB)) / np.mean(np.abs(GB))),
                         "static_rel_A": float(np.linalg.norm(HA - HA0) / np.linalg.norm(HA0)),
                         "change_rel": float(np.linalg.norm((HB - HA) - (HB0 - HA0)) / np.linalg.norm(HB0 - HA0))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--n-mc", type=int, default=100)
    ap.add_argument("--n-cal", type=int, default=50)
    ap.add_argument("--resummarise", action="store_true")
    ap.add_argument("--coupling-size", action="store_true", help="only write coupling_size.json")
    a = ap.parse_args()
    if a.coupling_size:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "coupling_size.json").write_text(json.dumps(coupling_size(), indent=2))
        print((OUT / "coupling_size.json").read_text())
        return
    if a.quick:
        a.n_mc, a.n_cal = 2, 2
    OUT.mkdir(parents=True, exist_ok=True)
    (REPO / "results/logs").mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(REPO / "results/logs/exp_robustness.log"),
                                  logging.StreamHandler()])
    tag = "_quick" if a.quick else ""
    trk = trackers()
    conds = conditions()
    if a.resummarise:
        old = json.loads((OUT / f"summary{tag}.json").read_text())
        sel, cal_tab = old["selected"], old["calibration"]
        runs, pkts = pd.read_csv(OUT / f"runs{tag}.csv"), pd.read_csv(OUT / f"packets{tag}.csv.gz")
    else:
        # 1) calibration runs (seeds 50_000+), nominal condition only -> select hyper-parameters
        cal_runs, _ = run(a, conds[:1], 50_000, a.n_cal, trk)
        cal = cal_runs.groupby("receiver").EVM_during_percent.mean()
        sel = {"rls": cal[cal.index.str.startswith("rls_")].idxmin(),
               "kalman": cal[cal.index.str.startswith("kalman_")].idxmin()}
        cal_tab = cal.to_dict()
        log.info("selected on calibration runs: %s", sel)
        # 2) evaluation runs (seeds 0+), all conditions, hyper-parameters frozen
        runs, pkts = run(a, conds, 0, a.n_mc, trk)
        runs.to_csv(OUT / f"runs{tag}.csv", index=False)
        pkts.to_csv(OUT / f"packets{tag}.csv.gz", index=False)
    s, tests = summarise(runs, pkts, sel)
    (OUT / f"summary{tag}.json").write_text(json.dumps(
        {"args": vars(a), "conditions": conds, "selected": sel, "calibration": cal_tab,
         "summary": s.to_dict("records"), "mcnemar": tests.to_dict("records")}, indent=2, default=float))
    md = markdown(s, tests, sel, a.n_cal)
    (REPO / "results/tables" / f"robustness{tag}.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
