"""E6b: is the during-reconfiguration gain due to the *learned surrogate* or to knowing the
transition? Non-AI receiver baselines on the E6 dynamic scenario (A->B, same channel model,
same seeds and same cascaded-coefficient error as E6).

Receivers (all see identical received samples, so per-packet outcomes are paired):
  genie, conventional          as in E6
  -- side information: commanded transition schedule known, Gamma(C) from ...
  ai_temporal / ai_step        ... the PCNN surrogate ensemble (E6 "AI-assisted")
  lut_temporal / lut_step      ... a plain lookup table: PCHIP in log C over the 16 sweep
                                   states (no learning; same data the surrogate saw)
  -- no side information (conventional adaptive tracking)
  pilot_interp                 per-symbol gain ratio at the 4 in-band pilot tones, linear fit
                               across subcarriers
  rls_l{lam}                   per-subcarrier decision-directed RLS, forgetting factor lam
  kalman_q{q}                  per-subcarrier constant-velocity Kalman (drift prediction)
  -- hybrids
  lut_temporal+pilot, ai_temporal+pilot
                               schedule-based prediction corrected by the pilot-tone ratio

Statistics: EVM per run with bootstrap CI over runs; packet errors pooled over runs with
Wilson CIs, separately for packets that overlap the transition window [t0, t0+5 tau];
exact McNemar tests on paired packets.
Tracker hyper-parameters are swept and *all* are reported; picking the best one on these
runs favours the baselines (conservative for the AI claim).

Outputs: results/metrics/receiver_baselines/{runs.csv, packets.csv.gz, summary.json} and
results/tables/receiver_baselines.md. Does not modify the E6 results used in the paper.
Usage: python experiments/exp_receiver_baselines.py [--quick] [--n-mc 100] [--taus 5 1 20 50]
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
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "experiments"))

from exp_dynamic_comms import (SurrogateResponse, build_scenario, channel_trajectory, family_truth,  # noqa: E402
                               load_surrogate, train_surrogate)
from ris.characterization.transient import TransitionModel  # noqa: E402
from ris.communication.link import LinkConfig, scatter_component, simulate_link  # noqa: E402
from ris.communication.ris_channel import Geometry, StateResponse  # noqa: E402
from ris.dataset.build import load_processed  # noqa: E402
from ris.machine_learning.metrics import bootstrap_ci  # noqa: E402
from ris.physics_informed.models import PhysicsConfig  # noqa: E402

OUT = REPO / "results" / "metrics" / "receiver_baselines"
log = logging.getLogger("rxb")

RLS_LAMBDAS = (0.3, 0.5, 0.7, 0.9)
KALMAN_QS = (1e-4, 1e-3, 1e-2, 1e-1)


def trackers():
    t = {"pilot_interp": {"kind": "pilot_interp", "deg": 1}}
    for lam in RLS_LAMBDAS:
        t[f"rls_l{lam:g}"] = {"kind": "rls", "lam": lam}
    for q in KALMAN_QS:
        t[f"kalman_q{q:g}"] = {"kind": "kalman", "q": q}
    t["lut_temporal+pilot"] = {"kind": "pilot_interp", "deg": 1, "side": "lut_temporal"}
    t["ai_temporal+pilot"] = {"kind": "pilot_interp", "deg": 1, "side": "ai_temporal"}
    return t


def predicted_ris_channel(gamma_fn, a_known, Cn, f):
    """Sum_n a_n Gamma(C_n(t)) for a nominal trajectory Cn (N, n_sym), using unique log C."""
    Cq = np.round(np.log(Cn), 3)
    uniq = np.unique(Cq)
    g_u = gamma_fn(np.exp(uniq), f)
    idx = np.searchsorted(uniq, Cq)
    return np.einsum("nf,nsf->sf", a_known, g_u[idx])


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(c - h), float(c + h)


def mcnemar(a, b):
    """Exact McNemar on paired booleans (error under receiver a / b)."""
    n01 = int(np.sum(~a & b))     # a correct, b wrong
    n10 = int(np.sum(a & ~b))
    n = n01 + n10
    p = float(stats.binomtest(n10, n, 0.5).pvalue) if n else 1.0
    return {"a_only_errors": n10, "b_only_errors": n01, "p_exact": p}


def run(a):
    df = load_processed(REPO / "data/processed", "openems_v1")
    C, f_data, G, mid = family_truth(df)
    C_all = np.concatenate([C, [m[0] for m in mid]]) if mid else C
    G_all = np.concatenate([G, np.array([m[1] for m in mid])]) if mid else G
    sr_true = StateResponse(C_all, f_data, G_all)          # truth: 16 sweep + 15 mid-point states
    sr_lut = StateResponse(C, f_data, G)                    # receiver LUT: 16 sweep states only
    fam = df[(df.patch_mm == 10.0) & (df.R_ohm == 2.5) & (df.polarization == "y") & (df.variant == "reflective")]
    template = fam.iloc[0][["patch_mm", "R_ohm", "L_nH", "polarization", "variant", "substrate_h_mm", "eps_r",
                            "tan_delta", "period_mm"]]
    t_tr = time.time()
    if a.surrogate == "saved":     # the E6 surrogate (models/surrogate_PCNN.pt), no retraining
        ens, prior = load_surrogate(df, PhysicsConfig(True, True, True), "PCNN")
    else:
        ens, prior = train_surrogate(df, PhysicsConfig(True, True, True), a.quick, "PCNN", save=False)
    sur = SurrogateResponse(ens, prior, template)
    log.info("PCNN surrogate (%s) ready in %.0f s", a.surrogate, time.time() - t_tr)

    geo = Geometry()
    cfg0 = LinkConfig(n_symbols=200 if a.quick else 400)
    f = cfg0.subcarrier_freqs
    rx2 = (0.9, -1.4, 1.2)
    acoef, hd, CA, CB, left = build_scenario(sr_true, geo, cfg0, rx2)
    on_mid = int((~np.isin(np.round(np.r_[CA, CB], 6), np.round(C, 6))).sum())
    t = np.arange(cfg0.n_symbols) * cfg0.symbol_time_s
    t0 = 0.25 * t[-1] + 0.37 * cfg0.symbol_time_s * cfg0.symbols_per_packet     # as in E6
    rng_cal = np.random.default_rng(7)                                           # as in E6
    a_known = acoef * (1 + 0.1 * rng_cal.standard_normal((acoef.shape[0], 1))) * np.exp(
        1j * np.deg2rad(10) * rng_cal.standard_normal((acoef.shape[0], 1)))
    trk = trackers()
    sp = cfg0.symbols_per_packet
    pkt_start = t[::sp]
    pkt_end = pkt_start + sp * cfg0.symbol_time_s

    run_rows, pkt_rows, traces = [], [], {}
    for tau in a.taus:
        tau_s = tau * 1e-6
        nominal = TransitionModel(tau_s=tau_s, tau_rel_std=0.0, onset_jitter_s=0.0)
        Cn = nominal.capacitance_trajectories(CA, CB, t, t0=t0)
        Hp_ai = predicted_ris_channel(sur.gamma, a_known, Cn, f)
        Hp_lut = predicted_ris_channel(sr_lut.gamma, a_known, Cn, f)
        side = {"ai_temporal": Hp_ai, "ai_step": np.where(t[:, None] < t0, Hp_ai[:1], Hp_ai[-1:]),
                "lut_temporal": Hp_lut, "lut_step": np.where(t[:, None] < t0, Hp_lut[:1], Hp_lut[-1:])}
        in_trans = (pkt_end > t0) & (pkt_start < t0 + 5 * tau_s)
        win = {"before": t < t0, "during": (t >= t0) & (t < t0 + 5 * tau_s + 1e-6),
               "after": t >= t0 + 5 * tau_s + 1e-6}
        n_mc = a.n_mc_tau if tau != a.taus[0] else a.n_mc
        for mc in range(n_mc):
            tic = time.time()
            tm = TransitionModel(tau_s=tau_s, seed=mc)
            Ct = tm.capacitance_trajectories(CA, CB, t, t0=t0)
            H_ris = channel_trajectory(sr_true, acoef, hd, Ct, f)
            rng = np.random.default_rng(10_000 + mc)
            scat = scatter_component(cfg0, float(np.mean(np.abs(H_ris[0]) ** 2)), rng)
            H = H_ris + scat[None, :]
            for mod in a.modulations:
                cfg = dataclasses.replace(cfg0, modulation=mod, seed=mc)
                res = simulate_link(H, cfg, side_info=side, trackers=trk)
                if mc == 0 and tau == a.taus[0]:
                    for rcv, evm in res.evm_rms.items():
                        traces[f"{mod}__{rcv}"] = evm
                    traces["t_s"], traces["t0_s"] = t, t0
                for rcv in res.evm_rms:
                    evm = res.evm_rms[rcv]
                    row = {"tau_us": tau, "modulation": mod, "mc": mc, "receiver": rcv,
                           "EVM_rms_percent": float(100 * np.sqrt(np.mean(evm ** 2))),
                           "BER": float(np.mean(res.ber[rcv])), "PER": float(np.mean(res.packet_error[rcv]))}
                    for wn, wm in win.items():
                        row[f"EVM_{wn}_percent"] = float(100 * np.sqrt(np.mean(evm[wm] ** 2)))
                    run_rows.append(row)
                    pe = res.packet_error[rcv]
                    for k in range(len(pe)):
                        pkt_rows.append((tau, mod, mc, rcv, k, bool(in_trans[k]), bool(pe[k])))
            log.info("tau=%gus mc=%d %.1fs", tau, mc, time.time() - tic)
    runs = pd.DataFrame(run_rows)
    pkts = pd.DataFrame(pkt_rows, columns=["tau_us", "modulation", "mc", "receiver", "packet", "in_transition", "error"])
    meta = {"t0_s": t0, "n_elements": int(acoef.shape[0]), "n_left_resteered": int(left.sum()),
            "elements_on_midpoint_states_A_plus_B": on_mid,
            "note_midpoints": "best_states() selects from sr_true (16 sweep + 15 mid-point states); "
                              "receivers (surrogate and LUT) only saw the 16 sweep states",
            "n_packets_per_run": int(len(pkt_start)), "n_transition_packets_per_run": {
                str(tau): int(((pkt_end > t0) & (pkt_start < t0 + 5 * tau * 1e-6)).sum()) for tau in a.taus}}
    return runs, pkts, meta, traces


def summarise(runs, pkts):
    out = []
    for (tau, mod, rcv), g in runs.groupby(["tau_us", "modulation", "receiver"]):
        row = {"tau_us": tau, "modulation": mod, "receiver": rcv, "n_mc": int(g.mc.nunique())}
        for m in ("EVM_during_percent", "EVM_before_percent", "EVM_after_percent", "EVM_rms_percent", "BER"):
            mean, lo, hi = bootstrap_ci(g[m].to_numpy())
            row[m], row[m + "_ci95"] = mean, [lo, hi]
        p = pkts[(pkts.tau_us == tau) & (pkts.modulation == mod) & (pkts.receiver == rcv)]
        for lab, sel in (("all", np.ones(len(p), bool)), ("trans", p.in_transition.to_numpy())):
            k, n = int(p.error.to_numpy()[sel].sum()), int(sel.sum())
            row[f"pkt_err_{lab}"], row[f"pkt_n_{lab}"] = k, n
            row[f"PER_{lab}"] = k / n if n else np.nan
            row[f"PER_{lab}_ci95"] = list(wilson(k, n))
        out.append(row)
    s = pd.DataFrame(out)
    tests = []
    pairs = [("ai_temporal", "conventional"), ("lut_temporal", "conventional"), ("ai_temporal", "lut_temporal"),
             ("lut_temporal+pilot", "ai_temporal"), ("pilot_interp", "conventional"),
             ("pilot_interp", "ai_temporal"), ("lut_temporal+pilot", "pilot_interp")]
    for (tau, mod), p in pkts.groupby(["tau_us", "modulation"]):
        # best tracker of each family by during-transition EVM (selected on these runs)
        sm = s[(s.tau_us == tau) & (s.modulation == mod)].set_index("receiver")
        best = {fam: sm[sm.index.str.startswith(fam)].EVM_during_percent.idxmin() for fam in ("rls_", "kalman_")}
        for a_, b_ in pairs + [(best["rls_"], "conventional"), (best["kalman_"], "conventional"),
                               ("ai_temporal", best["rls_"]), ("ai_temporal", best["kalman_"])]:
            key = ["mc", "packet"]
            pa = p[p.receiver == a_].sort_values(key)
            pb = p[p.receiver == b_].sort_values(key)
            assert np.array_equal(pa[key].to_numpy(), pb[key].to_numpy())
            for lab, sel in (("all", np.ones(len(pa), bool)), ("trans", pa.in_transition.to_numpy())):
                tests.append({"tau_us": tau, "modulation": mod, "a": a_, "b": b_, "packets": lab,
                              **mcnemar(pa.error.to_numpy()[sel], pb.error.to_numpy()[sel])})
    return s, pd.DataFrame(tests)


def markdown(s, tests, meta):
    order = ["genie", "conventional", "pilot_interp"] + [f"rls_l{x:g}" for x in RLS_LAMBDAS] + \
            [f"kalman_q{x:g}" for x in KALMAN_QS] + ["lut_step", "ai_step", "lut_temporal", "ai_temporal",
                                                     "lut_temporal+pilot", "ai_temporal+pilot"]
    L = ["# E6b: receiver baselines during RIS reconfiguration (simulation)", "",
         "Generated by `experiments/exp_receiver_baselines.py`. EVM: mean over runs [95 % bootstrap CI]. "
         "PER: packet errors pooled over runs, k/n [95 % Wilson CI]; 'transition' = packets overlapping "
         "[t0, t0 + 5 tau]. Tracker hyper-parameters were swept on these same runs (favours the baselines).", "",
         f"Scenario notes: {meta['n_packets_per_run']} packets per run; transition packets per run "
         f"{meta['n_transition_packets_per_run']}; {meta['elements_on_midpoint_states_A_plus_B']} of "
         f"{2 * meta['n_elements']} element states in configurations A and B are mid-point states that "
         "neither the surrogate nor the LUT saw.", ""]
    for (tau, mod), g in s.groupby(["tau_us", "modulation"]):
        g = g.set_index("receiver")
        L += [f"## tau = {tau:g} us, {mod} ({int(g.n_mc.max())} runs)", "",
              "| Receiver | side info | EVM during (%) | EVM after (%) | PER all | PER transition |",
              "|---|---|---|---|---|---|"]
        for r in [x for x in order if x in g.index]:
            x = g.loc[r]
            si = "schedule" if ("lut" in r or "ai_" in r) else ("perfect CSI" if r == "genie" else "none")
            ci = x.EVM_during_percent_ci95
            L.append(f"| {r} | {si} | {x.EVM_during_percent:.2f} [{ci[0]:.2f}, {ci[1]:.2f}] | "
                     f"{x.EVM_after_percent:.2f} | {x.pkt_err_all}/{x.pkt_n_all} | "
                     f"{x.pkt_err_trans}/{x.pkt_n_trans} ({100 * x.PER_trans:.1f} %, "
                     f"[{100 * x.PER_trans_ci95[0]:.1f}, {100 * x.PER_trans_ci95[1]:.1f}]) |")
        tt = tests[(tests.tau_us == tau) & (tests.modulation == mod) & (tests.packets == "trans")]
        L += ["", "Paired exact McNemar on transition packets (errors only under a / only under b, p):", ""]
        for _, x in tt.iterrows():
            L.append(f"- {x.a} vs {x.b}: {x.a_only_errors} / {x.b_only_errors}, p = {x.p_exact:.3g}")
        L.append("")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--n-mc", type=int, default=100, help="runs at the first tau")
    ap.add_argument("--n-mc-tau", type=int, default=30, help="runs at the other taus")
    ap.add_argument("--taus", type=float, nargs="+", default=[5.0, 1.0, 20.0, 50.0], help="bias tau in us")
    ap.add_argument("--modulations", nargs="+", default=["QPSK", "16QAM"])
    ap.add_argument("--surrogate", choices=["train", "saved"], default="train",
                    help="train a fresh PCNN ensemble, or load the E6 one from models/")
    ap.add_argument("--traces-only", action="store_true",
                    help="one run at the first tau; write only per-symbol EVM traces (for Fig. 6)")
    ap.add_argument("--resummarise", action="store_true",
                    help="recompute statistics and tables from the saved runs/packets CSVs (no simulation)")
    a = ap.parse_args()
    if a.quick:
        a.n_mc, a.n_mc_tau, a.taus = min(a.n_mc, 3), min(a.n_mc_tau, 2), a.taus[:2]
    OUT.mkdir(parents=True, exist_ok=True)
    (REPO / "results/logs").mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(REPO / "results/logs/exp_receiver_baselines.log"),
                                  logging.StreamHandler()])
    tag = "_quick" if a.quick else ""
    if a.traces_only:
        a.n_mc, a.taus = 1, a.taus[:1]
        _, _, _, traces = run(a)
        np.savez_compressed(OUT / f"traces{tag}.npz", **traces)
        print("wrote", OUT / f"traces{tag}.npz")
        return
    if a.resummarise:
        old = json.loads((OUT / f"summary{tag}.json").read_text())
        meta, a = old["meta"], argparse.Namespace(**old["args"])
        runs, pkts = pd.read_csv(OUT / f"runs{tag}.csv"), pd.read_csv(OUT / f"packets{tag}.csv.gz")
    else:
        runs, pkts, meta, traces = run(a)
        np.savez_compressed(OUT / f"traces{tag}.npz", **traces)
    s, tests = summarise(runs, pkts)
    runs.to_csv(OUT / f"runs{tag}.csv", index=False)
    pkts.to_csv(OUT / f"packets{tag}.csv.gz", index=False)
    (OUT / f"summary{tag}.json").write_text(json.dumps(
        {"meta": meta, "args": vars(a), "summary": s.to_dict("records"), "mcnemar": tests.to_dict("records")},
        indent=2, default=float))
    md = markdown(s, tests, meta)
    (REPO / "results/tables" / f"receiver_baselines{tag}.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
