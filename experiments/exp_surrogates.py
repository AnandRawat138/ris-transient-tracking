"""Experiments 1-4, 7-11 (surrogate part) on the openEMS full-wave dataset.

E1  model comparison on identical grouped splits (5 split seeds)
E2  MLP vs physics-constrained NN (paired over the same splits)
E3  data efficiency (fractions of training states)
E4  generalisation: (a) unseen capacitances (interpolation), (b) unseen patch size 11 mm
    (extrapolation)
E7  robustness: target noise (measurement-like) and unmodelled component variability
E8  computational cost (training time, latency, memory)
E9  uncertainty quantification (ensembles, RF, GP)
E10 surrogate ablations (passivity layer / ECM prior / structural T=0 / ensemble UQ)
E11 statistics: bootstrap CIs, paired Wilcoxon tests, effect sizes (computed in
    analyze_statistics.py from the per-run JSON written here)

Every number written comes from a model trained and evaluated here.
Usage: python experiments/exp_surrogates.py [--quick] [--only E1,E3]
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from ris.dataset.build import load_processed  # noqa: E402
from ris.dataset.schema import SCIENTIFIC_SOURCES  # noqa: E402
from ris.dataset.split import assert_no_leakage, grouped_split, holdout_split  # noqa: E402
from ris.electromagnetic import analytical as an  # noqa: E402
from ris.machine_learning.baselines import GPSurrogate, LinearSurrogate, RandomForestSurrogate, XGBSurrogate  # noqa: E402
from ris.machine_learning.features import make_features, make_targets, spectra_by_state  # noqa: E402
from ris.machine_learning.metrics import calibration, regression_metrics, timed_predict  # noqa: E402
from ris.physics_informed.models import (DeepEnsemble, PhysicsConfig, PointwiseNN, SpectrumCNNSurrogate,  # noqa: E402
                                         TrainConfig, pick_device)

OUT = REPO / "results" / "metrics" / "surrogates"
log = logging.getLogger("exp")


# ----------------------------------------------------------------------------- ECM prior
def fit_ecm_prior(df_train: pd.DataFrame):
    """Fit ECM parameters per patch size on TRAINING reflective y-pol states only;
    parameters vs patch size are linearly inter/extrapolated."""
    sel = df_train[(df_train.variant == "reflective") & (df_train.polarization == "y")]
    params, info = {}, {}
    s0 = sel.iloc[0]
    for patch, d in sel.groupby("patch_mm"):
        recs = []
        for sid, ds in d.groupby("state_id"):
            ds = ds.sort_values("freq_hz").iloc[::5]
            recs.append(dict(f_hz=ds.freq_hz.to_numpy(), gamma=(ds.gamma_re + 1j * ds.gamma_im).to_numpy(),
                             C_pF=ds.C_pF.iloc[0], R_ohm=ds.R_ohm.iloc[0], L_nH=ds.L_nH.iloc[0]))
        p, rms = an.fit_ecm(recs, s0.substrate_h_mm * 1e-3, s0.eps_r, s0.tan_delta, 5.5e9)
        params[patch] = p
        info[float(patch)] = {"L_p_nH": p.L_p_nH, "C_g_pF": p.C_g_pF, "scale": p.scale, "rms_complex_err": rms,
                              "n_states": len(recs)}
    patches = np.array(sorted(params))
    arr = np.array([[params[p].L_p_nH, params[p].C_g_pF, params[p].scale] for p in patches])

    def at(patch):
        if len(patches) == 1:
            return an.ECMParams(*arr[0])
        coef = [np.polyfit(patches, arr[:, j], 1) for j in range(3)]
        v = [max(np.polyval(c, patch), 1e-3) for c in coef]
        return an.ECMParams(*v)

    def prior(df: pd.DataFrame) -> np.ndarray:
        out = np.zeros((len(df), 2))
        m = ((df.variant == "reflective") & (df.polarization == "y")).to_numpy()
        if not m.any():
            return out
        d = df[m]
        g = np.empty(len(d), complex)
        for (patch, C, R, L), idx in d.groupby(["patch_mm", "C_pF", "R_ohm", "L_nH"]).indices.items():
            r = d.iloc[idx]
            g[idx] = an.ecm_reflection(r.freq_hz.to_numpy(), C, R, L, r.substrate_h_mm.iloc[0] * 1e-3,
                                       r.eps_r.iloc[0], r.tan_delta.iloc[0], at(patch), 5.5e9)
        out[m, 0], out[m, 1] = g.real, g.imag
        return out

    return prior, info


# ----------------------------------------------------------------------------- helpers
def nn_factory(phys: PhysicsConfig, quick: bool, name=None):
    def make(seed):
        tc = TrainConfig(epochs=60 if quick else 300, patience=15 if quick else 30, seed=seed)
        return PointwiseNN(phys, tc, name=name)
    return make


PHYS_FULL = PhysicsConfig(True, True, True)
PHYS_NONE = PhysicsConfig(False, False, False)
ABLATIONS = {
    "PCNN (full)": PHYS_FULL,
    "PCNN w/o passivity layer": PhysicsConfig(False, True, True),
    "PCNN w/o ECM prior": PhysicsConfig(True, True, False),
    "PCNN w/o structural T=0": PhysicsConfig(True, False, True),
    "MLP (no physics)": PHYS_NONE,
}


def run_model(name, df, sp, prior_fn, quick, seed, ensemble=False):
    """Train one model on split sp, return (metrics dict, predictions mean/std on test)."""
    tr, va, te = (df.iloc[sp[k]] for k in ("train", "val", "test"))
    X, Y = make_features(tr), make_targets(tr)
    Xv, Yv = make_features(va), make_targets(va)
    Xt, Yt = make_features(te), make_targets(te)
    proc = psutil.Process()
    rss0 = proc.memory_info().rss
    t0 = time.perf_counter()
    sd = None
    if name in ABLATIONS:
        phys = ABLATIONS[name]
        pr, pv, pt = (prior_fn(d) if phys.ecm_prior else None for d in (tr, va, te))
        fac = nn_factory(phys, quick, name)
        m = DeepEnsemble(fac, 5).fit(X, Y, Xv, Yv, prior=pr, prior_v=pv) if ensemble else fac(seed).fit(
            X, Y, Xv, Yv, prior=pr, prior_v=pv)
        fit_t = time.perf_counter() - t0
        mu, sd = m.predict(Xt, pt)
        lat = timed_predict(lambda x: m.predict(x, pt[: len(x)] if pt is not None else None), Xt)
    elif name == "1-D CNN":
        Xs, Ys, _ = spectra_by_state(tr)
        Xsv, Ysv, _ = spectra_by_state(va)
        Xst, Yst, _ = spectra_by_state(te)
        m = SpectrumCNNSurrogate(TrainConfig(batch=16, lr=1e-3, epochs=200 if quick else 1500,
                                             patience=40 if quick else 150, seed=seed)).fit(Xs, Ys, Xsv, Ysv)
        fit_t = time.perf_counter() - t0
        mu = m.predict_states(Xst).reshape(-1, 4)
        Yt = Yst.reshape(-1, 4)
        lat = timed_predict(lambda x: m.predict_states(Xst), Xst.reshape(-1, Xst.shape[-1]))
    else:
        m = {"Linear regression": lambda: LinearSurrogate(), "Random forest": lambda: RandomForestSurrogate(seed),
             "XGBoost": lambda: XGBSurrogate(seed), "Gaussian process": lambda: GPSurrogate(seed)}[name]()
        m.fit(X, Y)
        fit_t = time.perf_counter() - t0
        mu, sd = m.predict(Xt)
        lat = timed_predict(lambda x: m.predict(x), Xt)
    met = regression_metrics(Yt, mu)
    met.update({"train_time_s": fit_t, "rss_delta_MB": (proc.memory_info().rss - rss0) / 1e6, **lat,
                "n_train_states": int(tr.state_id.nunique()), "n_test_states": int(te.state_id.nunique()),
                "n_train_rows": int(len(tr))})
    if sd is not None:
        floor = float(df["uncertainty_abs"].iloc[0]) / np.sqrt(2)
        met["uq_raw"] = calibration(Yt, mu, sd)
        met["uq_with_method_floor"] = calibration(Yt, mu, np.sqrt(sd ** 2 + floor ** 2))
    if name == "Gaussian process":
        met["gp_train_subset"] = m.n_used
    return met, (Yt, mu, sd, te)


def save(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(obj, indent=2, default=float))


# ----------------------------------------------------------------------------- experiments
def e1_e2_e10(df, quick, seeds):
    models = ["Linear regression", "Random forest", "XGBoost", "Gaussian process", "1-D CNN"] + list(ABLATIONS)
    res = []
    for s in seeds:
        sp = grouped_split(df, seed=s)
        assert_no_leakage(df, sp)
        prior_fn, ecm_info = fit_ecm_prior(df.iloc[sp["train"]])
        for name in models:
            met, (Yt, mu, sd, te) = run_model(name, df, sp, prior_fn, quick, seed=s)
            met.update({"model": name, "split_seed": s})
            res.append(met)
            log.info("E1 seed=%d %-26s RMSE=%.4f phaseMAE=%.2fdeg R2=%.4f t=%.1fs", s, name, met["RMSE"],
                     met["circ_phase_MAE_deg"], met["R2_gamma"], met["train_time_s"])
            if s == seeds[0]:
                np.savez_compressed(OUT / f"pred_seed{s}_{name.replace(' ', '_').replace('/', '')}.npz", Y=Yt, mu=mu,
                                    sd=sd if sd is not None else np.array([]),
                                    f=te.freq_hz.to_numpy() if name != "1-D CNN" else np.array([]),
                                    state=te.state_id.to_numpy() if name != "1-D CNN" else np.array([]))
        save("E1_model_comparison", {"runs": res, "ecm_fit_seed_last": ecm_info})
    return res


def e9_uq(df, quick):
    sp = grouped_split(df, seed=0)
    prior_fn, _ = fit_ecm_prior(df.iloc[sp["train"]])
    out = []
    for name in ("PCNN (full)", "MLP (no physics)"):
        met, (Yt, mu, sd, te) = run_model(name, df, sp, prior_fn, quick, seed=0, ensemble=True)
        met["model"] = name + " ensemble x5"
        out.append(met)
        np.savez_compressed(OUT / f"uq_{name.split()[0]}.npz", Y=Yt, mu=mu, sd=sd)
        log.info("E9 %s cov95=%.3f", name, met["uq_with_method_floor"]["coverage"]["0.95"])
    for name in ("Random forest", "Gaussian process"):
        met, (Yt, mu, sd, te) = run_model(name, df, sp, prior_fn, quick, seed=0)
        met["model"] = name
        out.append(met)
        np.savez_compressed(OUT / f"uq_{name.split()[0]}.npz", Y=Yt, mu=mu, sd=sd)
    save("E9_uncertainty", out)


def e3_data_efficiency(df, quick, seeds):
    fr = [0.1, 0.2, 0.35, 0.5, 0.75, 1.0]
    res = []
    for s in seeds:
        sp = grouped_split(df, seed=s)
        tr_states = df.iloc[sp["train"]].state_id.unique()
        rng = np.random.default_rng(100 + s)
        order = rng.permutation(tr_states)
        for f in fr:
            keep = set(order[: max(4, int(round(f * len(order))))])
            sub = dict(sp)
            sub["train"] = np.array([i for i in sp["train"] if df.state_id.iat[i] in keep])
            prior_fn, _ = fit_ecm_prior(df.iloc[sub["train"]])
            for name in ("Random forest", "MLP (no physics)", "PCNN (full)"):
                met, _ = run_model(name, df, sub, prior_fn, quick, seed=s)
                met.update({"model": name, "fraction": f, "split_seed": s})
                res.append(met)
                log.info("E3 seed=%d f=%.2f %-18s RMSE=%.4f", s, f, name, met["RMSE"])
        save("E3_data_efficiency", res)


def e4_generalisation(df, quick, seeds):
    res = []
    states = df.groupby("state_id").first()
    cvals = np.sort(states.C_pF.unique())
    tasks = {
        # every second interior capacitance value is held out -> interpolation in C
        "unseen_capacitance": df.C_pF.isin(cvals[1:-1:2]).to_numpy(),
        # largest patch held out -> geometric extrapolation
        "unseen_patch_11mm": (df.patch_mm == 11.0).to_numpy(),
    }
    for task, mask in tasks.items():
        for s in seeds:
            sp = holdout_split(df, mask, seed=s)
            assert_no_leakage(df, sp)
            prior_fn, info = fit_ecm_prior(df.iloc[sp["train"]])
            for name in ("Linear regression", "Random forest", "XGBoost", "MLP (no physics)", "PCNN (full)"):
                if s != seeds[0] and name in ("Linear regression",):
                    continue
                met, _ = run_model(name, df, sp, prior_fn, quick, seed=s)
                met.update({"model": name, "task": task, "split_seed": s})
                res.append(met)
                log.info("E4 %s seed=%d %-18s RMSE=%.4f", task, s, name, met["RMSE"])
        save("E4_generalisation", res)


def e7_robustness(df, quick, seeds):
    """Noise is added to TRAINING data only; the test set is the clean full-wave data."""
    res = []
    for s in seeds:
        sp = grouped_split(df, seed=s)
        for kind, levels in (("target_noise_std", [0.0, 0.01, 0.03, 0.05]),
                             ("C_variability_rel_std", [0.05, 0.10])):
            for lv in levels:
                d2 = df.copy()
                rng = np.random.default_rng(1000 + s)
                tr = sp["train"]
                if kind == "target_noise_std" and lv > 0:
                    for c in ("gamma_re", "gamma_im"):
                        d2.iloc[tr, d2.columns.get_loc(c)] += lv * rng.standard_normal(len(tr))
                if kind == "C_variability_rel_std":
                    # nominal (commanded) C recorded for each training state, while the data
                    # came from the true C: emulate by perturbing the recorded C per state
                    pert = {sid: np.exp(lv * rng.standard_normal()) for sid in d2.iloc[tr].state_id.unique()}
                    col = d2.columns.get_loc("C_pF")
                    d2.iloc[tr, col] = d2.iloc[tr].C_pF.to_numpy() * d2.iloc[tr].state_id.map(pert).to_numpy()
                prior_fn, _ = fit_ecm_prior(d2.iloc[tr])
                for name in ("Random forest", "MLP (no physics)", "PCNN (full)"):
                    met, _ = run_model(name, d2, sp, prior_fn, quick, seed=s)
                    met.update({"model": name, "perturbation": kind, "level": lv, "split_seed": s})
                    res.append(met)
                    log.info("E7 %s=%.2f seed=%d %-18s RMSE=%.4f", kind, lv, s, name, met["RMSE"])
        save("E7_robustness", res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="few epochs / seeds (software check only)")
    ap.add_argument("--only", default="E1,E9,E3,E4,E7")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(REPO / "results/logs/exp_surrogates.log"), logging.StreamHandler()])
    import os
    torch.set_num_threads(int(os.environ.get("RIS_TORCH_THREADS", psutil.cpu_count(logical=False) or 1)))
    df = load_processed(REPO / "data/processed", "openems_v1")
    bad = set(df.source) - set(SCIENTIFIC_SOURCES)
    if bad:
        raise SystemExit(f"refusing to run scientific experiments on non-scientific data: {bad}")
    hw = {"device": str(pick_device()), "torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
          "cpu_logical": psutil.cpu_count(), "cpu_physical": psutil.cpu_count(logical=False),
          "ram_GB": psutil.virtual_memory().total / 1e9, "quick_mode": a.quick}
    save("hardware", hw)
    log.info("hardware %s", hw)
    seeds = [0, 1] if a.quick else [0, 1, 2, 3, 4]
    todo = a.only.split(",")
    if "E1" in todo:
        e1_e2_e10(df, a.quick, seeds)
    if "E9" in todo:
        e9_uq(df, a.quick)
    if "E3" in todo:
        e3_data_efficiency(df, a.quick, seeds[:3])
    if "E4" in todo:
        e4_generalisation(df, a.quick, seeds[:3])
    if "E7" in todo:
        e7_robustness(df, a.quick, seeds[:3])


if __name__ == "__main__":
    main()
