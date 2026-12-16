"""E11: statistical validation of the surrogate comparisons.

Test choice was fixed BEFORE looking at results (no test shopping):
  * paired comparisons over the 5 identical grouped splits -> two-sided Wilcoxon
    signed-rank test (exact, n = 5; smallest attainable two-sided p = 0.0625, so it
    CANNOT reach p < 0.05: reported honestly) plus a paired t-test as a secondary
    descriptive, with Holm correction across the pre-registered comparisons;
  * effect size: mean paired difference with 95 % bootstrap CI and Cohen's d_z;
  * per-state errors on split seed 0: Wilcoxon on per-state RMSE (states are the
    independent units, not frequency points).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from ris.machine_learning.metrics import bootstrap_ci  # noqa: E402

M = REPO / "results/metrics/surrogates"
COMPARISONS = [  # (A, B): positive difference = B has larger error than A
    ("PCNN (full)", "MLP (no physics)"),
    ("PCNN (full)", "XGBoost"),
    ("PCNN (full)", "Random forest"),
    ("PCNN (full)", "1-D CNN"),
    ("MLP (no physics)", "XGBoost"),
    ("PCNN (full)", "PCNN w/o passivity layer"),
    ("PCNN (full)", "PCNN w/o ECM prior"),
    ("PCNN (full)", "PCNN w/o structural T=0"),
]


def holm(p):
    p = np.asarray(p)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1, run)
    return adj


def per_state_rmse(name):
    f = M / f"pred_seed0_{name.replace(' ', '_').replace('/', '')}.npz"
    z = np.load(f, allow_pickle=True)
    if z["state"].size == 0:
        return None
    d = pd.DataFrame({"state": z["state"], "se": ((z["Y"] - z["mu"]) ** 2).mean(1)})
    return d.groupby("state").se.mean().pipe(np.sqrt)


def main():
    runs = pd.DataFrame(json.loads((M / "E1_model_comparison.json").read_text())["runs"])
    out = {"metric": "RMSE (all four outputs)", "n_splits": int(runs.split_seed.nunique()), "comparisons": []}
    ps = []
    for a, b in COMPARISONS:
        ra = runs[runs.model == a].set_index("split_seed").RMSE
        rb = runs[runs.model == b].set_index("split_seed").RMSE
        idx = ra.index.intersection(rb.index)
        d = (rb[idx] - ra[idx]).to_numpy()
        w = stats.wilcoxon(d, alternative="two-sided", method="exact") if len(d) >= 2 and np.any(d != 0) else None
        t = stats.ttest_rel(rb[idx], ra[idx]) if len(d) >= 2 else None
        mean, lo, hi = bootstrap_ci(d)
        dz = float(d.mean() / d.std(ddof=1)) if len(d) > 1 and d.std(ddof=1) > 0 else float("nan")
        rec = {"A": a, "B": b, "mean_RMSE_A": float(ra[idx].mean()), "mean_RMSE_B": float(rb[idx].mean()),
               "mean_diff_B_minus_A": mean, "diff_ci95": [lo, hi], "cohens_dz": dz,
               "wilcoxon_p": float(w.pvalue) if w else None, "paired_t_p": float(t.pvalue) if t else None,
               "A_better_in_n_splits": int((d > 0).sum()), "n": int(len(d))}
        sa, sb = per_state_rmse(a), per_state_rmse(b)
        if sa is not None and sb is not None:
            j = sa.index.intersection(sb.index)
            ds = (sb[j] - sa[j]).to_numpy()
            rec["per_state_seed0"] = {"n_states": int(len(j)), "median_diff": float(np.median(ds)),
                                      "wilcoxon_p": float(stats.wilcoxon(ds).pvalue),
                                      "A_better_fraction": float((ds > 0).mean())}
        out["comparisons"].append(rec)
        ps.append(rec["paired_t_p"] if rec["paired_t_p"] is not None else 1.0)
    for rec, p in zip(out["comparisons"], holm(ps)):
        rec["paired_t_p_holm"] = float(p)
    out["note"] = ("Exact two-sided Wilcoxon with n=5 has minimum p=0.0625; per-split evidence is reported as "
                   "win counts and effect sizes. Per-state tests on one split are not independent across splits.")
    (REPO / "results/metrics/E11_statistics.json").write_text(json.dumps(out, indent=2))
    tab = pd.DataFrame([{k: v for k, v in c.items() if k != "per_state_seed0"} for c in out["comparisons"]])
    tab.to_csv(REPO / "results/tables/E11_statistics.csv", index=False)
    print(tab.to_string())


if __name__ == "__main__":
    main()
