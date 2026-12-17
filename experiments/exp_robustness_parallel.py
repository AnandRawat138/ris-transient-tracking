"""Run E6c (exp_robustness.py) with the calibration and each condition in its own process.

Same seeds, settings and outputs as `exp_robustness.py --n-mc N --n-cal M`; only faster.
Usage: python experiments/exp_robustness_parallel.py --n-mc 300 --n-cal 100 [--workers 15]
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_robustness as R  # noqa: E402


def _job(args):
    a, conds, seed0, n = args
    return R.run(a, conds, seed0, n, R.trackers())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-mc", type=int, default=100)
    ap.add_argument("--n-cal", type=int, default=50)
    ap.add_argument("--workers", type=int, default=15)
    a = ap.parse_args()
    a.quick, a.resummarise, a.coupling_size = False, False, False
    conds = R.conditions()
    jobs = [(a, conds[:1], 50_000, a.n_cal)] + [(a, [c], 0, a.n_mc) for c in conds]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        res = list(ex.map(_job, jobs))
    cal_runs = res[0][0]
    cal = cal_runs.groupby("receiver").EVM_during_percent.mean()
    sel = {"rls": cal[cal.index.str.startswith("rls_")].idxmin(),
           "kalman": cal[cal.index.str.startswith("kalman_")].idxmin()}
    runs = pd.concat([r[0] for r in res[1:]], ignore_index=True)
    pkts = pd.concat([r[1] for r in res[1:]], ignore_index=True)
    R.OUT.mkdir(parents=True, exist_ok=True)
    runs.to_csv(R.OUT / "runs.csv", index=False)
    pkts.to_csv(R.OUT / "packets.csv.gz", index=False)
    s, tests = R.summarise(runs, pkts, sel)
    (R.OUT / "summary.json").write_text(json.dumps(
        {"args": {"quick": False, "n_mc": a.n_mc, "n_cal": a.n_cal, "resummarise": False, "coupling_size": False},
         "conditions": conds, "selected": sel, "calibration": cal.to_dict(),
         "summary": s.to_dict("records"), "mcnemar": tests.to_dict("records")}, indent=2, default=float))
    (R.REPO / "results/tables/robustness.md").write_text(R.markdown(s, tests, sel, a.n_cal), encoding="utf-8")
    print("selected", sel)


if __name__ == "__main__":
    main()
