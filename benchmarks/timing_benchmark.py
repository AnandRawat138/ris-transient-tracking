"""E8: computational-cost benchmark, run ALONE (no concurrent jobs) after the other
experiments. Training time, inference latency, process CPU utilisation (sampled),
peak RSS and GPU utilisation/memory when a CUDA device is usable by torch.

Usage: python benchmarks/timing_benchmark.py
"""
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import psutil
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "experiments"))

from exp_surrogates import fit_ecm_prior  # noqa: E402
from ris.dataset.build import load_processed  # noqa: E402
from ris.dataset.split import grouped_split  # noqa: E402
from ris.machine_learning.baselines import GPSurrogate, LinearSurrogate, RandomForestSurrogate, XGBSurrogate  # noqa: E402
from ris.machine_learning.features import make_features, make_targets, spectra_by_state  # noqa: E402
from ris.physics_informed.models import PhysicsConfig, PointwiseNN, SpectrumCNNSurrogate, TrainConfig  # noqa: E402


class Sampler:
    def __init__(self, dt=0.2):
        self.p, self.dt, self.cpu, self.rss, self.run = psutil.Process(), dt, [], [], True

    def __enter__(self):
        self.p.cpu_percent(None)
        self.t = threading.Thread(target=self.loop, daemon=True)
        self.t.start()
        return self

    def loop(self):
        while self.run:
            time.sleep(self.dt)
            self.cpu.append(self.p.cpu_percent(None))
            self.rss.append(self.p.memory_info().rss)

    def __exit__(self, *a):
        self.run = False
        self.t.join()


def main():
    torch.set_num_threads(psutil.cpu_count(logical=False))
    df = load_processed(REPO / "data/processed", "openems_v1")
    sp = grouped_split(df, seed=0)
    tr, va, te = (df.iloc[sp[k]] for k in ("train", "val", "test"))
    X, Y, Xv, Yv, Xt = make_features(tr), make_targets(tr), make_features(va), make_targets(va), make_features(te)
    prior_fn, _ = fit_ecm_prior(tr)
    pr, pv, pt = prior_fn(tr), prior_fn(va), prior_fn(te)
    gpu = torch.cuda.is_available()
    res = {"cpu": f"{psutil.cpu_count(logical=False)} physical / {psutil.cpu_count()} logical",
           "torch": torch.__version__, "cuda_usable_by_torch": gpu, "n_test_points": int(len(Xt)),
           "gpu_note": "GPU utilisation not measured: installed torch build has no CUDA support" if not gpu else "",
           "models": {}}
    cfgs = {
        "Linear regression": (lambda: LinearSurrogate(), "sk"),
        "Random forest": (lambda: RandomForestSurrogate(0), "sk"),
        "XGBoost": (lambda: XGBSurrogate(0), "sk"),
        "Gaussian process": (lambda: GPSurrogate(0), "sk"),
        "MLP (no physics)": (lambda: PointwiseNN(PhysicsConfig(False, False, False), TrainConfig()), "nn0"),
        "PCNN (full)": (lambda: PointwiseNN(PhysicsConfig(True, True, True), TrainConfig()), "nn1"),
        "1-D CNN": (lambda: SpectrumCNNSurrogate(), "cnn"),
    }
    for name, (mk, kind) in cfgs.items():
        m = mk()
        if gpu:
            torch.cuda.reset_peak_memory_stats()
        with Sampler() as s:
            t0 = time.perf_counter()
            if kind == "sk":
                m.fit(X, Y)
            elif kind == "nn0":
                m.fit(X, Y, Xv, Yv)
            elif kind == "nn1":
                m.fit(X, Y, Xv, Yv, prior=pr, prior_v=pv)
            else:
                Xs, Ys, _ = spectra_by_state(tr)
                Xsv, Ysv, _ = spectra_by_state(va)
                m.fit(Xs, Ys, Xsv, Ysv)
            t_fit = time.perf_counter() - t0
        if kind == "cnn":
            Xst, _, _ = spectra_by_state(te)
            f = lambda: m.predict_states(Xst)  # noqa: E731
        elif kind == "nn1":
            f = lambda: m.predict(Xt, pt)  # noqa: E731
        else:
            f = lambda: m.predict(Xt)  # noqa: E731
        f()
        lat = []
        for _ in range(5):
            t0 = time.perf_counter()
            f()
            lat.append(time.perf_counter() - t0)
        res["models"][name] = {"train_time_s": t_fit, "infer_total_s_median": float(np.median(lat)),
                               "infer_per_point_us": float(np.median(lat) / len(Xt) * 1e6),
                               "cpu_util_mean_percent_of_one_core": float(np.mean(s.cpu)) if s.cpu else None,
                               "peak_rss_MB": float(max(s.rss) / 1e6) if s.rss else None,
                               "gpu_peak_mem_MB": float(torch.cuda.max_memory_allocated() / 1e6) if gpu else None}
        print(name, res["models"][name])
    (REPO / "results/metrics/E8_timing_clean.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
