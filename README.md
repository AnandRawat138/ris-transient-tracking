# Transient-aware channel tracking during RIS reconfiguration

Code, data and trained models for the study *Transient-Aware Channel Tracking for Communication
Preservation During Reconfigurable Intelligent Surface Reconfiguration* (A. Rawat, A. Agarwal, A. Singh).

This is a simulation study. It contains full-wave (openEMS FDTD) unit-cell data validated against
closed-form solutions, surrogate models of the unit cell, a bias-transition model, and an OFDM link
simulator that compares receivers while the surface is being reconfigured. There is no hardware
prototype and no measured data; all full-wave data come from one solver (openEMS).

## Install
```
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pytest -q                         # unit tests
```
Full-wave simulations need openEMS with its Python bindings; set `configs/solvers.yaml ->
openems.install_path` to your openEMS build. Everything after the dataset build runs without openEMS,
because the processed dataset is included in `data/processed/`.

## Reproduce the results
```
python experiments/validate_openems.py         # E0  solver vs closed-form solutions (openEMS)
python experiments/mesh_convergence.py         # E0b time-step pitfall (--faulty-timestep reproduces it)
python experiments/run_openems_sweep.py        # full-wave dataset (~186 runs; openEMS)
python experiments/run_midpoint_states.py      # 15 extra states for interpolation checks (openEMS)
python experiments/build_dataset.py            # processed dataset + quality control
python experiments/exp_surrogates.py           # E1-E4, E7-E10: surrogate benchmark
python experiments/analyze_statistics.py       # E11: paired statistics
python experiments/exp_dynamic_comms.py        # E5, E6: transition and link simulation
python experiments/exp_receiver_baselines.py   # E6b: receiver baselines (pilot tones, RLS, Kalman, LUT)
python experiments/exp_robustness.py           # E6c: schedule/tau errors, coupling, geometries
python experiments/make_figures.py             # figures (PDF/SVG/PNG) in results/figures
```
Results are written to `results/metrics/` (JSON/CSV) and `results/tables/` (Markdown).

## Layout
| Path | Content |
|---|---|
| `src/ris/electromagnetic` | analytical slab solutions, equivalent-circuit model |
| `src/ris/simulation` | openEMS unit cell, file formats, import checks |
| `src/ris/dataset` | schema, build, quality control, grouped splits |
| `src/ris/machine_learning` | features, baselines (linear, random forest, XGBoost, GP), metrics |
| `src/ris/physics_informed` | MLP, 1-D CNN, physics-constrained network, deep ensembles |
| `src/ris/characterization` | FDTD ring-down, bias-transition model |
| `src/ris/communication` | RIS channel from unit-cell data, OFDM link simulator and receivers |
| `src/ris/instrumentation` | VNA/SDR interfaces (not tested on hardware) |
| `src/ris/application` | PyQt6 research GUI (`start.bat`) |
| `experiments/` | experiment scripts |
| `data/` | full-wave simulation outputs and the processed dataset |
| `models/` | trained surrogate models |
| `results/` | metrics, tables and figures |
| `documentation/` | solver validation, data dictionary, reproducibility, measurement protocol |

## Data-integrity rules enforced in code
- Every record carries `source` (`analytical`, `full_wave_simulation`, `experimental` or
  `software_test`); experiment scripts refuse `software_test` data.
- Train/validation/test splits are grouped by surface state; leakage is checked by an assertion.

All timings in the results were measured on a CPU-only PyTorch build.
