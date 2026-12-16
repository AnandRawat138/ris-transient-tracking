# Reproducibility

## Environment used for the reported results
- Windows 11, AMD Ryzen 9 5900HX (8 physical / 16 logical cores), 16.5 GB RAM
- RTX 3060 Laptop GPU present but **not used**: the installed torch build (2.13.0+cpu) has no CUDA support
- Python 3.14.0; numpy 2.3.4, scikit-learn 1.7.2, xgboost 3.4.0, torch 2.13.0+cpu, PyQt6 6.11.0, scikit-rf 2.0.1
- openEMS v0.37.0 / CSXCAD v0.7.0 (build at `<openEMS install>`)

## Determinism
- **Data splits:** grouped by `state_id`, seeds 0–4 (`ris.dataset.split`).
- **Neural networks:** `torch.manual_seed(seed)` and fixed batch-permutation generators. CPU float reductions can still vary slightly across thread counts.
- **Random forest, XGBoost, GP:** `random_state=seed`.
- **Monte-Carlo link simulations:** the seed is set per realisation (`LinkConfig.seed = mc`); the scatter and transition-jitter generators are seeded.
- **openEMS:** deterministic for a given mesh and time step. The time step is forced (vacuum CFL) for every run.

## Provenance
- Each full-wave run stores its spec, the FDTD settings, the solver version, the platform and a UTC timestamp (`data/simulation/openems/runs/*.json`).
- The processed dataset carries a content hash (`data/processed/openems_v1.card.json`).

## Execution note
The surrogate and dynamic experiments were run as four concurrent processes (4 torch threads each) to save wall-clock time. Timings inside `E1_model_comparison.json` were therefore measured under load and are **not** used as the E8 result; E8 comes from `benchmarks/timing_benchmark.py`, run alone afterwards.

## Corrections made during the run (full disclosure)
1. openEMS material-dependent time step: fixed before any dataset was generated (see `solver_validation.md`).
2. E5 ring-down: the first execution truncated device signals to the (shorter) reference run, which censored 156 of 186 states and inflated the τ/ring-down ratio (6510 instead of ~1300). Fixed by zero-padding the decayed reference. The first dynamic job was stopped before it produced any reported result, and all reported E5/E6 numbers come from the corrected rerun.
3. E6 receiver labels: in the first complete E6 run, the per-run summary dict's own
   `receiver` key overwrote the AI-variant label, so the four AI-receiver variants were
   pooled into one row. Fixed (label assigned after unpacking).
4. E6 receivers: the first complete E6 run had no common-phase-error (CPE) tracking, so
   Wiener phase noise (100 Hz) accumulated within each packet and gave the conventional
   receiver an unrealistic ~11 % EVM floor at 44 dB SNR. Standard pilot-tone CPE tracking
   (4 tones, as in IEEE 802.11a) was added to all non-genie receivers (static-channel
   EVM: conventional 2.28 % vs genie 2.16 %). All reported E6 numbers come from the rerun
   after fixes 3 and 4; the superseded run's outputs were overwritten.
5. Standardizer: features constant in a (small) training subset were divided by ~1e-12,
   mapping unseen values to ~1e12; the first E3 run therefore showed MLP RMSE ~1e9 at the
   10 % fraction (PCNN was bounded only because of its passivity projection). Fixed
   (unit scale for constant features, unit-tested); E3 re-run. E1, E4, E7, E9 use training
   sets in which every feature varies, so they were unaffected (checked: no feature had
   zero training variance in those splits).
