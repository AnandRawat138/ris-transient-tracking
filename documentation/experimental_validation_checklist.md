# Experimental validation protocol (not performed)

No hardware was built for this study and nothing below has been performed. The protocol states how the simulated results would be tested; measured data would be imported with `source = "experimental"` and reported separately from the simulations.

## A. Prototype
- [ ] Fabricate the unit-cell array: 12 mm period, split patch, 0.5 mm gap, FR-4 1.6 mm. Record the board stack-up, measured εr/tanδ (if available) and etching tolerances.
- [ ] Choose the varactor part. Measure its C–V curve and series resistance at 5–6 GHz. Update `configs/unit_cell.yaml` with **measured** values and re-run the openEMS sweep.
- [ ] Bias network: record the resistor and capacitor values and the DAC driver. **Measure τ** (step response at the varactor node) for several elements, together with its spread and timing skew.

## B. Electromagnetic measurement (VNA)
- [ ] Instrument connection test (GUI → Experimental → *Connection test*). Verify every SCPI command in `src/ris/instrumentation/vna.py` against the instrument manual.
- [ ] Calibration: SOLT or TRL for waveguide/free-space; TRL or GRL with time gating for a free-space horn setup. Record each calibration in `CalibrationRegistry`.
- [ ] Measurement method: waveguide simulator or free space at normal incidence. Document the de-embedding to the patch plane.
- [ ] For each of ≥ 8 bias states: N ≥ 10 repeated sweeps (Type-A uncertainty), plus re-mounting repeats (reproducibility).
- [ ] Uncertainty budget (GUM): Type A from repeatability; Type B from calibration standards, drift, cable flexure and alignment.
- [ ] Compare with openEMS Γ. Agreement is judged against the combined uncertainty, not by eye.

## C. Transient measurement
- [ ] Fast detector or SDR capture of the reflected CW tone during a commanded state change; extract the settling time.
- [ ] Repeat ≥ 30 times per transition pair; report the distribution, not only the mean.

## D. Communication measurement (SDR)
- [ ] Tx and Rx SDRs at 5.8 GHz, OFDM as in `LinkConfig` (record the actual SDR models, gains and sample rates).
- [ ] Synchronise timestamps (shared clock or PPS) between the RIS controller log (`StateHistory`) and the SDR captures.
- [ ] Measure EVM, BER and packet loss before, during and after the predefined A→B transition, ≥ 30 repetitions.
- [ ] Compare all receivers (packet pilot, pilot tones, RLS, Kalman, schedule-aware, hybrids) offline on the **same** captured samples.

## E. Reporting rules
- Measured data enter `data/experimental/` only through the import validators, with instrument, calibration id and timestamps attached.
- Measured results never replace simulated ones in a table; both are shown separately.
