# Data dictionary

Generated from `src/ris/dataset/schema.py`.

| Field | Type | Unit | Required | Description |
|---|---|---|---|---|
| `experiment_id` | str | - | yes | Identifier of the experiment / sweep that produced the record |
| `state_id` | str | - | yes | Surface-state (configuration) identifier; grouping key for splits |
| `source` | str | - | yes | Provenance category, one of ('analytical', 'full_wave_simulation', 'experimental', 'software_test') |
| `solver` | str | - | yes | Solver or instrument name and version |
| `dataset_version` | str | - | yes | Dataset version tag |
| `variant` | str | - | yes | reflective (ground-backed) or transmissive (no ground) |
| `polarization` | str | - | yes | Incident E-field direction ('x' or 'y') |
| `patch_mm` | float | mm | yes | Patch side length |
| `period_mm` | float | mm | yes | Unit-cell period |
| `substrate_h_mm` | float | mm | yes | Substrate thickness |
| `eps_r` | float | - | yes | Substrate relative permittivity (model value) |
| `tan_delta` | float | - | yes | Substrate loss tangent (model value) |
| `C_pF` | float | pF | yes | Varactor capacitance of the state |
| `R_ohm` | float | ohm | yes | Varactor series resistance |
| `L_nH` | float | nH | yes | Varactor series inductance |
| `freq_hz` | float | Hz | yes | Frequency |
| `gamma_re` | float | - | yes | Re{reflection coefficient}, referenced to patch plane |
| `gamma_im` | float | - | yes | Im{reflection coefficient} |
| `T_re` | float | - | yes | Re{transmission coefficient} normalised to free space |
| `T_im` | float | - | yes | Im{transmission coefficient} |
| `gamma_amp` | float | - | yes | |Gamma| |
| `gamma_phase_rad` | float | rad | yes | arg(Gamma) in (-pi, pi] |
| `T_amp` | float | - | yes | |T| |
| `absorbed` | float | - | yes | 1 - |Gamma|^2 - |T|^2 (fraction of incident power dissipated) |
| `uncertainty_abs` | float | - | yes | Estimated absolute uncertainty of Gamma (method error floor or measurement) |
| `transition_timestamp` | str | ISO-8601 | no | Timestamp of the state transition (dynamic records only) |
| `snr_db` | float | dB | no | Communication SNR (communication records only) |
| `ber` | float | - | no | Bit error rate (communication records only) |
