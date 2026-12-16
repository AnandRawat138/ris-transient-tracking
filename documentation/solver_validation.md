# openEMS unit-cell validation log

## Method
The unit cell is bounded by PEC/PMC walls, which emulate an infinite periodic array at normal incidence. A soft plane-wave source drives it, and Mur boundaries terminate the domain. Γ and T are obtained by subtracting a reference run (no structure, identical mesh) and de-embedding to the patch plane. Details are in `src/ris/simulation/openems_unitcell.py`.

## Findings during development (chronological, all reproducible)
1. **Python bindings / DLL mismatch.** The pip-installed CSXCAD/openEMS bindings were built against the openEMS build in `<openEMS install>`, not the v0.37.0-rc1 build in Downloads. Using the wrong DLL folder gives `DLL load failed ... procedure could not be found`. Fix: `configs/solvers.yaml → openems.install_path`.
2. **Wall types.** With E∥y, the walls normal to y must be PEC and the walls normal to x must be PMC. The reverse shorts the field.
3. **Material-dependent timestep (important).** The openEMS default (Rennings) criterion, and its CFL option, compute the time step from local material properties. The reference run (all air) and the device run (FR-4) therefore used different time steps, and the soft source then injects a different incident field. The symptom: the error against the exact grounded-slab solution *grew* under mesh refinement, and a lossless slab gave |Γ| ≈ 0.52 at the band edges. Fix: force the vacuum CFL step of the smallest cell in both runs (`vacuum_cfl_timestep`), and make the de-embedding check that the probe time steps are identical. That check had initially missed the problem because `np.isclose`'s default absolute tolerance (1e-8) is far larger than the time steps involved (≈1e-11 s); the check now uses `atol=0`.
   - Reproduce the faulty behaviour: `python experiments/mesh_convergence.py --faulty-timestep` → `results/metrics/openems_mesh_convergence_FAULTY_timestep.json`
   - Corrected: `python experiments/mesh_convergence.py` → `results/metrics/openems_mesh_convergence.json`
4. **YAML 1.1 floats.** PyYAML reads `3.0e9` as a string; the configs use `3.0e+9`.

## Validation results
See `results/metrics/openems_validation.json` (PEC plate, grounded slab, free-standing slab versus exact solutions) and the manuscript, Section VII-A. The largest |ΔΓ| over these cases is used as the method error floor σ_m in the dataset (`uncertainty_abs`).

## Not validated
- oblique incidence
- conductor loss
- non-uniform neighbouring states (mutual coupling between different states)
- the varactor model against a real device
- agreement with a second full-wave solver (not performed)
