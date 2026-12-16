import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


@pytest.fixture
def software_test_frame():
    """SYNTHETIC SOFTWARE-TEST DATA (not electromagnetic results): Lorentzian-like
    passive reflection used only to exercise code paths."""
    rng = np.random.default_rng(0)
    rows = []
    f = np.linspace(3e9, 8e9, 41)
    for s in range(24):
        C = float(np.exp(rng.uniform(np.log(0.15), np.log(2.5))))
        f0 = 8e9 / np.sqrt(1 + 3 * C)
        g = (1j * (f - f0) / 4e8 - 0.3) / (1j * (f - f0) / 4e8 + 1.0)
        variant = "reflective" if s % 4 else "transmissive"
        t = np.zeros_like(g) if variant == "reflective" else 0.5 * np.sqrt(np.clip(1 - np.abs(g) ** 2, 0, 1))
        for fi, gi, ti in zip(f, g, t):
            rows.append(dict(experiment_id="unit_test", state_id=f"s{s}", source="software_test", solver="none",
                             dataset_version="test", variant=variant, polarization="y" if s % 3 else "x",
                             patch_mm=10.0, period_mm=12.0, substrate_h_mm=1.6, eps_r=4.3, tan_delta=0.025,
                             C_pF=C, R_ohm=2.5, L_nH=0.4, freq_hz=fi, gamma_re=gi.real, gamma_im=gi.imag,
                             T_re=float(np.real(ti)), T_im=0.0))
    from ris.dataset.build import add_derived
    return add_derived(pd.DataFrame(rows), uncertainty_abs=0.01)
