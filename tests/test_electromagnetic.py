import numpy as np

from ris.electromagnetic import analytical as an


F = np.linspace(1e9, 10e9, 50)


def test_lossless_grounded_slab_is_total_reflection():
    g = an.grounded_slab_reflection(F, 1.6e-3, 4.3, 0.0)
    assert np.allclose(np.abs(g), 1.0, atol=1e-12)


def test_lossy_grounded_slab_is_passive():
    g = an.grounded_slab_reflection(F, 1.6e-3, 4.3, 0.025, 5.5e9)
    assert np.all(np.abs(g) < 1.0)


def test_thin_grounded_slab_tends_to_pec():
    g = an.grounded_slab_reflection(F, 1e-7, 4.3, 0.0)
    assert np.allclose(g, -1.0, atol=1e-3)


def test_free_slab_energy_conservation_lossless():
    g, t = an.free_standing_slab(F, 1.6e-3, 4.3, 0.0)
    assert np.allclose(np.abs(g) ** 2 + np.abs(t) ** 2, 1.0, atol=1e-12)


def test_free_slab_vacuum_is_transparent():
    g, t = an.free_standing_slab(F, 1.6e-3, 1.0, 0.0)
    assert np.allclose(g, 0, atol=1e-12) and np.allclose(t, 1, atol=1e-12)


def test_ecm_fit_recovers_parameters():
    p_true = an.ECMParams(L_p_nH=1.7, C_g_pF=0.12, scale=1.3)
    recs = []
    for C in (0.2, 0.5, 1.0, 2.0):
        g = an.ecm_reflection(F, C, 2.5, 0.4, 1.6e-3, 4.3, 0.025, p_true)
        recs.append(dict(f_hz=F, gamma=g, C_pF=C, R_ohm=2.5, L_nH=0.4))
    p, rms = an.fit_ecm(recs, 1.6e-3, 4.3, 0.025)
    assert rms < 1e-6
    assert abs(p.L_p_nH - 1.7) < 1e-3 and abs(p.C_g_pF - 0.12) < 1e-3
