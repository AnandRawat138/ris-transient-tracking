import numpy as np
import torch
from scipy.special import erfc

from ris.characterization.transient import StateHistory, TransitionModel, em_ringdown_time, load_sequence
from ris.communication.link import LinkConfig, constellation, demodulate, modulate, simulate_link
from ris.communication.ris_channel import Geometry, StateResponse, best_states, cascaded_coefficients
from ris.machine_learning.baselines import LinearSurrogate, RandomForestSurrogate
from ris.machine_learning.features import make_features, make_targets
from ris.machine_learning.metrics import bootstrap_ci, calibration, regression_metrics
from ris.physics_informed.models import PCNN, PhysicsConfig, PointwiseNN, TrainConfig


def test_pcnn_output_is_always_passive_and_ground_blocks_T():
    torch.manual_seed(0)
    m = PCNN(6, PhysicsConfig(True, True, True))
    x = 10 * torch.randn(2000, 6)
    prior = 3 * torch.randn(2000, 2)
    ground = (torch.rand(2000) > 0.5).float()
    y = m(x, prior, ground)
    assert torch.all((y ** 2).sum(1) <= 1 + 1e-5)
    assert torch.all(y[ground == 1, 2:] == 0)


def test_pointwise_nn_fits_software_test_data(software_test_frame):
    df = software_test_frame
    X, Y = make_features(df), make_targets(df)
    m = PointwiseNN(PhysicsConfig(True, True, False), TrainConfig(epochs=60, patience=60, device="cpu"))
    m.fit(X, Y, X, Y)
    p, _ = m.predict(X)
    assert regression_metrics(Y, p)["RMSE"] < regression_metrics(Y, np.zeros_like(Y))["RMSE"]


def test_baselines_interface(software_test_frame):
    X, Y = make_features(software_test_frame), make_targets(software_test_frame)
    for m in (LinearSurrogate(), RandomForestSurrogate(n_estimators=20)):
        mu, sd = m.fit(X, Y).predict(X)
        assert mu.shape == Y.shape


def test_circular_phase_error_wraps():
    Y = np.array([[np.cos(3.1), np.sin(3.1), 0, 0]])
    P = np.array([[np.cos(-3.1), np.sin(-3.1), 0, 0]])
    m = regression_metrics(Y, P)
    assert m["circ_phase_MAE_deg"] < 5.0   # 0.08 rad ~ 4.6 deg, not 355 deg


def test_calibration_perfect_gaussian():
    rng = np.random.default_rng(0)
    Y = rng.standard_normal((20000, 1))
    c = calibration(Y, np.zeros_like(Y), np.ones_like(Y))
    assert abs(c["coverage"]["0.95"] - 0.95) < 0.01


def test_bootstrap_ci_contains_mean():
    m, lo, hi = bootstrap_ci(np.arange(100.0))
    assert lo < m < hi


def test_modulation_roundtrip():
    rng = np.random.default_rng(0)
    for mod in ("BPSK", "QPSK", "16QAM", "64QAM"):
        c = constellation(mod)
        assert np.isclose(np.mean(np.abs(c) ** 2), 1.0)
        b = rng.integers(0, 2, 6 * 128)
        assert np.array_equal(demodulate(modulate(b, mod), mod), b)


def test_bpsk_ber_matches_awgn_theory():
    """Physics/statistics check: genie receiver on a flat channel reproduces Q(sqrt(2 Eb/N0))."""
    cfg = LinkConfig(modulation="BPSK", waveform="ofdm", n_symbols=2000, inr_db=-100, rician_scatter_db=-300,
                     phase_noise_linewidth_hz=0.0, iq_amp_imbalance_db=0.0, iq_phase_imbalance_deg=0.0)
    n0 = cfg.noise_power_w / cfg.n_subcarriers
    es = 1e-3 * 10 ** (cfg.tx_power_dbm / 10) / cfg.n_subcarriers
    snr_db = 6.0
    h = np.sqrt(10 ** (snr_db / 10) * n0 / es)
    H = np.full((cfg.n_symbols, cfg.n_subcarriers), h + 0j)
    r = simulate_link(H, cfg)
    ber_theory = 0.5 * erfc(np.sqrt(10 ** (snr_db / 10)))
    assert abs(np.mean(r.ber["genie"]) - ber_theory) / ber_theory < 0.1


def _drifting_channel(cfg, drift_per_symbol):
    k = np.arange(cfg.n_subcarriers)
    h0 = 1e-4 * (1 + 0.3 * np.exp(2j * np.pi * k / 64))
    s = np.arange(cfg.n_symbols)[:, None]
    # smooth-in-frequency gain change that ramps within packets (as during a reconfiguration)
    return h0[None, :] * (1 + drift_per_symbol * s * (1 + 0.5j * k[None, :] / 64))


def test_baseline_receivers_identical_on_static_channel_and_track_drift():
    base = dict(modulation="QPSK", n_symbols=200, inr_db=-100, rician_scatter_db=-300,
                phase_noise_linewidth_hz=0.0, iq_amp_imbalance_db=0.0, iq_phase_imbalance_deg=0.0)
    trackers = {"pilot": {"kind": "pilot_interp"}, "rls": {"kind": "rls", "lam": 0.5},
                "kf": {"kind": "kalman", "q": 1e-4}}
    cfg = LinkConfig(**base)
    # static channel: side-information receiver with zero predicted change == conventional
    H = np.repeat(_drifting_channel(cfg, 0.0)[:1], cfg.n_symbols, 0)
    r = simulate_link(H, cfg, side_info={"zero": np.zeros_like(H)}, trackers=trackers)
    assert np.allclose(r.evm_rms["zero"], r.evm_rms["conventional"])
    # drifting channel: every tracker beats the stale packet-pilot estimate, and a perfect
    # side-information prediction approaches the genie
    H = _drifting_channel(cfg, 2e-2)
    r = simulate_link(H, cfg, side_info={"oracle": H}, trackers=trackers)
    rms = {k: np.sqrt(np.mean(v ** 2)) for k, v in r.evm_rms.items()}
    for name in trackers:
        assert rms[name] < rms["conventional"], (name, rms)
    assert rms["oracle"] < 1.6 * rms["genie"]   # LS pilot noise only


def test_transition_model_monotone_and_settles():
    tm = TransitionModel(tau_s=1e-6, tau_rel_std=0.0, onset_jitter_s=0.0)
    t = np.linspace(0, 20e-6, 200)
    C = tm.capacitance_trajectories([0.2], [2.0], t)[0]
    assert np.all(np.diff(C) >= -1e-15) and abs(C[-1] - 2.0) < 1e-6 and abs(C[0] - 0.2) < 1e-9


def test_ringdown_of_damped_sinusoid():
    # zero lead-in and smooth onset, like an FDTD probe signal (avoids Hilbert edge artefacts)
    t = np.linspace(0, 30e-9, 6000)
    tt = np.clip(t - 5e-9, 0, None)
    s = (1 - np.exp(-tt / 0.05e-9)) * np.exp(-tt / 1e-9) * np.sin(2 * np.pi * 5e9 * tt)
    t_rd, rate = em_ringdown_time(t, s, level_db=-40)
    assert abs(rate - 1e9) / 1e9 < 0.05
    assert abs(t_rd - 1e-9 * np.log(100)) / (1e-9 * np.log(100)) < 0.1


def test_state_history_and_sequence(tmp_path):
    h = StateHistory(tmp_path / "hist.csv")
    h.record("seq1", 0, "A", "software_test", {"C": 0.5})
    h.record("seq1", 1, "B", "software_test", {"C": 1.0})
    rows = h.read()
    assert [r["state_label"] for r in rows] == ["A", "B"]
    p = tmp_path / "s.json"
    p.write_text('[{"label": "A", "dwell_s": 0.1}]')
    assert load_sequence(p)[0]["label"] == "A"


def test_state_response_interpolation_and_beamforming():
    f = np.linspace(5e9, 6.5e9, 7)
    C = np.array([0.2, 0.5, 1.0, 2.0])
    G = np.exp(1j * np.outer(np.linspace(0, 3, 4), np.ones(7)))
    sr = StateResponse(C, f, G)
    assert np.allclose(sr.gamma([0.5], f)[0], G[1])
    geo = Geometry(nx=4, ny=4)
    a, hd = cascaded_coefficients(geo, [5.8e9])
    states = best_states(a[:, 0], hd[0], sr, 5.8e9)
    assert states.shape == (16,) and set(states) <= set(C)


def test_standardizer_constant_feature_is_safe():
    from ris.machine_learning.features import Standardizer
    x = np.array([[1.0, 5.0], [2.0, 5.0], [3.0, 5.0]])
    st = Standardizer().fit(x)
    z = st.transform(np.array([[2.0, 0.0]]))
    assert np.all(np.abs(z) < 10)


def test_coupling_perturbation_vanishes_on_uniform_surface():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
    from exp_robustness import coupling_operator
    from ris.communication.ris_channel import Geometry
    geo = Geometry(nx=4, ny=3)
    f = np.array([5.7e9, 5.8e9])
    op = coupling_operator(geo, f, 0.2)
    G_uni = np.tile(np.array([0.3 + 0.4j, 0.2 - 0.1j]), (12, 1))
    assert np.allclose(op(G_uni), G_uni)
    G = G_uni.copy()
    G[4] = -0.5 + 0.1j                      # interior element (1,1) of a 4x3 grid differs
    d = np.abs(op(G) - G).sum(1) > 1e-12
    assert d[4] and d.sum() == 1 + 4        # it and its 4 neighbours change, nothing else
    G = G_uni.copy()
    G[2] = -0.5 + 0.1j                      # edge element (0,2): 2 neighbours
    assert (np.abs(op(G) - G).sum(1) > 1e-12).sum() == 1 + 2
    assert np.allclose(coupling_operator(geo, f, 0.0)(G), G)


def test_side_information_receiver_is_phase_reference_invariant():
    """A perfect predicted trajectory must give genie-level EVM even with oscillator phase noise:
    the predicted change has to be aligned to the phase of the pilot estimate."""
    import numpy as np
    from ris.communication.link import LinkConfig, simulate_link
    cfg = LinkConfig(n_symbols=60, modulation="16QAM", phase_noise_linewidth_hz=2000.0, inr_db=-40,
                     iq_amp_imbalance_db=0.0, iq_phase_imbalance_deg=0.0, tx_power_dbm=30.0, seed=3)
    ns, nsc = cfg.n_symbols, cfg.n_subcarriers
    t = np.arange(ns)[:, None]
    k = np.arange(nsc)[None, :]
    H = (1 + 0.5 * np.exp(1j * 0.2 * k) * (t > 15)) * 1e-3     # abrupt change inside a packet
    res = simulate_link(H, cfg, side_info={"perfect": H.copy()})
    assert np.sqrt(np.mean(res.evm_rms["perfect"] ** 2)) < 2 * np.sqrt(np.mean(res.evm_rms["genie"] ** 2)) + 0.01
