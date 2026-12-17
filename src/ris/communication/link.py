"""Link-level simulation (BPSK, QPSK, 16/64-QAM; single-carrier or OFDM) through a
time-varying RIS channel, with conventional, genie and AI-assisted receivers.

Simplifications (stated): the channel is constant within one OFDM symbol (intra-
symbol variation / ICI during transitions is not modelled); scattered multipath is
block-fading within a frame; uncoded transmission; packet error = any bit error.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

BITS = {"BPSK": 1, "QPSK": 2, "16QAM": 4, "64QAM": 6}


def constellation(mod: str) -> np.ndarray:
    if mod == "BPSK":
        return np.array([-1.0 + 0j, 1.0 + 0j])
    m = 2 ** BITS[mod]
    k = int(np.sqrt(m))
    if k * k != m:
        raise ValueError(mod)
    lv = np.arange(-(k - 1), k, 2)
    gray = lv[np.argsort([i ^ (i >> 1) for i in range(k)])]
    pts = np.array([gi + 1j * gq for gi in gray for gq in gray])   # Gray per axis
    return pts / np.sqrt(np.mean(np.abs(pts) ** 2))


def modulate(bits: np.ndarray, mod: str) -> np.ndarray:
    b = BITS[mod]
    idx = bits.reshape(-1, b) @ (1 << np.arange(b - 1, -1, -1))
    return constellation(mod)[idx]


def demodulate(sym: np.ndarray, mod: str) -> np.ndarray:
    c = constellation(mod)
    idx = np.argmin(np.abs(sym[:, None] - c[None, :]), axis=1)
    b = BITS[mod]
    return ((idx[:, None] >> np.arange(b - 1, -1, -1)) & 1).ravel()


@dataclass
class LinkConfig:
    modulation: str = "QPSK"
    waveform: str = "ofdm"            # 'ofdm' or 'single_carrier'
    fc_hz: float = 5.8e9
    bandwidth_hz: float = 20e6
    n_subcarriers: int = 64
    cp_fraction: float = 0.25
    symbols_per_packet: int = 10      # first symbol of each packet is a pilot (preamble)
    n_symbols: int = 400
    tx_power_dbm: float = 10.0
    noise_figure_db: float = 7.0
    inr_db: float = -10.0             # interference-to-noise ratio of a co-channel interferer
    rician_scatter_db: float = -15.0  # scattered multipath power relative to |h_nominal|^2
    n_scatter_taps: int = 4
    phase_noise_linewidth_hz: float = 100.0
    iq_amp_imbalance_db: float = 0.2
    iq_phase_imbalance_deg: float = 1.0
    # known pilot tones in every OFDM data symbol for common-phase-error (CPE) tracking,
    # as in IEEE 802.11a/g; excluded from BER/EVM/throughput
    cpe_pilot_subcarriers: tuple = (11, 25, 39, 53)
    seed: int = 0

    @property
    def data_mask(self):
        n = len(self.subcarrier_freqs)
        m = np.ones(n, bool)
        if self.waveform == "ofdm":
            m[list(self.cpe_pilot_subcarriers)] = False
        return m

    @property
    def subcarrier_freqs(self):
        if self.waveform == "single_carrier":
            return np.array([self.fc_hz])
        df = self.bandwidth_hz / self.n_subcarriers
        return self.fc_hz + (np.arange(self.n_subcarriers) - self.n_subcarriers / 2) * df

    @property
    def symbol_time_s(self):
        if self.waveform == "single_carrier":
            return 1 / self.bandwidth_hz
        return (1 + self.cp_fraction) * self.n_subcarriers / self.bandwidth_hz

    @property
    def noise_power_w(self):
        return 1.380649e-23 * 290 * self.bandwidth_hz * 10 ** (self.noise_figure_db / 10)


def scatter_component(cfg: LinkConfig, ref_gain: float, rng) -> np.ndarray:
    """Block-fading scattered multipath (exponential PDP) on the subcarrier grid."""
    f = cfg.subcarrier_freqs - cfg.fc_hz
    delays = np.arange(cfg.n_scatter_taps) * 50e-9
    pdp = np.exp(-np.arange(cfg.n_scatter_taps) / 1.5)
    pdp /= pdp.sum()
    taps = np.sqrt(pdp / 2) * (rng.standard_normal(len(pdp)) + 1j * rng.standard_normal(len(pdp)))
    h = (taps[None, :] * np.exp(-2j * np.pi * f[:, None] * delays[None, :])).sum(1)
    return h * np.sqrt(ref_gain * 10 ** (cfg.rician_scatter_db / 10))


@dataclass
class LinkResult:
    t_s: np.ndarray
    snr_true_db: np.ndarray           # per symbol, using the true channel (genie SNR)
    sinr_true_db: np.ndarray
    evm_rms: dict = field(default_factory=dict)        # receiver -> per-symbol EVM (rms, linear)
    ber: dict = field(default_factory=dict)            # receiver -> per-symbol BER
    packet_error: dict = field(default_factory=dict)   # receiver -> per-packet bool
    capacity_bps_hz: np.ndarray = None
    channel_corr: np.ndarray = None
    cfg: LinkConfig = None

    def summary(self, receiver: str, evm_snr_threshold_db: float = 10.0) -> dict:
        cfg = self.cfg
        pe = self.packet_error[receiver]
        bits_per_sym = BITS[cfg.modulation] * int(cfg.data_mask.sum())
        data_syms = cfg.symbols_per_packet - 1
        pkt_t = cfg.symbols_per_packet * cfg.symbol_time_s
        evm = self.evm_rms[receiver]
        evm_snr = -20 * np.log10(np.maximum(evm, 1e-6))
        bad = evm_snr < evm_snr_threshold_db
        return {
            "receiver": receiver,
            "BER": float(np.mean(self.ber[receiver])),
            "PER": float(np.mean(pe)),
            "packet_loss": int(np.sum(pe)),
            "throughput_Mbps": float((1 - np.mean(pe)) * bits_per_sym * data_syms / pkt_t / 1e6),
            "EVM_rms_percent": float(100 * np.sqrt(np.mean(evm ** 2))),
            "interruption_s": float(np.sum(bad) * cfg.symbol_time_s),
            "min_evm_snr_db": float(np.min(evm_snr)),
            "mean_snr_db": float(np.mean(self.snr_true_db)),
            "mean_sinr_db": float(np.mean(self.sinr_true_db)),
            "mean_capacity_bps_hz": float(np.mean(self.capacity_bps_hz)),
            "min_channel_corr": float(np.min(self.channel_corr)),
        }


def _fit_pilot_ratio(r_p: np.ndarray, k_p: np.ndarray, nsc: int, deg: int) -> np.ndarray:
    """Least-squares polynomial (in subcarrier index) through complex ratios at the pilot
    tones, evaluated on all subcarriers (linear extrapolation at the band edges for deg=1)."""
    k = np.arange(nsc)
    c_re = np.polyfit(k_p, r_p.real, deg)
    c_im = np.polyfit(k_p, r_p.imag, deg)
    return np.polyval(c_re, k) + 1j * np.polyval(c_im, k)


def simulate_link(H_true: np.ndarray, cfg: LinkConfig, H_ai: np.ndarray | None = None,
                  side_info: dict | None = None, trackers: dict | None = None) -> LinkResult:
    """H_true: (n_symbols, n_sc) true channel.

    Side-information receivers (``H_ai`` -> receiver "ai_assisted"; ``side_info`` maps
    receiver name -> array): each array is a *predicted* channel trajectory (n_symbols, n_sc)
    of the RIS part; the receiver adds its change since the packet pilot to the pilot LS
    estimate, after aligning the change to the phase reference of that estimate (the estimate
    includes the oscillator phase at the pilot). The prediction can come from a learned
    surrogate or from a plain lookup table.

    Conventional tracking receivers without side information (``trackers`` maps receiver
    name -> spec dict with key ``kind``):
      * ``pilot_interp`` (``deg``=1): per data symbol, complex gain ratio at the in-band pilot
        tones relative to the packet LS estimate, polynomial fit across subcarriers. With
        ``side`` = name of a side_info entry, the ratio is applied on top of that
        prediction-corrected estimate (hybrid receiver).
      * ``rls`` (``lam``): per-subcarrier exponentially weighted LS (scalar RLS), updated
        with the known pilot symbol and with hard decisions on data symbols.
      * ``kalman`` (``q``): per-subcarrier constant-velocity Kalman filter (state: gain and
        its per-symbol drift), decision-directed; the prediction step extrapolates the drift
        (model-based channel prediction). ``q`` is the drift process-noise variance relative
        to the mean channel power.
    All non-genie receivers then apply the common-phase-error correction from the pilot tones.
    All receivers see identical received samples (same noise, phase noise, data), so
    per-packet outcomes can be compared pairwise.
    """
    side = dict(side_info or {})
    if H_ai is not None:
        side["ai_assisted"] = H_ai
    trackers = dict(trackers or {})
    rng = np.random.default_rng(cfg.seed)
    ns, nsc = H_true.shape
    p_tx = 1e-3 * 10 ** (cfg.tx_power_dbm / 10)
    n0 = cfg.noise_power_w / max(nsc, 1)                    # per subcarrier
    i0 = n0 * 10 ** (cfg.inr_db / 10)
    es = p_tx / max(nsc, 1)
    t = np.arange(ns) * cfg.symbol_time_s
    # impairments
    pn = np.cumsum(np.sqrt(2 * np.pi * cfg.phase_noise_linewidth_hz * cfg.symbol_time_s) * rng.standard_normal(ns))
    g_iq = 10 ** (cfg.iq_amp_imbalance_db / 20)
    ph_iq = np.deg2rad(cfg.iq_phase_imbalance_deg)
    mu_iq = 0.5 * (1 + g_iq * np.exp(-1j * ph_iq))
    nu_iq = 0.5 * (1 - g_iq * np.exp(1j * ph_iq))

    bps = BITS[cfg.modulation]
    pilot = modulate(rng.integers(0, 2, nsc * bps), cfg.modulation)
    res = LinkResult(t_s=t, snr_true_db=10 * np.log10(es * np.mean(np.abs(H_true) ** 2, 1) / n0),
                     sinr_true_db=10 * np.log10(es * np.mean(np.abs(H_true) ** 2, 1) / (n0 + i0)), cfg=cfg)
    res.capacity_bps_hz = np.mean(np.log2(1 + es * np.abs(H_true) ** 2 / (n0 + i0)), 1)
    h0 = H_true[0]
    res.channel_corr = np.abs(H_true @ h0.conj()) / (np.linalg.norm(H_true, axis=1) * np.linalg.norm(h0))
    receivers = ["genie", "conventional"] + list(side) + list(trackers)
    if len(set(receivers)) != len(receivers):
        raise ValueError(f"duplicate receiver names: {receivers}")
    for name, spec in trackers.items():
        if spec["kind"] not in ("pilot_interp", "rls", "kalman"):
            raise ValueError(f"unknown tracker kind {spec['kind']!r} for {name}")
        if spec.get("side") is not None and spec["side"] not in side:
            raise ValueError(f"tracker {name} refers to unknown side_info {spec['side']!r}")
    for r in receivers:
        res.evm_rms[r] = np.zeros(ns)
        res.ber[r] = np.full(ns, np.nan)
        res.packet_error[r] = []
    H_est = None
    pkt_err = {r: False for r in receivers}
    pilot_sym = 0
    dm = cfg.data_mask
    pm = ~dm
    k_p = np.flatnonzero(pm)
    rn = (n0 + i0) / es                                       # noise variance of y/(sqrt(es) x), |x|=1
    # tracker states (initialised at the first pilot)
    st = {}
    for s in range(ns):
        is_pilot = s % cfg.symbols_per_packet == 0
        bits = rng.integers(0, 2, nsc * bps)
        x = pilot if is_pilot else modulate(bits, cfg.modulation)
        noise = np.sqrt((n0 + i0) / 2) * (rng.standard_normal(nsc) + 1j * rng.standard_normal(nsc))
        y = np.sqrt(es) * H_true[s] * x * np.exp(1j * pn[s]) + noise
        y = mu_iq * y + nu_iq * np.conj(y[::-1] if cfg.waveform == "ofdm" else y)   # IQ imbalance (mirror)
        if is_pilot:
            if s > 0:
                for r in receivers:
                    res.packet_error[r].append(pkt_err[r])
            pkt_err = {r: False for r in receivers}
            H_est = y / (np.sqrt(es) * pilot)                 # LS estimate (includes noise + CPE)
            pilot_sym = s
            for name, spec in trackers.items():
                _tracker_update(st, name, spec, H_est, np.abs(pilot) ** 2, rn, s)
            for r in receivers:
                res.evm_rms[r][s] = np.nan
            continue
        dbits = bits.reshape(nsc, bps)[dm].ravel()
        for r in receivers:
            if r == "genie":
                Hh = np.sqrt(es) * H_true[s] * np.exp(1j * pn[s])
            elif r == "conventional":
                Hh = np.sqrt(es) * H_est
            elif r in side:
                Hh = np.sqrt(es) * (H_est + _aligned_change(H_est, side[r], s, pilot_sym))
            else:
                spec = trackers[r]
                if spec["kind"] == "pilot_interp":
                    base = H_est if spec.get("side") is None else \
                        H_est + _aligned_change(H_est, side[spec["side"]], s, pilot_sym)
                    ratio = y[pm] / (np.sqrt(es) * base[pm] * x[pm])
                    Hh = np.sqrt(es) * base * _fit_pilot_ratio(ratio, k_p, nsc, spec.get("deg", 1))
                else:
                    Hh = np.sqrt(es) * _tracker_predict(st, r, spec)
            if r != "genie" and pm.any():
                # common-phase-error correction from the known pilot tones
                Hh = Hh * np.exp(1j * np.angle(np.sum(y[pm] * np.conj(Hh[pm] * x[pm]))))
            xh = y / Hh
            res.evm_rms[r][s] = np.sqrt(np.mean(np.abs(xh[dm] - x[dm]) ** 2))
            bh = demodulate(xh[dm], cfg.modulation)
            nerr = int(np.sum(bh != dbits))
            res.ber[r][s] = nerr / dbits.size
            pkt_err[r] = pkt_err[r] or nerr > 0
            if r in trackers and trackers[r]["kind"] in ("rls", "kalman"):
                # decision-directed update: known pilot tones, hard decisions elsewhere
                xd = x.copy()
                xd[dm] = modulate(bh, cfg.modulation)
                _tracker_update(st, r, trackers[r], y / (np.sqrt(es) * xd), np.abs(xd) ** 2, rn, s)
    for r in receivers:
        res.packet_error[r].append(pkt_err[r])
        res.packet_error[r] = np.array(res.packet_error[r])
        m = np.isnan(res.evm_rms[r])
        res.evm_rms[r][m] = np.interp(np.flatnonzero(m), np.flatnonzero(~m), res.evm_rms[r][~m])
        res.ber[r] = res.ber[r][~np.isnan(res.ber[r])]
    return res


def _aligned_change(H_est: np.ndarray, P: np.ndarray, s: int, p: int) -> np.ndarray:
    """Predicted change P[s] - P[p], rotated to the phase reference of the pilot estimate.

    The LS estimate H_est carries the receiver's oscillator phase at the pilot symbol; the
    prediction P has no such phase, so its change is aligned to H_est (common-phase LS fit
    between H_est and P[p]) before it is added."""
    rot = np.exp(1j * np.angle(np.sum(H_est * np.conj(P[p]))))
    return rot * (P[s] - P[p])


def _tracker_predict(st: dict, name: str, spec: dict) -> np.ndarray:
    """Channel estimate used to equalise the current symbol (causal: before its update)."""
    s = st[name]
    if spec["kind"] == "rls":
        return s["P"] / s["R"]
    # constant-velocity Kalman: time update (prediction) h <- h + v
    F = np.array([[1.0, 1.0], [0.0, 1.0]])
    s["m"] = np.stack([s["m"][0] + s["m"][1], s["m"][1]])
    s["S"] = np.einsum("ij,jkn,lk->iln", F, s["S"], F) + s["Q"][:, :, None]
    s["predicted"] = True
    return s["m"][0]


def _tracker_update(st: dict, name: str, spec: dict, z: np.ndarray, w: np.ndarray, rn: float, sym: int):
    """Measurement update with z = y / (sqrt(es) x) (per subcarrier), weight w = |x|^2."""
    if name not in st:                                       # initialise at the first pilot
        if spec["kind"] == "rls":
            st[name] = {"P": z * w, "R": w.astype(float)}
        else:
            p = float(np.mean(np.abs(z) ** 2))
            q = spec.get("q", 1e-3) * p
            Q = q * np.array([[1 / 3, 1 / 2], [1 / 2, 1.0]])
            S0 = np.zeros((2, 2, z.size))
            S0[0, 0] = rn
            S0[1, 1] = q
            st[name] = {"m": np.stack([z, np.zeros_like(z)]), "S": S0, "Q": Q, "predicted": True}
        return
    s = st[name]
    if spec["kind"] == "rls":
        lam = spec.get("lam", 0.7)
        s["P"] = lam * s["P"] + z * w
        s["R"] = lam * s["R"] + w
        return
    if not s.get("predicted", False):                        # pilot symbol: predict first
        _tracker_predict(st, name, spec)
    Rm = rn / np.maximum(w, 1e-12)
    S = s["S"]
    innov_var = S[0, 0] + Rm
    K = S[:, 0, :] / innov_var                               # (2, n_sc)
    s["m"] = s["m"] + K * (z - s["m"][0])
    s["S"] = S - K[:, None, :] * S[0][None, :, :]
    s["predicted"] = False
