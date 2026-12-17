"""Training/signalling overhead and per-symbol computational cost of the receivers.

Counts complex multiply-accumulates (CMAC; a complex division counted as one) per OFDM data
symbol for the channel-estimation step only; equalisation (one division per subcarrier) and
the common-phase-error correction are the same for every receiver and are left out.
Values follow from the link configuration (LinkConfig) and the E6 scenario; nothing is fitted.

Output: results/metrics/overhead.json
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from ris.communication.link import LinkConfig  # noqa: E402

N_EL = 256           # 16 x 16 surface
N_STATES = 16        # sweep states known to the receiver's lookup table
TAU_S = 5e-6
SKEW_S = 0.5e-6


def main():
    cfg = LinkConfig()
    nsc = cfg.n_subcarriers
    npil = len(cfg.cpe_pilot_subcarriers)
    ts = cfg.symbol_time_s
    n_tr = math.ceil((5 * TAU_S + SKEW_S) / ts)                 # symbols spanned by the transition
    cost = {
        "conventional": 0,
        "pilot_interp": npil + 2 * npil + 2 * nsc,                 # ratios, 2-parameter LS fit, evaluate + apply
        "rls": 3 * nsc,                                            # P, R updates and division
        "kalman": 12 * nsc,                                        # 2-state predict + update per subcarrier
        "schedule_lut_online": 2 * nsc,                            # phase alignment + add stored change
        "hybrid_online": 2 * nsc + npil + 2 * npil + 2 * nsc,
    }
    pre = N_EL * nsc * (n_tr + 1)                                  # sum_n a_n Gamma(C_n(t)) over the transition
    pcnn_us = json.loads((REPO / "results/metrics/E8_timing_clean.json").read_text())["models"]["PCNN (full)"][
        "infer_per_point_us"]
    out = {
        "n_subcarriers": nsc, "n_pilot_tones": npil, "symbol_time_us": ts * 1e6,
        "pilot_tone_fraction_pct": 100 * npil / nsc,
        "preamble_fraction_pct": 100 / cfg.symbols_per_packet,
        "extra_pilot_overhead_pct": 0.0,
        "transition_symbols": n_tr,
        "cmac_per_symbol": cost,
        "schedule_precompute_cmac": pre,
        "schedule_precompute_per_symbol_cmac": pre / n_tr,
        "lut_entries_complex": N_STATES * nsc,
        "pcnn_points_per_transition": N_EL * (n_tr + 1) * nsc,
        "pcnn_time_per_transition_ms": N_EL * (n_tr + 1) * nsc * pcnn_us / 1e3,
        "pcnn_infer_per_point_us": pcnn_us,
        "schedule_message_bits": N_EL * math.ceil(math.log2(N_STATES)) + 32,
        "cascaded_coeffs_complex": N_EL * nsc,
        "cascaded_training_symbols_min": N_EL + 1,
        "cascaded_training_time_us": (N_EL + 1) * ts * 1e6,
        "transition_time_us": (5 * TAU_S + SKEW_S) * 1e6,
    }
    (REPO / "results/metrics/overhead.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
