"""Software-defined-radio interface (INTERFACE ONLY -- not implemented for hardware).

No SDR is available on the development workstation, so no driver is claimed to work.
A hardware backend (e.g. SoapySDR, UHD for USRP, pyadi-iio for ADALM-Pluto) must
implement ``SDRBackend``. ``LinkLoopbackDemo`` runs the link simulator and returns
SIMULATED SOFTWARE-TEST results through the same interface so that the GUI can be
exercised.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class SDRBackend(ABC):
    @abstractmethod
    def configure(self, fc_hz: float, fs_hz: float, gain_db: float): ...

    @abstractmethod
    def transmit(self, iq: np.ndarray): ...

    @abstractmethod
    def receive(self, n_samples: int) -> np.ndarray: ...

    @abstractmethod
    def timestamp(self) -> float: ...


class LinkLoopbackDemo:
    """Returns per-symbol EVM/BER from ris.communication.link.simulate_link.
    Every result dict carries source='software_test', demo=True."""

    def __init__(self, H: np.ndarray, cfg):
        self.H, self.cfg = H, cfg

    def run(self) -> dict:
        from ris.communication.link import simulate_link

        r = simulate_link(self.H, self.cfg)
        s = r.summary("conventional")
        s.update({"source": "software_test", "demo": True,
                  "note": "SIMULATED SOFTWARE-TEST DATA - not an SDR measurement"})
        return s
