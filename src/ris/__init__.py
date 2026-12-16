"""AI-Multifunctional-RIS research framework.

Sub-packages
------------
electromagnetic   analytical surface models (equivalent circuit, Fresnel layers)
simulation        openEMS runner, PyAEDT/HFSS script generator, import/provenance
dataset           schema, validation, versioning, grouped splitting
machine_learning  conventional surrogate baselines
physics_informed  physics-constrained neural surrogate with uncertainty
communication     link-level simulation (BPSK/QPSK/QAM/OFDM) through the RIS channel
characterization  state-transition (transient) modelling and history logging
instrumentation   VNA / SDR interfaces (pyvisa) with clearly-labelled demo mode
visualization     IEEE-style figure helpers
application       PyQt6 research GUI
"""
__version__ = "0.1.0"
