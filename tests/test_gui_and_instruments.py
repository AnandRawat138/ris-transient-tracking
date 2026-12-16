import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def test_main_window_builds_all_tabs():
    from PyQt6.QtWidgets import QApplication

    from ris.application.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    w = MainWindow()
    assert w.tabs.count() == 12
    for i in range(w.tabs.count()):
        w.tabs.setCurrentIndex(i)
        app.processEvents()
    w.close()


def test_demo_vna_is_labelled_and_repeatability(tmp_path):
    from ris.instrumentation.vna import DemoVNA, SweepSettings, export_measurements, repeatability

    f = np.linspace(3e9, 8e9, 51)
    v = DemoVNA({"A": (f, 0.8 * np.exp(1j * f / 1e9))}, noise_std=0.01)
    v.configure(SweepSettings(n_points=51))
    ms = [v.measure("A") for _ in range(10)]
    assert all(m.demo and m.source == "software_test" for m in ms)
    r = repeatability(ms)
    assert r["sources"] == ["software_test"]
    assert np.all(r["U_mag"] > 0) and np.all(r["U_mag"] < 0.05)
    export_measurements(ms, tmp_path / "m.csv")
    assert "software_test" in (tmp_path / "m.csv").read_text()


def test_calibration_registry(tmp_path):
    from datetime import datetime, timedelta, timezone

    from ris.instrumentation.vna import CalibrationRecord, CalibrationRegistry

    reg = CalibrationRegistry(tmp_path / "cal.json")
    old = (datetime.now(timezone.utc) - timedelta(hours=30)).isoformat()
    reg.add(CalibrationRecord("c1", old, "SOLT 1-port", "kit", "op", 3e9, 8e9))
    assert reg.latest_valid() is None
    reg.add(CalibrationRecord("c2", datetime.now(timezone.utc).isoformat(), "SOLT 1-port", "kit", "op", 3e9, 8e9))
    assert reg.latest_valid().cal_id == "c2"
    with pytest.raises(ValueError):
        reg.add(CalibrationRecord("c2", old, "x", "k", "o", 1, 2))


def test_sweep_settings_validation():
    from ris.instrumentation.vna import SweepSettings

    with pytest.raises(ValueError):
        SweepSettings(f_start_hz=5e9, f_stop_hz=4e9).validate()
