import json

import numpy as np
import pandas as pd
import pytest

from ris.dataset.build import check_schema, dataset_hash
from ris.dataset.split import assert_no_leakage, grouped_split, holdout_split
from ris.dataset.validation import quality_report
from ris.simulation import formats
from ris.simulation.distributed import export_hfss_job, import_solver_results, validate_spectrum
from ris.simulation.openems_unitcell import UnitCellSpec


def test_schema_ok(software_test_frame):
    assert check_schema(software_test_frame) == []


def test_schema_rejects_unknown_source(software_test_frame):
    df = software_test_frame.copy()
    df.loc[0, "source"] = "made_up"
    assert any("unknown source" in i for i in check_schema(df))


def test_quality_report_flags_duplicates_and_passivity(software_test_frame):
    df = pd.concat([software_test_frame, software_test_frame.iloc[:3]])
    df.iloc[-1, df.columns.get_loc("gamma_amp")] = 1.5
    rep = quality_report(df)
    assert rep["duplicate_keys"] == 3
    assert rep["passivity_violations"] >= 1
    assert not rep["passed"]


def test_grouped_split_no_leakage(software_test_frame):
    sp = grouped_split(software_test_frame, seed=1)
    assert_no_leakage(software_test_frame, sp)
    assert sum(len(v) for v in sp.values()) == len(software_test_frame)


def test_leakage_detector_fires(software_test_frame):
    idx = np.arange(len(software_test_frame))
    with pytest.raises(AssertionError):
        assert_no_leakage(software_test_frame, {"train": idx[:100], "test": idx[50:150]})


def test_holdout_split(software_test_frame):
    mask = (software_test_frame["C_pF"] > 1.0).to_numpy()
    sp = holdout_split(software_test_frame, mask)
    assert_no_leakage(software_test_frame, sp)
    assert (software_test_frame.iloc[sp["train"]]["C_pF"] <= 1.0).all()


def test_hash_is_order_independent(software_test_frame):
    a = dataset_hash(software_test_frame)
    b = dataset_hash(software_test_frame.sample(frac=1, random_state=3))
    assert a == b


def test_touchstone_roundtrip(tmp_path):
    f = np.linspace(3e9, 8e9, 11)
    g = 0.5 * np.exp(1j * np.linspace(0, 3, 11))
    t = 0.3 * np.exp(-1j * np.linspace(0, 1, 11))
    p = tmp_path / "x.s2p"
    formats.write_touchstone(p, f, g, t, comment="unit test")
    r = formats.read_touchstone(p).frame
    assert np.allclose(r["gamma_re"] + 1j * r["gamma_im"], g, atol=1e-8)
    assert np.allclose(r["T_re"] + 1j * r["T_im"], t, atol=1e-8)


def test_csv_db_deg_import(tmp_path):
    p = tmp_path / "cst.csv"
    pd.DataFrame({"Frequency [GHz]": [5.0, 6.0], "dB(S11)": [-6.0206, 0.0], "ang_deg(S11)": [90.0, 180.0]}).to_csv(p, index=False)
    r = formats.read_csv_export(p).frame
    assert np.allclose(r["freq_hz"], [5e9, 6e9])
    assert np.allclose(r["gamma_re"] + 1j * r["gamma_im"], [0.5j, -1], atol=1e-4)


def test_hdf5_roundtrip(tmp_path, software_test_frame):
    p = tmp_path / "d.h5"
    formats.write_hdf5(p, software_test_frame, {"note": "test"})
    r = formats.read_hdf5(p)
    assert r.provenance["note"] == "test"
    assert np.allclose(r.frame["gamma_re"], software_test_frame["gamma_re"])


def test_validate_spectrum():
    f = np.linspace(1, 2, 5)
    assert validate_spectrum(f, np.full(5, 0.5)) == []
    assert validate_spectrum(f, np.full(5, 1.2))
    assert validate_spectrum(f[::-1], np.full(5, 0.5))


def test_import_rejects_active_data(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    f = np.linspace(3e9, 8e9, 5)
    formats.write_touchstone(src / "good.s1p", f, 0.9 * np.ones(5))
    formats.write_touchstone(src / "bad.s1p", f, 1.3 * np.ones(5))
    rep = import_solver_results(src, "external", tmp_path / "dest")
    assert [i["file"] for i in rep["imported"]] == ["good.s1p"]
    assert rep["rejected"][0]["file"] == "bad.s1p"


def test_hfss_job_export(tmp_path):
    specs = [UnitCellSpec(C_pF=0.5, polarization="y"), UnitCellSpec(C_pF=0.5, polarization="x"),
             UnitCellSpec(C_pF=1.0)]
    p = export_hfss_job(specs, {"f_min_hz": 3e9, "f_max_hz": 8e9, "n_points": 11}, tmp_path)
    job = json.loads(p.read_text())
    assert len(job["runs"]) == 2          # polarisations merged (2 Floquet modes)
    assert (tmp_path / "hfss_unitcell_pyaedt.py").exists()


def test_unitcell_spec_validation():
    with pytest.raises(ValueError):
        UnitCellSpec(polarization="z").validate()
    with pytest.raises(ValueError):
        UnitCellSpec(patch_mm=13).validate()
