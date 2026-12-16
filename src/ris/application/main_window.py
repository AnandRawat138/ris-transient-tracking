"""PyQt6 research application for the AI-Multifunctional-RIS framework.

Long-running jobs (simulations, training, experiments) are executed as subprocesses
running the same scripts as the command line (experiments/*.py), so GUI and CLI
results are identical and reproducible. Demo/software-test data are visibly labelled.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PyQt6.QtCore import QProcess, Qt
from PyQt6.QtGui import QAction, QPixmap
from PyQt6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
                             QHBoxLayout, QLabel, QLineEdit, QListWidget, QMainWindow, QMessageBox, QPlainTextEdit,
                             QPushButton, QScrollArea, QSlider, QSplitter, QTableWidget, QTableWidgetItem, QTabWidget,
                             QVBoxLayout, QWidget)

REPO = Path(__file__).resolve().parents[3]
PY = sys.executable
DEMO_BANNER = "DEMONSTRATION MODE - SIMULATED SOFTWARE-TEST DATA, NOT MEASUREMENTS"


def read_json(p: Path, default=None):
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return default


class Plot(QWidget):
    def __init__(self, nrows=1, ncols=1):
        super().__init__()
        self.fig = Figure(figsize=(6, 3.5), tight_layout=True)
        self.canvas = FigureCanvasQTAgg(self.fig)
        lay = QVBoxLayout(self)
        lay.addWidget(NavigationToolbar2QT(self.canvas, self))
        lay.addWidget(self.canvas)
        self.axes = [self.fig.add_subplot(nrows, ncols, i + 1) for i in range(nrows * ncols)]

    def clear(self):
        for a in self.axes:
            a.clear()

    def draw(self):
        self.canvas.draw_idle()


def table_from_frame(df: pd.DataFrame, max_rows=500) -> QTableWidget:
    t = QTableWidget()
    fill_table(t, df, max_rows)
    return t


def fill_table(t: QTableWidget, df: pd.DataFrame, max_rows=500):
    d = df.head(max_rows)
    t.setRowCount(len(d))
    t.setColumnCount(len(d.columns))
    t.setHorizontalHeaderLabels([str(c) for c in d.columns])
    for i, row in enumerate(d.itertuples(index=False)):
        for j, v in enumerate(row):
            t.setItem(i, j, QTableWidgetItem(f"{v:.4g}" if isinstance(v, float) else str(v)))
    t.resizeColumnsToContents()


class JobRunner(QWidget):
    """Runs experiment scripts as subprocesses and streams their output."""

    def __init__(self):
        super().__init__()
        self.out = QPlainTextEdit(readOnly=True)
        self.out.setMaximumBlockCount(5000)
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("Job log"))
        lay.addWidget(self.out)
        self.proc = None

    def run(self, script: str, *args, on_done=None):
        if self.proc and self.proc.state() != QProcess.ProcessState.NotRunning:
            QMessageBox.warning(self, "Busy", "A job is already running.")
            return
        self.proc = QProcess(self)
        self.proc.setWorkingDirectory(str(REPO))
        self.proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self.proc.readyReadStandardOutput.connect(
            lambda: self.out.appendPlainText(bytes(self.proc.readAllStandardOutput()).decode(errors="replace").rstrip()))
        self.proc.finished.connect(lambda code, _s: (self.out.appendPlainText(f"--- finished, exit code {code}"),
                                                     on_done() if on_done else None))
        self.out.appendPlainText(f"$ python {script} {' '.join(args)}")
        self.proc.start(PY, [str(REPO / script), *args])


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AI-Multifunctional-RIS research application")
        self.resize(1400, 900)
        self.jobs = JobRunner()
        self.demo = QCheckBox("Demonstration mode (software-test data)")
        self.demo.setChecked(False)
        self.tabs = QTabWidget()
        split = QSplitter(Qt.Orientation.Vertical)
        split.addWidget(self.tabs)
        split.addWidget(self.jobs)
        split.setSizes([700, 200])
        self.setCentralWidget(split)
        self.df = None
        builders = [("Dashboard", self.tab_dashboard), ("Surface state", self.tab_surface), ("Dataset", self.tab_dataset),
                    ("Simulation", self.tab_simulation), ("Training", self.tab_training),
                    ("Model comparison", self.tab_comparison), ("Dynamic response", self.tab_dynamic),
                    ("Communication", self.tab_comms), ("Experimental", self.tab_experimental),
                    ("Statistics", self.tab_stats), ("Figures", self.tab_figures),
                    ("Settings", self.tab_settings)]
        for name, b in builders:
            w = QWidget()
            try:
                b(w)
            except Exception as exc:          # a missing result must not crash the GUI
                QVBoxLayout(w).addWidget(QLabel(f"Not available yet: {exc!r}"))
            self.tabs.addTab(w, name)
        act = QAction("Reload results", self)
        act.triggered.connect(self.reload)
        self.menuBar().addAction(act)
        self.statusBar().showMessage(f"Repository: {REPO}")

    # ------------------------------------------------------------------ helpers
    def dataset(self):
        if self.df is None:
            sys.path.insert(0, str(REPO / "src"))
            from ris.dataset.build import load_processed
            self.df = load_processed(REPO / "data/processed", "openems_v1")
        return self.df

    def reload(self):
        self.df = None
        i = self.tabs.currentIndex()
        self.close()
        w = MainWindow()
        w.show()
        w.tabs.setCurrentIndex(i)
        QApplication.instance()._win = w

    # ------------------------------------------------------------------ tabs
    def tab_dashboard(self, w):
        lay = QVBoxLayout(w)
        sys.path.insert(0, str(REPO / "src"))
        from ris.simulation.openems_unitcell import openems_available
        import torch
        ok, msg = openems_available()
        hw = {"torch": torch.__version__, "CUDA available to torch": torch.cuda.is_available(),
              "GPU name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none visible to torch",
              "openEMS": msg}
        card = read_json(REPO / "data/processed/openems_v1.card.json", {})
        q = read_json(REPO / "results/metrics/dataset_quality.json", {})
        status = read_json(REPO / "results/experiment_status.json", {})
        txt = "<h3>Environment</h3>" + "".join(f"<b>{k}</b>: {v}<br>" for k, v in hw.items())
        txt += "<h3>Dataset</h3>" + (f"{card.get('n_states')} states, {card.get('n_records')} records, hash "
                                     f"{card.get('content_hash')}, QC passed: {q.get('passed')}" if card else "not built")
        txt += "<h3>Experiments</h3>" + "".join(f"<b>{k}</b>: {v}<br>" for k, v in status.items())
        lab = QLabel(txt)
        lab.setWordWrap(True)
        lab.setTextFormat(Qt.TextFormat.RichText)
        sa = QScrollArea()
        sa.setWidget(lab)
        sa.setWidgetResizable(True)
        lay.addWidget(sa)

    def tab_surface(self, w):
        lay = QVBoxLayout(w)
        s = read_json(REPO / "results/metrics/dynamic/summary.json", {})
        sc = s.get("E6_scenario")
        self.surf_plot = Plot(1, 2)
        lay.addWidget(QLabel("Element capacitance maps of the predefined configurations (16 x 16, from E6)."))
        self.surf_slider = QSlider(Qt.Orientation.Horizontal)
        self.surf_slider.setRange(0, 100)
        lay.addWidget(self.surf_plot)
        lay.addWidget(QLabel("Transition progress (modelled first-order bias response, nominal tau)"))
        lay.addWidget(self.surf_slider)
        hist = REPO / "results/logs/state_history_simulation.csv"
        if hist.exists():
            lay.addWidget(QLabel("Timestamped surface-state history"))
            lay.addWidget(table_from_frame(pd.read_csv(hist).drop(columns=["payload_json"])))
        if not sc:
            raise RuntimeError("run experiments/exp_dynamic_comms.py first")
        CA, CB = np.array(sc["CA"]).reshape(16, 16), np.array(sc["CB"]).reshape(16, 16)

        def upd(v):
            x = v / 100
            Ct = np.exp(np.log(CB) + (np.log(CA) - np.log(CB)) * np.exp(-5 * x))
            self.surf_plot.clear()
            for ax, M, t in zip(self.surf_plot.axes, (CA, Ct), ("config A", f"during transition ({v}% of 5 tau)")):
                im = ax.imshow(M.T, origin="lower", cmap="viridis", norm=__import__("matplotlib").colors.LogNorm(0.15, 2.5))
                ax.set_title(t)
            self.surf_plot.draw()
        self.surf_slider.valueChanged.connect(upd)
        upd(0)

    def tab_dataset(self, w):
        lay = QVBoxLayout(w)
        row = QHBoxLayout()
        b_imp = QPushButton("Import solver results (folder)...")
        b_build = QPushButton("Rebuild processed dataset")
        row.addWidget(b_imp)
        row.addWidget(b_build)
        lay.addLayout(row)
        b_build.clicked.connect(lambda: self.jobs.run("experiments/build_dataset.py"))

        def do_import():
            d = QFileDialog.getExistingDirectory(self, "Folder with Touchstone/CSV/HDF5/JSON/NPZ")
            if not d:
                return
            from ris.simulation.distributed import import_solver_results
            rep = import_solver_results(Path(d), "external", REPO / "data/simulation")
            QMessageBox.information(self, "Import report", f"imported {len(rep['imported'])}, rejected "
                                    f"{len(rep['rejected'])}\n" + json.dumps(rep["rejected"], indent=1)[:2000])
        b_imp.clicked.connect(do_import)
        q = read_json(REPO / "results/metrics/dataset_quality.json", {})
        lay.addWidget(QLabel("Quality report: " + json.dumps({k: v for k, v in q.items() if k != "dataset_card"})[:600]))
        st = self.dataset().groupby("state_id").first().reset_index()[
            ["state_id", "source", "variant", "polarization", "patch_mm", "C_pF", "R_ohm", "solver"]]
        lay.addWidget(table_from_frame(st))

    def tab_simulation(self, w):
        lay = QVBoxLayout(w)
        from ris.simulation.openems_unitcell import openems_available
        ok, msg = openems_available()
        lay.addWidget(QLabel(f"openEMS: {msg}"))
        for label, script in [("Validate openEMS vs analytical solutions", "experiments/validate_openems.py"),
                              ("Mesh convergence study", "experiments/mesh_convergence.py"),
                              ("Run / resume full-wave sweep", "experiments/run_openems_sweep.py"),
                              ("Run mid-point states", "experiments/run_midpoint_states.py")]:
            b = QPushButton(label)
            b.clicked.connect(lambda _=False, s=script: self.jobs.run(s))
            lay.addWidget(b)
        b = QPushButton("Export HFSS (PyAEDT) job for the simulation workstation...")

        def exp():
            d = QFileDialog.getExistingDirectory(self, "Output folder")
            if d:
                import yaml
                sys.path.insert(0, str(REPO / "experiments"))
                from run_openems_sweep import build_specs
                from ris.simulation.distributed import export_hfss_job
                cfg = yaml.safe_load((REPO / "configs/unit_cell.yaml").read_text())
                p = export_hfss_job([s for _, s in build_specs(cfg)], cfg["frequency"], Path(d))
                QMessageBox.information(self, "HFSS job", f"Written {p}\nRun on the HFSS workstation:\n"
                                        "python hfss_unitcell_pyaedt.py --job hfss_job.json --out hfss_results\n"
                                        "(script NOT executed on this workstation)")
        b.clicked.connect(exp)
        lay.addWidget(b)
        val = read_json(REPO / "results/metrics/openems_validation.json", {})
        lay.addWidget(QLabel("Validation: " + json.dumps(val.get("cases", {}), indent=0)[:800]))
        lay.addStretch()

    def tab_training(self, w):
        lay = QVBoxLayout(w)
        f = QFormLayout()
        self.exp_sel = QComboBox()
        self.exp_sel.addItems(["E1,E9 (comparison + UQ)", "E3 (data efficiency)", "E4 (generalisation)", "E7 (robustness)",
                               "all"])
        self.quick = QCheckBox("quick mode (software check only; results not for reporting)")
        f.addRow("Experiment", self.exp_sel)
        f.addRow(self.quick)
        lay.addLayout(f)
        b = QPushButton("Train / run")

        def go():
            sel = self.exp_sel.currentText().split(" ")[0]
            only = "E1,E9,E3,E4,E7" if sel == "all" else sel
            args = ["--only", only] + (["--quick"] if self.quick.isChecked() else [])
            self.jobs.run("experiments/exp_surrogates.py", *args)
        b.clicked.connect(go)
        lay.addWidget(b)
        b2 = QPushButton("Run dynamic / communication experiments (E5, E6, E10, fault detection)")
        b2.clicked.connect(lambda: self.jobs.run("experiments/exp_dynamic_comms.py"))
        lay.addWidget(b2)
        hw = read_json(REPO / "results/metrics/surrogates/hardware.json", {})
        lay.addWidget(QLabel(f"Last run hardware: {hw}"))
        lay.addStretch()

    def tab_comparison(self, w):
        lay = QVBoxLayout(w)
        runs = pd.DataFrame(read_json(REPO / "results/metrics/surrogates/E1_model_comparison.json")["runs"])
        agg = runs.groupby("model")[["RMSE", "complex_gamma_MAE", "circ_phase_MAE_deg", "R2_gamma", "train_time_s",
                                     "latency_per_sample_us", "passivity_violation_rate"]].agg(["mean", "std"])
        agg.columns = [" ".join(c) for c in agg.columns]
        lay.addWidget(table_from_frame(agg.reset_index().sort_values("RMSE mean")))
        p = Plot()
        o = runs.groupby("model").RMSE.mean().sort_values().index
        p.axes[0].boxplot([runs[runs.model == m].RMSE for m in o], orientation="horizontal", tick_labels=o)
        p.axes[0].set_xscale("log")
        p.axes[0].set_xlabel("test RMSE (5 grouped splits)")
        lay.addWidget(p)

    def tab_dynamic(self, w):
        lay = QVBoxLayout(w)
        rd = pd.read_csv(REPO / "results/tables/em_ringdown.csv")
        p = Plot(1, 2)
        for pol, g in rd.groupby("pol"):
            p.axes[0].scatter(g.C_pF, g.ringdown_40dB_s * 1e9, s=6, label=f"{pol}-pol")
        p.axes[0].set_xscale("log")
        p.axes[0].set_xlabel("C (pF)")
        p.axes[0].set_ylabel("FDTD ring-down to -40 dB (ns)")
        p.axes[0].legend()
        tau = QDoubleSpinBox(minimum=0.1, maximum=200, value=5.0, suffix=" us")
        from ris.characterization.transient import TransitionModel

        def upd():
            t = np.linspace(0, 10 * tau.value() * 1e-6, 400)
            Ct = TransitionModel(tau_s=tau.value() * 1e-6).capacitance_trajectories(np.full(8, 0.2), np.full(8, 2.0), t)
            p.axes[1].clear()
            p.axes[1].plot(t * 1e6, Ct.T, lw=0.8)
            p.axes[1].set_yscale("log")
            p.axes[1].set_xlabel("time (us)")
            p.axes[1].set_title("MODELLED bias transition (tau is an assumption)")
            p.draw()
        tau.valueChanged.connect(upd)
        upd()
        row = QHBoxLayout()
        row.addWidget(QLabel("bias time constant"))
        row.addWidget(tau)
        row.addStretch()
        lay.addLayout(row)
        lay.addWidget(p)
        s = read_json(REPO / "results/metrics/dynamic/summary.json", {})
        lay.addWidget(QLabel("Quasi-static check: " + json.dumps(s.get("E5_quasi_static_check"))
                             + "\nlog-C interpolation: " + json.dumps(s.get("E5_interpolation"))))

    def tab_comms(self, w):
        lay = QVBoxLayout(w)
        tr = np.load(REPO / "results/metrics/dynamic/E6_traces_QPSK.npz")
        sel = QListWidget()
        sel.addItems([k for k in tr.files if k != "t0"])
        sel.setSelectionMode(QListWidget.SelectionMode.MultiSelection)
        p = Plot(2, 1)

        def upd():
            p.clear()
            for it in sel.selectedItems():
                t, evm, snr, corr = tr[it.text()]
                p.axes[0].plot(t * 1e6, 100 * evm, lw=0.8, label=it.text()[:45])
                p.axes[1].plot(t * 1e6, snr, lw=0.8)
            for a in p.axes:
                a.axvline(float(tr["t0"]) * 1e6, color="k", ls=":")
            p.axes[0].set_yscale("log")
            p.axes[0].set_ylabel("EVM (%)")
            p.axes[1].set_ylabel("true-channel SNR (dB)")
            p.axes[1].set_xlabel("time (us)")
            p.axes[0].legend(fontsize=6)
            p.draw()
        sel.itemSelectionChanged.connect(upd)
        h = QHBoxLayout()
        h.addWidget(sel, 1)
        h.addWidget(p, 3)
        lay.addLayout(h)
        s = pd.DataFrame(read_json(REPO / "results/metrics/dynamic/summary.json")["E6_summary"])
        cols = ["scenario", "receiver", "BER", "PER", "throughput_Mbps", "EVM_before_percent", "EVM_during_percent",
                "EVM_after_percent", "interruption_s", "mean_sinr_db"]
        lay.addWidget(table_from_frame(s[[c for c in cols if c in s]]))

    def tab_experimental(self, w):
        lay = QVBoxLayout(w)
        self.banner = QLabel("")
        self.banner.setStyleSheet("color: white; background: #D55E00; font-weight: bold; padding: 4px")
        lay.addWidget(self.banner)
        lay.addWidget(self.demo)
        f = QFormLayout()
        res = QLineEdit("TCPIP0::192.168.0.10::inst0::INSTR")
        prof = QComboBox()
        prof.addItems(["keysight_pna", "rs_znb"])
        f.addRow("VISA resource", res)
        f.addRow("SCPI profile (verify vs manual)", prof)
        lay.addLayout(f)
        out = QPlainTextEdit(readOnly=True)
        p = Plot()
        from ris.instrumentation.vna import DemoVNA, SweepSettings, VNA, repeatability

        def instr():
            if self.demo.isChecked():
                df = self.dataset()
                d = df[(df.patch_mm == 10) & (df.R_ohm == 2.5) & (df.variant == "reflective") & (df.polarization == "y")]
                spectra = {f"C={c:.3f}pF": (g.freq_hz.to_numpy(), (g.gamma_re + 1j * g.gamma_im).to_numpy())
                           for c, g in d.sort_values("freq_hz").groupby("C_pF")}
                return DemoVNA(spectra)
            return VNA(res.text(), prof.currentText())

        def upd_banner():
            self.banner.setText(DEMO_BANNER if self.demo.isChecked() else "Hardware mode (driver untested on hardware)")
        self.demo.stateChanged.connect(upd_banner)
        upd_banner()

        def test():
            out.appendPlainText(json.dumps(instr().check_connection()))

        def meas():
            v = instr()
            v.configure(SweepSettings())
            label = next(iter(v.spectra)) if isinstance(v, DemoVNA) else "manual"
            ms = [v.measure(label) for _ in range(5)]
            r = repeatability(ms)
            p.clear()
            p.axes[0].plot(r["freq_hz"] / 1e9, np.abs(r["mean"]), label=f"mean of {r['n']} sweeps ({r['sources']})")
            p.axes[0].fill_between(r["freq_hz"] / 1e9, np.abs(r["mean"]) - r["U_mag"], np.abs(r["mean"]) + r["U_mag"],
                                   alpha=0.3, label="U (k=2), Type A")
            p.axes[0].set_title(DEMO_BANNER if ms[0].demo else "measurement")
            p.axes[0].legend(fontsize=7)
            p.draw()
            out.appendPlainText(f"max sweep-to-sweep deviation {r['max_sweep_to_sweep_dev']:.4g}")
        b1, b2 = QPushButton("Connection test"), QPushButton("Measure 5 repeated sweeps + repeatability")
        b1.clicked.connect(test)
        b2.clicked.connect(meas)
        lay.addWidget(b1)
        lay.addWidget(b2)
        lay.addWidget(p)
        lay.addWidget(out)
        chk = REPO / "documentation/experimental_validation_checklist.md"
        lay.addWidget(QLabel(f"Experimental checklist: {chk}"))

    def tab_stats(self, w):
        lay = QVBoxLayout(w)
        s = read_json(REPO / "results/metrics/E11_statistics.json")
        lay.addWidget(QLabel(s["note"]))
        lay.addWidget(table_from_frame(pd.DataFrame([{k: v for k, v in c.items() if k != "per_state_seed0"}
                                                     for c in s["comparisons"]])))

    def tab_figures(self, w):
        lay = QHBoxLayout(w)
        lst = QListWidget()
        figs = sorted((REPO / "results/figures").glob("*.png"))
        lst.addItems([f.name for f in figs])
        img = QLabel("select a figure")
        img.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sa = QScrollArea()
        sa.setWidget(img)
        sa.setWidgetResizable(True)
        lst.currentTextChanged.connect(lambda n: img.setPixmap(QPixmap(str(REPO / "results/figures" / n)).scaledToWidth(1000)))
        v = QVBoxLayout()
        v.addWidget(lst)
        b = QPushButton("Regenerate all figures")
        b.clicked.connect(lambda: self.jobs.run("experiments/make_figures.py"))
        v.addWidget(b)
        lay.addLayout(v, 1)
        lay.addWidget(sa, 4)


    def tab_settings(self, w):
        lay = QFormLayout(w)
        import yaml
        cfg = yaml.safe_load((REPO / "configs/solvers.yaml").read_text())
        path = QLineEdit(cfg["openems"]["install_path"])
        dev = QComboBox()
        dev.addItems(["auto", "cpu", "cuda"])
        lay.addRow("openEMS install path (matching DLL build)", path)
        lay.addRow("Compute device", dev)
        lay.addRow(QLabel("Note: the installed torch build is CPU-only if 'CUDA available to torch' is False on the "
                          "dashboard. Install a CUDA build of torch to use the GPU."))
        b = QPushButton("Save")

        def save():
            cfg["openems"]["install_path"] = path.text()
            cfg.setdefault("compute", {})["device"] = dev.currentText()
            (REPO / "configs/solvers.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
            QMessageBox.information(self, "Saved", "configs/solvers.yaml updated")
        b.clicked.connect(save)
        lay.addRow(b)


def main():
    app = QApplication(sys.argv)
    w = MainWindow()
    w.show()
    app._win = w
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
