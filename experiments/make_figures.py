"""Generate all figures from result files (PDF, SVG, 600-dpi PNG).

Data figures read ONLY from results/ and data/; if an input is missing, the figure
is skipped and listed in results/figures/figure_status.json as pending.
Conceptual diagrams carry the word 'Conceptual' in the figure itself.
"""
from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from ris.visualization import style  # noqa: E402

style.apply()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

FIG = REPO / "results/figures"
MAN = None
MET = REPO / "results/metrics"
C = style.OKABE_ITO
status = {}


def save(fig, name):
    style.save(fig, FIG, name, also=None)


# ----------------------------------------------------------------------------- conceptual helpers
# Diagrams are drawn at their final printed width (inches) so that font sizes are true
# point sizes in the PDF; boxes are placed on an inch grid and arrows run edge-to-edge.
BLUE, GREEN, ORANGE, GREY = ("#E8F1FA", "#0072B2"), ("#E6F4EF", "#009E73"), ("#FDF0E6", "#D55E00"), ("#F2F2F2", "#777777")


class Flow:
    def __init__(self, ax, fs=7.0):
        self.ax, self.fs, self.b = ax, fs, {}

    def box(self, key, x, y, w, h, text, col=BLUE, bold_first=True, fs=None):
        fc, ec = col
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05",
                                         fc=fc, ec=ec, lw=0.8))
        lines = text.split("\n")
        fs = fs or self.fs
        if bold_first and len(lines) > 1:
            body = "\n".join(lines[1:])
            th = fs / 72 * 1.3                      # title line height [in]
            bh = (fs - 0.5) / 72 * 1.25 * len(lines[1:])
            top = y + h / 2 + (th + 0.04 + bh) / 2  # centre title+body block vertically
            self.ax.text(x + w / 2, top, lines[0], ha="center", va="top", fontsize=fs, weight="bold")
            self.ax.text(x + w / 2, top - th - 0.04, body, ha="center", va="top", fontsize=fs - 0.5,
                         linespacing=1.15)
        else:
            self.ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, linespacing=1.15)
        self.b[key] = (x, y, w, h)

    def _pt(self, key, side, frac=0.5):
        x, y, w, h = self.b[key]
        return {"r": (x + w, y + frac * h), "l": (x, y + frac * h), "t": (x + frac * w, y + h),
                "b": (x + frac * w, y)}[side]

    def arrow(self, a, sa, b, sb, label=None, fa=0.5, fb=0.5, lpos="above", dashed=False):
        p, q = self._pt(a, sa, fa), self._pt(b, sb, fb)
        ls = "--" if dashed else "-"
        if p[0] != q[0] and p[1] != q[1]:   # orthogonal routing
            if sa in "rl" and sb in "rl":     # horizontal - vertical - horizontal
                mx = (p[0] + q[0]) / 2
                self.ax.plot([p[0], mx, mx], [p[1], p[1], q[1]], color="#333333", lw=0.8, ls=ls)
                p0 = (mx, q[1])
            elif sa in "rl":                  # horizontal then vertical
                self.ax.plot([p[0], q[0]], [p[1], p[1]], color="#333333", lw=0.8, ls=ls)
                p0 = (q[0], p[1])
            else:                             # vertical then horizontal
                self.ax.plot([p[0], p[0]], [p[1], q[1]], color="#333333", lw=0.8, ls=ls)
                p0 = (p[0], q[1])
        else:
            p0 = p
        self.ax.add_patch(FancyArrowPatch(p0, q, arrowstyle="-|>", mutation_scale=8, lw=0.8, color="#333333",
                                          shrinkA=0, shrinkB=0, ls="--" if dashed else "-"))
        if label:
            mx, my = (p[0] + q[0]) / 2, (p[1] + q[1]) / 2
            if lpos == "above":
                self.ax.text(mx, my + 0.04, label, ha="center", va="bottom", fontsize=self.fs - 1, style="italic")
            else:
                self.ax.text(mx + 0.05, my, label, ha="left", va="center", fontsize=self.fs - 1, style="italic")


def canvas(w, h, note=""):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    if note:
        ax.text(0.02, h - 0.02, note, fontsize=6.5, style="italic", va="top", color="#555555")
    return fig, ax


def _unit_cell(ax):
    ax.set_aspect("equal")
    a, P, g = 12, 10, 0.5
    ax.add_patch(plt.Rectangle((-a / 2, -a / 2), a, a, fc="#F3E9C6", ec="k", lw=0.6))
    ax.add_patch(plt.Rectangle((-P / 2, g / 2), P, P / 2 - g / 2, fc="#B0B0B0", ec="k", lw=0.6))
    ax.add_patch(plt.Rectangle((-P / 2, -P / 2), P, P / 2 - g / 2, fc="#B0B0B0", ec="k", lw=0.6))
    ax.add_patch(plt.Rectangle((-0.35, -g / 2), 0.7, g, fc=C[1], ec=C[1]))
    ax.annotate("varactor", (0.4, -0.1), (1.6, -2.6), fontsize=7, arrowprops=dict(arrowstyle="->", lw=0.6),
                bbox=dict(fc="white", ec="none", pad=0.6))
    ax.annotate("", (-6, -7.0), (6, -7.0), arrowprops=dict(arrowstyle="<->", lw=0.6))
    ax.text(0, -8.4, "a = 12 mm", ha="center", fontsize=7)
    ax.annotate("", (-5, 6.6), (5, 6.6), arrowprops=dict(arrowstyle="<->", lw=0.6))
    ax.text(0, 7.0, "P = 9–11 mm", ha="center", fontsize=7)
    ax.annotate("E", (-6.6, -2), (-6.6, 2), fontsize=7, ha="center", arrowprops=dict(arrowstyle="<-", lw=0.6))
    ax.set_xlim(-7.4, 6.4)
    ax.set_ylim(-9.2, 8.2)
    ax.axis("off")


def fig01_framework():
    """Main-paper Fig. 1 (full width): unit cell + framework flow."""
    W, H = style.COL2, 2.05
    fig, ax = canvas(W, H)
    cell = fig.add_axes([0.0, 0.02, 0.2, 0.96])
    _unit_cell(cell)
    cell.text(0, -9.2, "(a) unit cell (FR-4, h = 1.6 mm)", ha="center", va="top", fontsize=7)
    F = Flow(ax, fs=7)
    x0, bw, gap, y1, bh = 1.55, 0.98, 0.15, 1.08, 0.78
    row = [("em", "Full-wave model\nopenEMS FDTD\nvalidated vs exact", GREEN),
           ("ds", "Dataset\nQC, hash, split\nby state (no leak)", BLUE),
           ("sur", "Element models\nlookup table, MLP,\nPCNN, baselines", BLUE),
           ("tr", "Transition\nbias model ($\\tau$),\nring-down check", BLUE),
           ("link", "OFDM link\npilot, RLS/Kalman,\nschedule-aware Rx", BLUE)]
    for i, (k, t, c) in enumerate(row):
        F.box(k, x0 + i * (bw + gap), y1, bw, bh, t, c)
    for a, b in zip(row[:-1], row[1:]):
        F.arrow(a[0], "r", b[0], "l")
    F.box("rx", x0, 0.12, 2 * bw + gap, 0.62,
          "Receivers compared on paired packets:\npacket pilot, pilot tones, RLS, Kalman,\nschedule + LUT/PCNN, schedule + pilots", GREY)
    F.box("sc", x0 + 3 * (bw + gap), 0.12, 2 * bw + gap, 0.62,
          "Reconfiguration A → B\nleft half of 16×16 RIS re-steered to Rx2;\nlink Tx → Rx1 must be preserved", ORANGE)
    F.arrow("sc", "t", "tr", "b", fa=0.25)
    F.arrow("sc", "t", "link", "b", fa=0.75)
    ax.text(x0, H - 0.08, "(b) framework", fontsize=7, va="top")
    save(fig, "fig01_framework")


def fig03_simulation_workflow():
    W, H = 6.5, 1.9
    fig, ax = canvas(W, H, "Conceptual diagram: distributed electromagnetic simulation workflow")
    F = Flow(ax, fs=8)
    F.box("dev", 0.1, 0.65, 1.3, 0.8, "Workstation\nconfigs/*.yaml\njob export")
    F.box("oe", 1.8, 1.0, 1.4, 0.65, "openEMS (local)\nexecuted, validated", GREEN)
    F.box("hf", 1.8, 0.15, 1.4, 0.65, "HFSS (remote)\nPyAEDT, NOT executed", ORANGE)
    F.box("ex", 3.6, 0.65, 1.3, 0.8, "Standard export\nTouchstone, CSV,\nHDF5 + provenance")
    F.box("im", 5.1, 0.65, 1.3, 0.8, "Import checks\ngrid, finite,\npassivity")
    F.arrow("dev", "r", "oe", "l", fa=0.75)
    F.arrow("dev", "r", "hf", "l", fa=0.25)
    F.arrow("oe", "r", "ex", "l", fb=0.75)
    F.arrow("hf", "r", "ex", "l", fb=0.25)
    F.arrow("ex", "r", "im", "l")
    save(fig, "fig03_simulation_workflow")


def fig04_pcnn():
    W, H = 6.5, 1.75
    fig, ax = canvas(W, H, "Conceptual diagram: physics-constrained surrogate (PCNN)")
    F = Flow(ax, fs=8)
    F.box("in", 0.1, 0.8, 1.2, 0.7, "Inputs\nf, log C, R, P,\npolarisation, ground")
    F.box("ecm", 0.1, 0.05, 1.2, 0.6, "ECM prior\nfitted on train only", GREEN)
    F.box("mlp", 1.75, 0.4, 1.2, 0.8, "MLP\n4×128, SiLU,\nresidual on prior")
    F.box("mask", 3.4, 0.4, 1.2, 0.8, "Structural mask\nT = 0 if\nground-backed", ORANGE)
    F.box("pas", 5.05, 0.4, 1.35, 0.8, "Passivity layer\nradial projection:\n$|\\Gamma|^2+|T|^2\\leq 1$", ORANGE)
    F.arrow("in", "r", "mlp", "l", fb=0.7)
    F.arrow("ecm", "r", "mlp", "l", fb=0.3)
    F.arrow("mlp", "r", "mask", "l")
    F.arrow("mask", "r", "pas", "l")
    ax.text(W / 2, 0.12, "5-member ensemble: mean and epistemic std", ha="left", fontsize=7.5)
    save(fig, "fig04_pcnn")


def fig05_dataset():
    W, H = 6.5, 1.45
    fig, ax = canvas(W, H, "Conceptual diagram: dataset pipeline")
    F = Flow(ax, fs=8)
    steps = [("Solver runs\n.npz/.json/.s2p", BLUE), ("Schema\n+ provenance", BLUE), ("QC\nmissing, dup.,\npassivity, spikes", BLUE),
             ("Version\ncontent hash", BLUE), ("Grouped split\nby state id", GREEN), ("Train/val/test\n+ hold-outs", BLUE)]
    bw, gap = 0.92, 0.17
    for i, (t, c) in enumerate(steps):
        F.box(i, 0.1 + i * (bw + gap), 0.3, bw, 0.8, t, c)
        if i:
            F.arrow(i - 1, "r", i, "l")
    ax.text(0.1, 0.12, "Sources kept separate: analytical | full-wave | experimental | software-test "
            "(software-test refused by experiment scripts)", fontsize=7)
    save(fig, "fig05_dataset_pipeline")


def fig15_setup():
    W, H = 6.5, 2.0
    fig, ax = canvas(W, H, "Conceptual diagram: planned measurement setup (no measurement performed)")
    F = Flow(ax, fs=8)
    F.box("vna", 0.1, 1.0, 1.5, 0.7, "VNA + horns\nSCPI via pyvisa")
    F.box("tx", 0.1, 0.1, 1.5, 0.7, "SDR Tx\nOFDM 5.8 GHz")
    F.box("ris", 2.5, 0.55, 1.5, 0.8, "RIS prototype\nvaractor array,\nbias DAC", GREEN)
    F.box("rx", 4.9, 1.0, 1.5, 0.7, "SDR Rx\nEVM / BER logging")
    F.box("pc", 4.9, 0.1, 1.5, 0.7, "Control PC\nGUI, state history,\ntimestamps", ORANGE)
    F.arrow("vna", "r", "ris", "l", fb=0.75)
    F.arrow("tx", "r", "ris", "l", fb=0.25)
    F.arrow("ris", "r", "rx", "l", fa=0.75)
    F.arrow("pc", "l", "ris", "r", fb=0.25)
    save(fig, "fig15_experimental_setup")


# ----------------------------------------------------------------------------- data figures
def load_df():
    sys.path.insert(0, str(REPO / "src"))
    from ris.dataset.build import load_processed
    return load_processed(REPO / "data/processed", "openems_v1")


def fig00_validation():
    f2 = REPO / "data/simulation/openems/_work"
    fig, axs = plt.subplots(2, 1, figsize=(style.COL1, 2.5), sharex=True)
    for i, (name, lab) in enumerate([("grounded_slab", "grounded FR-4 slab"), ("free_slab", "free-standing slab")]):
        z = np.load(f2 / f"{name}_spectra.npz")
        f = z["f"] / 1e9
        axs[0].plot(f, np.abs(z["gamma"]), color=C[i], label=f"openEMS, {lab}")
        axs[0].plot(f, np.abs(z["gamma_exact"]), "--", color="k", lw=0.7, label="exact" if i == 0 else None)
        axs[1].plot(f, np.angle(z["gamma"], deg=True), color=C[i])
        axs[1].plot(f, np.angle(z["gamma_exact"], deg=True), "--", color="k", lw=0.7)
    axs[0].set_ylabel(r"$|\Gamma|$")
    axs[1].set_ylabel(r"$\angle\Gamma$ (deg)")
    axs[1].set_xlabel("Frequency (GHz)")
    axs[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, fontsize=6, frameon=False, columnspacing=0.8, handlelength=1.4)
    fig.align_ylabels(axs)
    save(fig, "fig00_solver_validation")


def fig06_compact(df):
    fam = df[(df.patch_mm == 10) & (df.R_ohm == 2.5) & (df.variant == "reflective") & (df.polarization == "y")]
    Cs = np.sort(fam.C_pF.unique())
    pick = Cs[np.linspace(0, len(Cs) - 1, 5).astype(int)]
    fig, axs = plt.subplots(2, 1, figsize=(style.COL1, 2.6), sharex=True)
    cmap = plt.get_cmap("viridis")
    for i, c in enumerate(pick):
        d = fam[fam.C_pF == c].sort_values("freq_hz")
        col = cmap(i / (len(pick) - 1))
        axs[0].plot(d.freq_hz / 1e9, d.gamma_amp, color=col, label=f"{c:.2f}")
        axs[1].plot(d.freq_hz / 1e9, np.rad2deg(d.gamma_phase_rad), color=col)
    axs[0].set_ylabel(r"$|\Gamma|$")
    axs[1].set_ylabel(r"$\angle\Gamma$ (deg)")
    axs[1].set_xlabel("Frequency (GHz)")
    axs[0].legend(ncol=5, fontsize=6, title="C (pF)", title_fontsize=6, loc="lower center",
                  columnspacing=0.8, handlelength=1.2, bbox_to_anchor=(0.5, 1.0), frameon=False)
    fig.align_ylabels(axs)
    save(fig, "fig06c_frequency_response")


def fig06_freq_response(df):
    fam = df[(df.patch_mm == 10) & (df.R_ohm == 2.5) & (df.variant == "reflective") & (df.polarization == "y")]
    Cs = np.sort(fam.C_pF.unique())
    pick = Cs[np.linspace(0, len(Cs) - 1, 6).astype(int)]
    fig, axs = plt.subplots(2, 2, figsize=(style.COL2, 3.6), sharex=True)
    cmap = plt.get_cmap("viridis")
    for i, c in enumerate(pick):
        d = fam[fam.C_pF == c].sort_values("freq_hz")
        col = cmap(i / (len(pick) - 1))
        axs[0, 0].plot(d.freq_hz / 1e9, d.gamma_amp, color=col, label=f"{c:.2f} pF")
        axs[1, 0].plot(d.freq_hz / 1e9, np.rad2deg(d.gamma_phase_rad), color=col)
    axs[0, 0].set_ylabel(r"$|\Gamma|$, y-pol.")
    axs[1, 0].set_ylabel(r"$\angle\Gamma$ (deg), y-pol.")
    axs[0, 0].legend(ncol=2, fontsize=5.5, title="C (R=2.5 Ω, P=10 mm)", title_fontsize=5.5)
    fx = df[(df.patch_mm == 10) & (df.variant == "reflective") & (df.polarization == "x")]
    for i, c in enumerate(np.sort(fx.C_pF.unique())):
        d = fx[fx.C_pF == c].sort_values("freq_hz")
        axs[0, 1].plot(d.freq_hz / 1e9, d.gamma_amp, color=cmap(i / max(1, fx.C_pF.nunique() - 1)), lw=0.8,
                       label=f"x-pol {c:.1f} pF")
    tr = df[(df.patch_mm == 10) & (df.variant == "transmissive") & (df.polarization == "y")]
    for i, c in enumerate(np.sort(tr.C_pF.unique())):
        d = tr[tr.C_pF == c].sort_values("freq_hz")
        axs[1, 1].plot(d.freq_hz / 1e9, d.T_amp, color=cmap(i / max(1, tr.C_pF.nunique() - 1)), label=f"{c:.1f} pF")
    axs[0, 1].set_ylabel(r"$|\Gamma|$, x-pol. (reflective)")
    axs[1, 1].set_ylabel(r"$|T|$, y-pol. (no ground)")
    axs[0, 1].legend(fontsize=5)
    axs[1, 1].legend(fontsize=5, ncol=2)
    for a in axs[1]:
        a.set_xlabel("Frequency (GHz)")
    save(fig, "fig06_frequency_response")


def fig07_pred_vs_ref():
    names = {"PCNN (full)": "PCNN_(full)", "MLP (no physics)": "MLP_(no_physics)", "XGBoost": "XGBoost"}
    zs = {k: np.load(MET / f"surrogates/pred_seed0_{v}.npz", allow_pickle=True) for k, v in names.items()}
    z0 = zs["PCNN (full)"]
    states = pd.unique(z0["state"])
    df = load_df().groupby("state_id").first()
    refl = [s for s in states if df.loc[s, "variant"] == "reflective" and df.loc[s, "polarization"] == "y"]
    pick = refl[:: max(1, len(refl) // 2)][:2]
    fig, axs = plt.subplots(2, 2, figsize=(style.COL2, 3.2), sharex=True)
    for j, s in enumerate(pick):
        m = z0["state"] == s
        f = z0["f"][m] / 1e9
        Y = z0["Y"][m]
        g = Y[:, 0] + 1j * Y[:, 1]
        axs[0, j].plot(f, np.abs(g), "k", lw=1.6, label="openEMS (reference)")
        axs[1, j].plot(f, np.angle(g, deg=True), "k", lw=1.6)
        for i, (k, z) in enumerate(zs.items()):
            mm = z["state"] == s
            p = z["mu"][mm]
            gp = p[:, 0] + 1j * p[:, 1]
            axs[0, j].plot(f, np.abs(gp), "--", color=C[i], label=k)
            axs[1, j].plot(f, np.angle(gp, deg=True), "--", color=C[i])
        r = df.loc[s]
        axs[0, j].set_title(f"test state: C={r.C_pF:.3f} pF, R={r.R_ohm} Ω, P={r.patch_mm} mm", fontsize=6.5)
        axs[1, j].set_xlabel("Frequency (GHz)")
    axs[0, 0].set_ylabel(r"$|\Gamma|$")
    axs[1, 0].set_ylabel(r"$\angle\Gamma$ (deg)")
    axs[0, 0].legend(fontsize=5.5)
    save(fig, "fig07_predicted_vs_reference")


def fig08_errors():
    runs = pd.DataFrame(json.loads((MET / "surrogates/E1_model_comparison.json").read_text())["runs"])
    order = runs.groupby("model").RMSE.mean().sort_values().index.tolist()
    fig, axs = plt.subplots(1, 2, figsize=(style.COL2, 2.4))
    data = [runs[runs.model == m].RMSE for m in order]
    axs[0].boxplot(data, orientation="horizontal", tick_labels=order, widths=0.5, flierprops=dict(markersize=2))
    axs[0].set_xscale("log")
    axs[0].set_xlabel("test RMSE over 5 grouped splits")
    for i, m in enumerate(["PCNN (full)", "MLP (no physics)", "XGBoost", "Random forest"]):
        fn = MET / f"surrogates/pred_seed0_{m.replace(' ', '_')}.npz"
        if fn.exists():
            z = np.load(fn, allow_pickle=True)
            e = np.abs((z["mu"][:, 0] - z["Y"][:, 0]) + 1j * (z["mu"][:, 1] - z["Y"][:, 1]))
            axs[1].hist(e, bins=np.logspace(-5, 0, 60), histtype="step", color=C[i], label=m, density=True)
    axs[1].set_xscale("log")
    axs[1].set_xlabel(r"$|\hat\Gamma-\Gamma|$ per frequency point (split 0)")
    axs[1].set_ylabel("density")
    axs[1].legend(fontsize=5.5)
    save(fig, "fig08_error_distributions")


def fig09_dynamic():
    rd = pd.read_csv(REPO / "results/tables/em_ringdown.csv")
    s = json.loads((MET / "dynamic/summary.json").read_text())
    fig, axs = plt.subplots(1, 2, figsize=(style.COL1, 1.85))
    for i, (pol, g) in enumerate(rd.groupby("pol")):
        g = g[g.variant == "reflective"]
        axs[0].scatter(g.C_pF, g.ringdown_40dB_s * 1e9, s=3, color=C[i], label=f"{pol}-pol.")
    axs[0].set_xscale("log")
    axs[0].set_xticks([0.2, 0.5, 1, 2])
    axs[0].set_xticklabels(["0.2", "0.5", "1", "2"])
    axs[0].set_xlabel("C (pF)", fontsize=7)
    axs[0].set_ylabel(r"ring-down to $-40$ dB (ns)", fontsize=7)
    axs[0].legend(fontsize=6, handletextpad=0.2, borderpad=0.3)
    axs[0].set_title("(a) FDTD ring-down", fontsize=7)
    from ris.characterization.transient import TransitionModel
    t = np.linspace(0, 40e-6, 400)
    tm = TransitionModel(seed=0)
    Ct = tm.capacitance_trajectories(np.full(6, 0.2), np.full(6, 2.0), t, t0=5e-6)
    axs[1].plot(t * 1e6, Ct.T, lw=0.7)
    axs[1].set_yscale("log")
    axs[1].set_xlabel(r"time ($\mu$s)", fontsize=7)
    axs[1].set_ylabel("C (pF)", fontsize=7)
    axs[1].set_title(r"(b) bias transition, $\tau$ = 5 $\mu$s", fontsize=7)
    ratio = s["E5_quasi_static_check"]["ratio"]
    axs[1].text(0.97, 0.05, f"τ / max ring-down\n≈ {ratio:.0f}", transform=axs[1].transAxes, ha="right",
                va="bottom", fontsize=6)
    for a_ in axs:
        a_.tick_params(labelsize=6.5)
    fig.tight_layout(pad=0.3, w_pad=0.8)
    save(fig, "fig09_dynamic_characterisation")


def fig10_comms():
    """E6/E6b: per-symbol EVM through the A->B transition (one run, QPSK, tau = 5 us) and
    during-transition EVM of all receiver groups (16QAM, mean over runs, 95 % CI)."""
    tr = np.load(MET / "receiver_baselines/traces.npz")
    d = json.loads((MET / "receiver_baselines/summary.json").read_text())
    s = pd.DataFrame(d["summary"])
    tau0 = float(d["args"]["taus"][0])
    t, t0 = tr["t_s"], float(tr["t0_s"])

    def best(mod, prefix):
        g = s[(s.tau_us == tau0) & (s.modulation == mod) & s.receiver.str.startswith(prefix)]
        return g.loc[g.EVM_during_percent.idxmin(), "receiver"]

    GROUP = {"none": C[0], "schedule": C[1], "hybrid": C[2], "ref": "#777777"}
    rows = [("genie", "genie (perfect CSI)", "ref"), ("conventional", "conventional (packet pilot)", "ref"),
            (best("16QAM", "rls_"), "DD-RLS", "none"), (best("16QAM", "kalman_"), "DD-Kalman", "none"),
            ("pilot_interp", "pilot-tone interp.", "none"), ("lut_step", "LUT, step", "schedule"),
            ("ai_step", "PCNN, step", "schedule"), ("lut_temporal", "LUT, trajectory", "schedule"),
            ("ai_temporal", "PCNN, trajectory (E6 AI)", "schedule"),
            ("lut_temporal+pilot", "LUT, traj. + pilots", "hybrid"), ("ai_temporal+pilot", "PCNN, traj. + pilots", "hybrid")]
    fig, axs = plt.subplots(1, 2, figsize=(style.COL2, 2.5), gridspec_kw={"width_ratios": [1.05, 1]})
    ax = axs[0]
    lines = [("conventional", "conventional", "#777777", "-", 1.0),
             (best("QPSK", "kalman_"), "DD-Kalman", GROUP["none"], ":", 1.0),
             ("pilot_interp", "pilot-tone interp.", GROUP["none"], "-", 1.0),
             ("ai_temporal", "PCNN, trajectory (E6 AI)", GROUP["schedule"], "-", 1.0),
             ("lut_temporal", "LUT, trajectory", GROUP["schedule"], "--", 1.0),
             ("lut_temporal+pilot", "LUT, traj. + pilots", GROUP["hybrid"], "-", 1.2),
             ("genie", "genie", "k", "-", 0.6)]
    for key, lab, col, ls, lw in lines:
        ax.plot(t * 1e6, 100 * tr[f"QPSK__{key}"], color=col, ls=ls, lw=lw, label=lab)
    ax.axvline(t0 * 1e6, color="k", lw=0.5, ls=":")
    ax.axvspan(t0 * 1e6, (t0 + 5 * tau0 * 1e-6) * 1e6, color="#999999", alpha=0.15, lw=0)
    ax.set_xlim(t0 * 1e6 - 40, t0 * 1e6 + 120)
    ax.set_yscale("log")
    from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter
    ax.yaxis.set_major_locator(FixedLocator([2, 5, 10, 20, 50]))
    ax.yaxis.set_major_formatter(ScalarFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"time ($\mu$s)")
    ax.set_ylabel("EVM per OFDM symbol (%)")
    ax.set_title(rf"(a) one run, QPSK, $\tau={tau0:g}\,\mu$s", fontsize=7)
    ax.legend(fontsize=5.2, loc="upper right", ncol=1)
    ax = axs[1]
    g = s[(s.tau_us == tau0) & (s.modulation == "16QAM")].set_index("receiver")
    y = np.arange(len(rows))[::-1]
    for yi, (key, lab, grp) in zip(y, rows):
        x = g.loc[key]
        lo, hi = x.EVM_during_percent_ci95
        ax.barh(yi, x.EVM_during_percent, color=GROUP[grp], height=0.7,
                xerr=[[x.EVM_during_percent - lo], [hi - x.EVM_during_percent]], error_kw={"lw": 0.6, "capsize": 1.5})
        ax.text(hi + 0.8, yi, f"{int(x.pkt_err_trans)}/{int(x.pkt_n_trans)}", va="center", fontsize=5.5)
    ax.set_yticks(y)
    ax.set_yticklabels([r[1] for r in rows], fontsize=6)
    ax.set_xlim(0, 1.25 * g.EVM_during_percent.max())
    ax.set_xlabel("EVM during transition (%), 16QAM")
    ax.set_title(f"(b) mean over {int(g.n_mc.max())} runs; label: lost transition packets", fontsize=7)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=GROUP["none"], label="no side info"), Patch(color=GROUP["schedule"], label="schedule"),
                       Patch(color=GROUP["hybrid"], label="schedule + pilots"), Patch(color=GROUP["ref"], label="reference")],
              fontsize=5.2, loc="lower right")
    ax.grid(axis="y", visible=False)
    fig.subplots_adjust(wspace=0.75)
    save(fig, "fig10_communication_transition")


def fig11_learning():
    r = pd.DataFrame(json.loads((MET / "surrogates/E3_data_efficiency.json").read_text()))
    fig, ax = plt.subplots(figsize=(style.COL1, 2.2))
    for i, (m, g) in enumerate(r.groupby("model")):
        s = g.groupby("n_train_states").RMSE.agg(["mean", "std"]).reset_index()
        ax.errorbar(s.n_train_states, s["mean"], yerr=s["std"], marker="o", ms=3, color=C[i], label=m, capsize=2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("number of training states")
    ax.set_ylabel("test RMSE (mean ± std, 3 splits)")
    ax.legend(fontsize=5.5)
    save(fig, "fig11_learning_curves")


def fig12_calibration():
    fig, ax = plt.subplots(figsize=(style.COL1, 2.4))
    u = json.loads((MET / "surrogates/E9_uncertainty.json").read_text())
    for i, rec in enumerate(u):
        for j, key in enumerate(("uq_raw", "uq_with_method_floor")):
            cov = rec[key]["coverage"]
            lv = np.array([float(k) for k in cov])
            ax.plot(lv, list(cov.values()), marker="os"[j], ms=2.5, ls="-" if j else ":", color=C[i],
                    label=f"{rec['model']}{' + floor' if j else ''}")
    ax.plot([0.5, 1], [0.5, 1], "k--", lw=0.6)
    ax.set_xlabel("nominal coverage")
    ax.set_ylabel("empirical coverage (test)")
    ax.legend(fontsize=4.8)
    save(fig, "fig12_uncertainty_calibration")


def fig_learn_unc():
    """Main-paper figure: (a) E3 learning curves, (b) E9 calibration (ensembles only)."""
    fig, axs = plt.subplots(1, 2, figsize=(style.COL1, 1.85))
    r = pd.DataFrame(json.loads((MET / "surrogates/E3_data_efficiency.json").read_text()))
    lab = {"MLP (no physics)": "MLP", "PCNN (full)": "PCNN", "Random forest": "RF"}
    for i, (m, g) in enumerate(r.groupby("model")):
        st = g.groupby("n_train_states").RMSE.agg(["mean", "std"]).reset_index()
        axs[0].errorbar(st.n_train_states, st["mean"], yerr=st["std"], marker="o", ms=2.2, lw=0.9, capsize=1.5,
                        color=C[i], label=lab.get(m, m))
    axs[0].set_xscale("log")
    axs[0].set_yscale("log")
    axs[0].set_xticks([20, 50, 100])
    axs[0].set_xticklabels(["20", "50", "100"])
    axs[0].set_xlabel("training states", fontsize=7)
    axs[0].set_ylabel("test RMSE", fontsize=7)
    axs[0].legend(fontsize=6, handlelength=1.2, borderpad=0.3, labelspacing=0.2)
    axs[0].set_title("(a) E3", fontsize=7)
    u = json.loads((MET / "surrogates/E9_uncertainty.json").read_text())
    k = 0
    for rec in u:
        if "ensemble" not in rec["model"]:
            continue
        name = "PCNN" if "PCNN" in rec["model"] else "MLP"
        for j, key in enumerate(("uq_raw", "uq_with_method_floor")):
            cov = rec[key]["coverage"]
            lv = np.array([float(x) for x in cov])
            axs[1].plot(lv, list(cov.values()), marker="os"[j], ms=2.2, lw=0.9, ls="-" if j else ":",
                        color=C[0] if name == "MLP" else C[1],
                        label=f"{name}{' + floor' if j else ''}")
        k += 1
    axs[1].plot([0.5, 1], [0.5, 1], "k--", lw=0.6)
    axs[1].set_xlabel("nominal coverage", fontsize=7)
    axs[1].set_ylabel("empirical coverage", fontsize=7)
    axs[1].legend(fontsize=6, handlelength=1.4, borderpad=0.3, labelspacing=0.2)
    axs[1].set_title("(b) E9", fontsize=7)
    for a in axs:
        a.tick_params(labelsize=6.5)
    fig.tight_layout(pad=0.3, w_pad=0.8)
    save(fig, "fig11b_learning_uncertainty")


def fig13_ablation():
    runs = pd.DataFrame(json.loads((MET / "surrogates/E1_model_comparison.json").read_text())["runs"])
    ab = ["PCNN (full)", "PCNN w/o passivity layer", "PCNN w/o ECM prior", "PCNN w/o structural T=0", "MLP (no physics)"]
    fig, axs = plt.subplots(1, 2, figsize=(style.COL2, 2.2))
    for i, m in enumerate(ab):
        v = runs[runs.model == m].RMSE.to_numpy()
        axs[0].bar(i, v.mean(), yerr=v.std(ddof=1), color=C[i], capsize=2)
        axs[0].scatter(np.full(len(v), i), v, s=4, color="k", zorder=3)
    axs[0].set_xticks(range(len(ab)), [a.replace("PCNN ", "") for a in ab], rotation=25, ha="right", fontsize=5.5)
    axs[0].set_ylabel("test RMSE (5 splits)")
    s = pd.DataFrame(json.loads((MET / "dynamic/summary.json").read_text())["E6_summary"])
    s = s[s.scenario.str.startswith("S3")]
    axs[1].barh(s.receiver, s.EVM_during_percent, color=C[2])
    axs[1].set_xlabel("EVM during transition (%)")
    axs[1].tick_params(axis="y", labelsize=5.5)
    save(fig, "fig13_ablation")


def fig14_compute():
    # clean (single-job) timing benchmark only; E1 timings were measured under concurrent load
    t8 = json.loads((MET / "E8_timing_clean.json").read_text())
    g = pd.DataFrame({m: {"train_time_s": x["train_time_s"], "latency_per_sample_us": x["infer_per_point_us"]}
                      for m, x in t8["models"].items()}).T.sort_values("train_time_s")
    fig, axs = plt.subplots(1, 2, figsize=(style.COL2, 2.0))
    axs[0].barh(g.index, g.train_time_s, color=C[0])
    axs[0].set_xscale("log")
    axs[0].set_xlabel("training time (s), CPU")
    axs[1].barh(g.index, g.latency_per_sample_us, color=C[1])
    axs[1].set_xscale("log")
    axs[1].set_xlabel(r"inference latency per sample ($\mu$s)")
    axs[1].set_yticklabels([])
    for a in axs:
        a.tick_params(axis="y", labelsize=5.5)
    save(fig, "fig14_computational_cost")


def fig16_error_model():
    """E6d: model vs simulation across tau (a) and the transition distortion D_r per receiver (b)."""
    d = json.loads((MET / "error_model/summary.json").read_text())
    sm = pd.DataFrame(d["summary"])
    lab = {"conventional": "packet pilot", "pilot_interp": "pilot tones", "lut_temporal": "schedule + LUT",
           "lut_temporal+pilot": "schedule + LUT + pilots"}
    fig, axs = plt.subplots(1, 2, figsize=(style.COL2, 2.2), gridspec_kw={"width_ratios": [1.5, 1]})
    for i, (r, name) in enumerate(lab.items()):
        g = sm[sm.receiver == r].sort_values("tau_us")
        axs[0].plot(g.tau_us, g.evm_pred_pct, "-", color=C[i], lw=1.0, label=name)
        axs[0].plot(g.tau_us, g.evm_sim_pct, "o", color=C[i], ms=3.5, mfc="none")
    axs[0].plot([], [], "k-", lw=1.0, label="model (lines)")
    axs[0].plot([], [], "ko", ms=3.5, mfc="none", label="simulation (markers)")
    axs[0].set_xscale("log")
    axs[0].set_yscale("log")
    axs[0].set_xlabel(r"bias time constant $\tau$ ($\mu$s)")
    axs[0].set_ylabel("16QAM EVM during transition (%)")
    axs[0].set_yticks([3, 5, 10, 20, 40])
    axs[0].set_yticklabels(["3", "5", "10", "20", "40"])
    axs[0].minorticks_off()
    axs[0].set_xticks([1, 5, 20, 50])
    axs[0].set_xticklabels(["1", "5", "20", "50"])
    axs[0].legend(fontsize=5.2, frameon=False, ncol=2, loc="center left", bbox_to_anchor=(0.0, 0.66))
    axs[0].set_title("(a) model vs simulation", fontsize=7)
    taus = sorted(sm.tau_us.unique())
    w = 0.8 / len(taus)
    for j, tau in enumerate(taus):
        g = sm[sm.tau_us == tau].set_index("receiver")
        y = np.arange(len(lab))[::-1] + (j - (len(taus) - 1) / 2) * w
        axs[1].barh(y, [g.loc[k, "D_pct"] for k in lab], height=w, color=str(0.8 - 0.25 * j),
                    label=rf"$\tau$ = {tau:g} $\mu$s")
    axs[1].set_yticks(np.arange(len(lab))[::-1])
    axs[1].set_yticklabels(list(lab.values()))
    axs[1].set_xscale("log")
    axs[1].set_xticks([0.1, 1, 10])
    axs[1].set_xticklabels(["0.1", "1", "10"])
    axs[1].set_xlabel(r"transition distortion $D_r$ (%)")
    axs[1].legend(fontsize=5.2, frameon=False, loc="lower right")
    axs[1].tick_params(axis="y", labelsize=6)
    axs[1].set_title("(b) distortion left by each receiver", fontsize=7)
    fig.tight_layout()
    save(fig, "fig16_error_model")


def main():
    jobs = [fig01_framework, fig03_simulation_workflow, fig04_pcnn, fig05_dataset, fig15_setup,
            fig00_validation, lambda: fig06_freq_response(load_df()), lambda: fig06_compact(load_df()), fig07_pred_vs_ref, fig08_errors, fig09_dynamic,
            fig10_comms, fig11_learning, fig12_calibration, fig_learn_unc, fig13_ablation, fig14_compute,
            fig16_error_model]
    names = ["fig01", "fig03", "fig04", "fig05", "fig15", "fig00", "fig06", "fig06c", "fig07", "fig08", "fig09",
             "fig10", "fig11", "fig12", "fig11b", "fig13", "fig14", "fig16"]
    for n, j in zip(names, jobs):
        try:
            j()
            status[n] = "ok"
        except Exception as exc:
            status[n] = f"PENDING/failed: {exc!r}"
            traceback.print_exc()
    FIG.mkdir(parents=True, exist_ok=True)
    (FIG / "figure_status.json").write_text(json.dumps(status, indent=2))
    print(json.dumps(status, indent=1))


if __name__ == "__main__":
    main()
