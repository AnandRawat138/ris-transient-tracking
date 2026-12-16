"""IEEE-style matplotlib settings and export helper (PDF, SVG, 600-dpi PNG)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Okabe-Ito colour-blind-safe palette
OKABE_ITO = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442", "#000000"]
COL1, COL2 = 3.5, 7.16   # IEEE single / double column width [inch]


def apply():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "lines.linewidth": 1.1,
        "axes.prop_cycle": matplotlib.cycler(color=OKABE_ITO), "axes.grid": True, "grid.alpha": 0.3,
        "grid.linewidth": 0.4, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42,
        "svg.fonttype": "none",
    })


def save(fig, out_dir: Path, name: str, also: Path | None = None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg"):
        fig.savefig(out_dir / f"{name}.{ext}")
    fig.savefig(out_dir / f"{name}.png", dpi=600)
    if also is not None:
        Path(also).mkdir(parents=True, exist_ok=True)
        fig.savefig(Path(also) / f"{name}.pdf")
    plt.close(fig)
