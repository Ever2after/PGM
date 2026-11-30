"""Shared styling and export for the study's static figures."""
from __future__ import annotations

from io import StringIO
from pathlib import Path


SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e1e0d9"
PALETTE = ("#2a78d6", "#eb6834", "#008300", "#6250d6", "#ae5400", "#b7376b", "#087c84", "#a33838")
METHOD_COLORS = {
    "M2_transition_no_diversity": PALETTE[0], "M1": PALETTE[1],
    "M2_cluster_gain": PALETTE[2], "M3_cluster_transition": PALETTE[3],
    "asc": PALETTE[4], "esc": PALETTE[5], "reasc_offline": PALETTE[6], "reasc_online": PALETTE[7],
    "sc": "#8a8985", "v1_mixture": PALETTE[0], "v1_reasc_tuned": PALETTE[2], "v1_asc_tuned": PALETTE[3],
}


def pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
                         "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "axes.spines.top": False, "axes.spines.right": False, "xtick.color": MUTED, "ytick.color": MUTED,
                         "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                         "svg.fonttype": "none", "svg.hashsalt": "pgm-asc", "pdf.fonttype": 42})
    return plt


def save_figure(fig, path, *, tight=True):
    import matplotlib.pyplot as plt

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), dpi=170, bbox_inches="tight" if tight else None)
    with StringIO() as svg:
        fig.savefig(svg, format="svg", bbox_inches="tight" if tight else None, metadata={"Date": None})
        path.with_suffix(".svg").write_text("".join(line.rstrip() + "\n" for line in svg.getvalue().splitlines()), encoding="utf-8")
    plt.close(fig)
