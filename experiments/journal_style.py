"""Shared visual settings recovered from the supplied journal plotting script."""

import matplotlib.pyplot as plt

RC = {
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.linewidth": 0.65,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "grid.alpha": 0.3,
    "grid.linewidth": 0.45,
}
LINESTYLES = {
    "#333333": "-",
    "#0072b2": "--",
    "#009e73": "-.",
    "#d08c00": ":",
    "#a85c92": (0, (5, 1, 1, 1)),
}


def configure():
    plt.rcParams.update(RC)


def finish(fig):
    for ax in fig.axes:
        ax.title.set_fontsize(9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(False)
        ax.grid(axis="y", alpha=0.3, linewidth=0.45)
        ax.set_axisbelow(True)
        for line in ax.lines:
            color = str(line.get_color()).lower()
            if color in LINESTYLES and line.get_transform() == ax.transData:
                if line.get_linestyle() not in ("None", "none", ""):
                    line.set_linestyle(LINESTYLES[color])
                line.set_linewidth(1.2)
                line.set_markersize(4)
                line.set_markeredgewidth(0.4)


def save_panel(fig, png_path, pdf_path, dpi):
    """Include the full extent of rotated labels in both backends."""
    finish(fig)
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight", pad_inches=0.075)
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.075)
