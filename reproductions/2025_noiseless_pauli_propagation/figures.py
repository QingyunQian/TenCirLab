"""Figure 2 of Angrisani et al., Phys. Rev. Lett. 135, 170602."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullLocator

BLUES = ("#68aed4", "#3f91c5", "#1e70b3", "#074f9c")
GREENS = ("#97d491", "#4ab061", "#147d3a", "#004219")
MARKERS = {
    "marker": "o",
    "markersize": 4.7,
    "markeredgecolor": "black",
    "markeredgewidth": 0.48,
}


def logarithmic(ax, low, high):
    ax.set_yscale("log")
    ax.set_ylim(low, high)
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=12))
    ax.yaxis.set_minor_locator(NullLocator())


def error_and_time(error, timing, data):
    layers = np.arange(1, len(data["variance"]) + 1)
    for ax in (error, timing):
        ax.set_xticks(layers)
        ax.set_xlim(0.85, layers[-1] + 0.15)
        ax.set_xlabel("Circuit Repetitions")
    logarithmic(error, 1e-6, 1.05)
    logarithmic(timing, 1e-4, 1e4)
    error.set_ylabel("Mean Square Error")
    timing.set_ylabel("Simulation Time [s]")
    (baseline,) = error.plot(layers, data["variance"], color="#808080", **MARKERS)
    lines = []
    for i, color in enumerate(BLUES):
        error.plot(
            layers,
            np.full(len(layers), (2 / 3) ** (i + 2)),
            color=color,
            linestyle=(0, (1, 2)),
            linewidth=1.5,
        )
        (line,) = error.plot(layers, data["mse"][i], color=color, **MARKERS)
        lines.append(line)
        timing.plot(layers, data["seconds"][i], color=color, **MARKERS)
    bound = Line2D([], [], color=BLUES[0], linestyle=(0, (1, 2)))
    style = {
        "handlelength": 1.2,
        "handletextpad": 0.3,
        "borderpad": 0,
        "frameon": False,
    }
    first = error.legend(
        [bound, baseline],
        [r"$\left(\frac{2}{3}\right)^{k+1}$", r"$\mathrm{Var}[\mathrm{f}]$"],
        loc="upper left",
        bbox_to_anchor=(0.38, 0.83),
        **style,
    )
    error.add_artist(first)
    error.legend(
        lines,
        [rf"$k={k}$" for k in range(1, 5)],
        loc="upper left",
        bbox_to_anchor=(0.73, 0.81),
        **style,
    )


def weights(ax, data):
    sites = data["histogram"].shape[1]
    x = np.arange(1, sites + 1)
    ax.set_xlim(0, sites)
    ax.set_xticks(np.arange(0, sites + 1, 10 if sites >= 10 else 2))
    ax.set_ylim(0, 0.5)
    ax.set_xlabel("Weight k")
    ax.set_ylabel("Probability")
    inset = ax.inset_axes([0.35, 0.41, 0.4, 0.55])
    for level, color in enumerate(GREENS):
        ax.bar(
            x,
            data["histogram"][level],
            width=0.8,
            color=color,
            alpha=0.84,
            edgecolor="black",
            linewidth=0.8,
            label=rf"$L={level+1}$",
        )
        inset.plot(
            np.arange(1, 6),
            data["contribution"][level],
            linewidth=1.0,
            color=color,
            alpha=0.8,
            **MARKERS,
        )
    ax.legend(
        loc="upper right",
        frameon=False,
        handlelength=1.2,
        borderpad=0.15,
        handletextpad=0.3,
        labelspacing=0.13,
    )
    logarithmic(inset, 1e-6, 1e-1)
    inset.set_xticks(range(1, 6))
    inset.set_xlim(0.88, 5.12)
    inset.set_ylabel("Expected Contrib.", fontsize=13)
    inset.set_xlabel("Weight k", fontsize=13)
    inset.tick_params(labelsize=11)
    return inset


def plot(out, data):
    with plt.rc_context(
        {
            "font.family": "cmr10",
            "mathtext.fontset": "cm",
            "axes.formatter.use_mathtext": True,
            "axes.unicode_minus": False,
            "axes.labelsize": 18,
            "font.size": 14,
            "legend.fontsize": 12,
            "lines.linewidth": 2.1,
        }
    ):
        fig, panels = plt.subplots(1, 3, figsize=(15.5, 4.15))
        fig.subplots_adjust(
            left=0.076, right=0.989, top=0.935, bottom=0.195, wspace=0.35
        )
        error_and_time(*panels[:2], data)
        inset = weights(panels[2], data)
        for panel in [*panels, inset]:
            panel.set_axisbelow(True)
            panel.grid(visible=True, linewidth=0.45, color="black", alpha=0.10)
            panel.spines[["top", "right"]].set_visible(False)
            panel.tick_params(direction="in")
        for panel, label in zip(panels, ("(a)", "(b)", "(c)")):
            panel.text(
                -0.29, 1.01, label, transform=panel.transAxes, fontsize=18, va="center"
            )
        fig.savefig(out / "figure2.png", dpi=180)
        plt.close(fig)
