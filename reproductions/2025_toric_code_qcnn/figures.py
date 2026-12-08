"""Draw the phase-recognition figures in their published layouts."""

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import AutoMinorLocator

COLORS = ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#7f7f7f", "#17becf")
SHADE = "#e6eff6"
CRITICAL = "#d62728"
STYLE = {"font.family": "serif", "mathtext.fontset": "cm", "font.size": 10}


def highlight(ax, boundary):
    ax.axvspan(ax.get_xlim()[0], boundary, color=SHADE, zorder=0)
    ax.axvline(boundary, color=CRITICAL, lw=0.8, zorder=1)


def curves(ax, x, values, errors, *, crosses):
    for depth, (mean, error) in enumerate(zip(values.T, errors.T)):
        ax.errorbar(
            x,
            mean,
            yerr=error,
            color=COLORS[depth],
            linewidth=0.95,
            elinewidth=0.6,
            marker="x" if crosses else None,
            markersize=4,
            markeredgewidth=0.7,
            label=rf"$d={depth}$",
        )


def ticks(ax):
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.tick_params(which="minor", length=2)


def phase_z(out, data):
    fig, ax = plt.subplots(figsize=(5.1, 3.42), layout="constrained")
    ax.set(
        xlim=(0.05, 1.03),
        ylim=(-0.10, 1.05),
        xlabel=r"$h_Z$",
        ylabel=r"$\langle\mathrm{QCNN}\rangle$",
        xticks=np.arange(0.2, 1.01, 0.2),
        yticks=np.arange(0, 1.01, 0.25),
    )
    highlight(ax, 0.34)
    x, values, errors = (data[f"z_{name}"] for name in ("field", "mean", "error"))
    curves(ax, x, values, errors, crosses=True)
    inset = ax.inset_axes([0.64, 0.54, 0.35, 0.44])
    inset.set(
        xlim=(0.285, 0.385),
        ylim=(-0.10, 1.05),
        xticks=[0.30, 0.35],
        yticks=[0, 0.5, 1],
        xticklabels=["0.30", "0.35"],
        yticklabels=["0.0", "0.5", "1.0"],
    )
    highlight(inset, 0.34)
    curves(inset, x, values, errors, crosses=True)
    inset.tick_params(labelsize=7)
    ticks(ax)
    ticks(inset)
    ax.legend(loc="lower left", fontsize=8)
    fig.savefig(out / "figure3.png", dpi=180)
    plt.close(fig)


def noise_panel(out, data, prefix, *, threshold, label, filename):
    fig, ax = plt.subplots(figsize=(5.1, 3.42), layout="constrained")
    ax.set(
        xlim=(0, 0.071),
        ylim=(-0.10, 1.05),
        xlabel=label,
        ylabel=r"$\langle\mathrm{QCNN}\rangle$",
        xticks=[0, 0.02, 0.04, 0.06],
        yticks=np.arange(0, 1.01, 0.25),
    )
    highlight(ax, threshold)
    x, values, errors = (data[f"{prefix}_{name}"] for name in ("rate", "mean", "error"))
    curves(ax, x, values, errors, crosses=False)
    ticks(ax)
    ax.legend(loc="lower left", fontsize=8)
    fig.savefig(out / filename, dpi=180)
    plt.close(fig)


def phase_y(out, data):
    fig, axes = plt.subplots(
        1, 2, figsize=(9.0, 3.58), sharey=True, layout="constrained"
    )
    for ax, prefix, title in zip(
        axes,
        ("y_unpaired", "y_paired"),
        ("(a) Uncorrelated Pooling", "(b) Correlated Pooling"),
    ):
        ax.set(
            xlim=(0.05, 1.55),
            ylim=(-0.10, 1.05),
            xlabel=r"$h_Y$",
            title=title,
            xticks=np.arange(0.25, 1.51, 0.25),
            yticks=np.arange(0, 1.01, 0.20),
        )
        highlight(ax, 1)
        x, values, errors = (
            data[f"{prefix}_{name}"] for name in ("field", "mean", "error")
        )
        curves(ax, x, values, errors, crosses=True)
        inset = ax.inset_axes([0.115, 0.18, 0.36, 0.43])
        inset.set(
            xlim=(0.6, 1.2),
            ylim=(0.30, 1.00),
            xticks=[0.6, 0.8, 1.0, 1.2],
            yticks=[0.50, 0.75, 1.00],
            yticklabels=["0.50", "0.75", "1.00"],
        )
        highlight(inset, 1)
        curves(inset, x, values, errors, crosses=True)
        inset.tick_params(labelsize=7, length=2)
        ticks(ax)
        ax.legend(loc="upper right", fontsize=8)
    axes[0].set_ylabel(r"output $\langle M^d\rangle$")
    fig.savefig(out / "figure5.png", dpi=180)
    plt.close(fig)


def draw(out, data):
    """Draw the published data panels with their original depths and markers."""
    with mpl.rc_context(STYLE):
        phase_z(out, data)
        noise_panel(
            out,
            data,
            "pauli_z",
            threshold=0.0228,
            label=r"$p_Z$",
            filename="figure4.png",
        )
        phase_y(out, data)
        noise_panel(
            out,
            data,
            "pauli_y",
            threshold=0.0348,
            label=r"$p_Y$",
            filename="figure_s9.png",
        )
