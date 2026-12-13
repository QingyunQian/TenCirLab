"""Time-domain and spectral comparisons for the kicked Ising model."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


def _save(fig, path):
    fig.savefig(path, dpi=165, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def _time_axis(ax, letter, stop, ylabel=False):
    ax.set_title(letter, loc="left", fontweight="bold", fontsize=12, pad=3)
    ax.set(xlim=(0, stop), ylim=(-1, 1), xlabel=r"$t/T$")
    ax.set_xticks(np.linspace(0, stop, 6))
    ax.set_yticks(np.arange(-1, 1.1, 0.5))
    ax.tick_params(labelleft=ylabel, direction="out", length=3, pad=2)
    if ylabel:
        ax.set_ylabel(r"$\langle\hat Z_{\rm avg}(t)\rangle$")
    ax.grid(color="0.82", linewidth=0.45)
    ax.set_axisbelow(True)


def _data(ax, values, color, marker, label, start=0, size=3.1):
    ax.plot(
        np.arange(len(values)) + start,
        values,
        marker=marker,
        color=color,
        ms=size,
        mec="black",
        mew=0.4,
        lw=0.55,
        label=label,
    )


def _errorbar(ax, values, err, color, marker, label, start=0, size=3.4):
    ax.errorbar(
        np.arange(len(values)) + start,
        values,
        yerr=err,
        marker=marker,
        color=color,
        ecolor="#c97a00",
        ms=size,
        mec="black",
        mew=0.4,
        lw=0.65,
        elinewidth=0.75,
        capsize=1.8,
        capthick=0.65,
        label=label,
        zorder=3,
    )


def validation(v, ref, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.45), layout="constrained")
    for ax, label, n in zip(axes, "bd", [v["patch_size"], 133]):
        _time_axis(ax, label, 50, True)
        ax.text(0.97, 0.96, rf"$L={n}$", transform=ax.transAxes, ha="right", va="top")
    if ref is not None:
        if v["patch_size"] == 28:
            axes[0].plot(
                np.arange(len(ref["statevector28"])) + 1,
                ref["statevector28"],
                marker="s",
                color="0.15",
                mfc="none",
                mec="0.15",
                mew=0.85,
                ms=4.8,
                lw=0.55,
                label="Paper, state vector",
                zorder=2,
            )
            _errorbar(
                axes[0],
                ref["mitigated28"],
                ref["mitigated28_err"],
                "#ffb216",
                "D",
                "Paper, ibm_torino",
            )
        _data(axes[1], ref["tn100"], "#55b860", "^", r"Paper, $\chi=100$", 1)
        _data(axes[1], ref["tn200"], "#2578bd", "v", r"Paper, $\chi=200$", 1)
        _errorbar(
            axes[1],
            ref["mitigated133"],
            ref["mitigated133_err"],
            "#ffb216",
            "D",
            "Paper, ibm_torino",
        )
    _data(axes[0], v["small"], "#c83232", "o", "TCNG, state vector", size=2.6)
    _data(axes[1], v["large"], "#c83232", "o", rf"TCNG, $\chi={v['chi']}$", size=2.6)
    for ax, ncol in zip(axes, (2, 2)):
        ax.legend(
            frameon=False,
            loc="lower right",
            ncol=ncol,
            fontsize=8,
            handlelength=1.4,
            columnspacing=1.0,
        )
    _save(fig, out / "figure1.png")


def dynamics(v, ref, out):
    fig, axes = plt.subplots(4, 3, figsize=(11.0, 10.7), layout="constrained")
    for i, x in enumerate(v["x"]):
        for j, field in enumerate(["0", r"0.5\pi", r"\pi"]):
            ax = axes[i, j]
            values = v["grid"][i, 4 * j] if i < 3 else v["thermal"][j]
            _time_axis(ax, "abcdefghijkl"[3 * i + j], len(values) - 1, j == 0)
            if ref is not None:
                _data(ax, ref["raw"][i, j], "#13cce5", "o", "Raw (paper)", size=2.5)
                _data(
                    ax,
                    ref["mitigated"][i, j],
                    "#ffb216",
                    "D",
                    "Mitigated (paper)",
                    size=2.7,
                )
            _data(ax, values, "#624399", "o", rf"TCNG, $K={v['cluster']}$", size=2.1)
            ax.text(
                0.975,
                0.977,
                rf"$\theta_x={x:g}\pi,\theta_z={field}$",
                ha="right",
                va="top",
                transform=ax.transAxes,
                fontsize=10,
                bbox={
                    "facecolor": "white",
                    "edgecolor": "none",
                    "pad": 0.5,
                    "alpha": 0.88,
                },
            )
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=3,
        frameon=False,
    )
    _save(fig, out / "figure2.png")


def spectra(v, ref, out):
    fig = plt.figure(figsize=(10.6, 7.6))
    grid = fig.add_gridspec(2, 6, hspace=0.36, wspace=0.8, height_ratios=[1, 0.92])
    for i, marker in enumerate("sdo"):
        ax = fig.add_subplot(grid[0, 2 * i : 2 * i + 2])
        ax.set_title("abc"[i], loc="left", fontweight="bold", pad=3)
        ax.set(
            xlim=(0, 1),
            ylim=(0, 1.25),
            xticks=[0, 0.5, 1],
            yticks=[0, 0.5, 1],
            xlabel=r"$\omega T/2\pi$",
        )
        ax.tick_params(labelleft=not i)
        if not i:
            ax.set_ylabel(r"$\tilde Z(\omega)$")
        for j, row in enumerate(v["spectrum"][i]):
            ax.axhline(0.1 * j, c="0.65", lw=0.4)
            ax.plot(
                np.arange(100) / 100,
                row + 0.1 * j,
                marker=marker,
                ms=2.2,
                mec="k",
                mew=0.45,
                lw=0.8,
            )
        ax.text(
            0.96,
            0.97,
            rf"$\theta_x={v['x'][i]:g}\pi$",
            ha="right",
            va="top",
            transform=ax.transAxes,
        )
        for x, y, t, label in [
            (0.1, 0, 0.92, "0"),
            (0.25, 0.4, 1.03, r"0.5\pi"),
            (0.4, 0.8, 1.13, r"\pi"),
        ]:
            ax.annotate(
                rf"$\theta_z={label}$",
                (x, y + 0.015),
                (x, t),
                fontsize=8,
                ha="center",
                arrowprops={"arrowstyle": "->", "lw": 0.65},
            )
    left = fig.add_subplot(grid[1, :])
    left.set_title("d", loc="left", fontweight="bold", pad=3)
    left.set(
        xlim=(0.09, 0.21),
        ylim=(0, 0.105),
        xticks=[0.1, 0.15, 0.2],
        yticks=[0, 0.05, 0.1],
        xlabel=r"$2\epsilon/\pi$",
        ylabel=r"$\omega_{\rm env} T/2\pi$",
    )
    eps = 1 - v["x"][:3]
    for i, (j, m, c) in enumerate(
        zip(
            [2, 3, 4, 5, 8],
            "osd^D",
            ["#ed9700", "magenta", "#2283e2", "green", "crimson"],
        )
    ):
        zlabel = [r"0.25\pi", r"0.375\pi", r"0.5\pi", r"0.625\pi", r"\pi"][i]
        left.plot(
            eps,
            v["frequency"][:, j],
            m + "-",
            c=c,
            ms=6,
            lw=1.35,
            label=rf"$\theta_z={zlabel}$",
        )
        if ref is not None:
            left.plot(eps, ref["frequency"][:, i], m, c=c, mfc="none", mew=1.1, ms=10)
    left.legend(
        loc="upper left",
        ncol=2,
        frameon=False,
        fontsize=9,
        columnspacing=1.0,
        handlelength=1.8,
    )
    if ref is not None:
        fig.legend(
            [
                Line2D([], [], color="0.2", marker="o", lw=1.2),
                Line2D([], [], color="0.2", marker="o", mfc="none", lw=0, ms=8),
            ],
            [rf"TCNG, $K={v['cluster']}$", "Paper (d)"],
            loc="lower center",
            frameon=False,
            ncol=2,
        )
    _save(fig, out / "figure3.png")


def chain_control(v, ref, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.65), layout="constrained")
    for i, ax in enumerate(axes):
        _time_axis(ax, "ab"[i], 50, not i)
        ax.text(
            0.96,
            0.96,
            rf"$\theta_x={v['x'][2*i]}\pi,\theta_z=0.5\pi$",
            transform=ax.transAxes,
            ha="right",
            va="top",
        )
        if ref is not None:
            _data(
                ax, ref["chain_mitigated"][i], "#ffb216", "D", "ibm_torino (mitigated)"
            )
            _data(
                ax, ref["mps500"][i], "#1660cb", "x", r"Paper MPS $\chi=500$", size=4.5
            )
            _data(ax, ref["mps1000"][i], "#9256c3", "d", r"Paper MPS $\chi=1000$")
        _data(
            ax, v["chain"][i], "#079172", "o", rf"TCNG MPS $\chi={v['bond']}$", size=2.6
        )
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=4,
        frameon=False,
        fontsize=9,
    )
    _save(fig, out / "figureS15.png")


def plot(values, out):
    path = Path(__file__).resolve().parent / "reference" / "readings.npz"
    ref = np.load(path) if path.is_file() else None
    with plt.rc_context(
        {
            "font.size": 10,
            "axes.labelpad": 1,
            "axes.linewidth": 0.8,
            "xtick.major.pad": 2,
            "ytick.major.pad": 2,
        }
    ):
        validation(values, ref, out)
        dynamics(values, ref, out)
        spectra(values, ref, out)
        chain_control(values, ref, out)
