"""Plot the numerical panels using the scales, symbols and ordering of the paper."""

import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.patches import Ellipse
import numpy as np

STYLE = {
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "axes.linewidth": 0.85,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "font.size": 12,
    "axes.labelsize": 14,
    "legend.frameon": False,
    "savefig.facecolor": "white",
}
COLORS = ["coral", "orange", "gold", "darkkhaki"]
MARKERS = ["v", "s", "D", "p"]


def _meson(axis, left, right, height, color):
    """Draw the two domain walls and the string between them."""
    x = np.linspace(left, right, 96)
    axis.plot(
        x,
        height + 0.018 * np.sin(np.linspace(0, 7 * np.pi, x.size)),
        color=color,
        lw=1.2,
    )
    axis.plot([left, right], [height] * 2, "o", ms=4.1, mec=color, mfc="white", mew=0.9)


def _impurity_schematic(axis):
    """Redraw the level cartoon of Fig. 3(a) in relative-energy coordinates."""
    axis.set(
        xlim=(0, 1),
        ylim=(0, 1),
        xticks=[],
        yticks=[0.49, 0.59],
        yticklabels=[r"$-\mu$", "0"],
        ylabel=r"$(\mathcal{E}-M)/T$",
    )
    axis.add_patch(
        Ellipse((0.19, 0.49), 0.32, 0.75, facecolor="#e8f2e6", edgecolor="none")
    )
    axis.axhline(0.59, color="0.2", ls="--", lw=1)
    for y in [0.23, 0.49, 0.76]:
        axis.plot([0.055, 0.31], [y, y], color="black", lw=1)
    _meson(axis, 0.09, 0.27, 0.785, "#1f77b4")
    _meson(axis, 0.065, 0.145, 0.515, "firebrick")
    _meson(axis, 0.215, 0.298, 0.515, "firebrick")
    axis.text(0.185, 0.25, "vac", ha="center", fontsize=10)
    axis.annotate(
        "",
        xy=(0.32, 0.49),
        xytext=(0.32, 0.23),
        arrowprops={"arrowstyle": "<->", "color": "forestgreen", "lw": 1},
    )
    axis.text(0.335, 0.36, r"$\Lambda$", color="forestgreen", va="center")
    x = np.linspace(0.53, 0.95, 100)
    axis.plot(
        x,
        0.425 + 0.165 * np.cos(2 * np.pi * (x - 0.53) / 0.42),
        color="firebrick",
        lw=1,
    )
    axis.plot([0.53, 0.95], [0.425, 0.425], color="firebrick", lw=0.7, ls="--")
    axis.annotate(
        "",
        xy=(0.53, 0.59),
        xytext=(0.53, 0.425),
        arrowprops={"arrowstyle": "<->", "color": "firebrick", "lw": 0.9},
    )
    axis.text(0.49, 0.50, r"$2T$", ha="right", color="firebrick", fontsize=10)
    axis.text(0.74, 0.47, "Bath", ha="center", color="firebrick", fontsize=12)
    _meson(axis, 0.68, 0.80, 0.34, "firebrick")
    axis.annotate(
        "",
        xy=(0.65, 0.34),
        xytext=(0.35, 0.46),
        arrowprops={"arrowstyle": "-|>", "connectionstyle": "arc3,rad=0.22", "lw": 1},
    )
    axis.text(0.44, 0.075, "Impurity", ha="center", color="forestgreen", fontsize=12)
    axis.text(0.035, 0.963, "(a)", transform=axis.transAxes, va="top", fontsize=16)


def plot_graph(data, path):
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(6.6, 4.85))
        fig.subplots_adjust(
            left=0.13, right=0.89, top=0.94, bottom=0.13, wspace=0.23, hspace=0.42
        )
        for index, (spectrum, dynamics) in enumerate(axes.T):
            spectrum.set_title(["(b)", "(c)"][index], loc="left", pad=4)
            dynamics.set_title(["(d)", "(e)"][index], loc="left", pad=4)
            band = data["bands"][index]
            points = spectrum.scatter(
                np.broadcast_to(data["momentum"][:, None], band.shape),
                band,
                c=data["band_ipr"][index],
                s=15,
                cmap="viridis",
                norm=colors.Normalize(0, 1),
                linewidths=0,
            )
            spectrum.set(xlim=(-1.1, 1.1), xticks=[-1, 0, 1], xlabel=r"$k/\pi$")
            spectrum.set_yticks([-5, 0] if index == 0 else [-20, 0])
            spectrum.margins(y=0.05)
            dynamics.semilogx(
                data["vt"],
                data["full"][index],
                color="#1f77b4",
                lw=1.05,
                label="Ising",
                rasterized=True,
            )
            dynamics.semilogx(
                data["vt"],
                data["effective"][index],
                color="tomato",
                lw=0.9,
                ls="--",
                label="Effective",
            )
            dynamics.set(
                xlim=(0.00102, 54.5),
                ylim=(-0.05, 1.05),
                xticks=[0.1, 10],
                yticks=[0, 0.5, 1],
                xlabel=r"Time $vt$",
            )
            dynamics.minorticks_off()
            dynamics.set_yticklabels(["0.0", "0.5", "1.0"])
        axes[0, 0].set_ylabel(r"$(E-m_4)/v$")
        axes[1, 0].set_ylabel(r"$P$")
        axes[1, 1].legend(loc="lower left", fontsize=10)
        position = axes[0, 1].get_position()
        cax = fig.add_axes([position.x1 + 0.017, position.y0, 0.012, position.height])
        fig.colorbar(points, cax=cax, ticks=[0, 0.5, 1])
        cax.set_title("IPR", fontsize=9)
        fig.savefig(path, dpi=180)
        plt.close(fig)


def plot_impurity(data, path):
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(6.35, 5.15))
        fig.subplots_adjust(
            left=0.125, right=0.976, top=0.975, bottom=0.115, wspace=0.45, hspace=0.37
        )
        _impurity_schematic(axes[0, 0])
        ipr, collapse, memory = axes[0, 1], axes[1, 0], axes[1, 1]
        coupling = data["coupling"]
        for i, (n, color, marker) in enumerate(zip(data["sizes"], COLORS, MARKERS)):
            label = rf"$N={n}$"
            ipr.semilogy(
                coupling,
                data["impurity_ipr"][i],
                color=color,
                lw=1.7,
                alpha=0.85,
                label=label,
            )
            x = data["collapse_x"][i]
            visible = np.abs(x) < 54
            collapse.plot(
                x[visible],
                data["collapse_y"][i, visible],
                linestyle="none",
                marker=marker,
                ms=4.8,
                color=color,
                alpha=0.58,
                label=label,
            )
        ipr.set(
            xlim=(-0.5, 10.5),
            xticks=[0, 5, 10],
            xlabel=r"$\Lambda/T$",
            ylabel=r"$\mathrm{IPR}(\Lambda)$",
        )
        ipr.set_yticks([0.01, 0.1, 1])
        ipr.legend(loc="lower right", fontsize=9)
        collapse.set(
            xlim=(-50, 50),
            ylim=(-5, 100),
            xticks=[-50, 0, 50],
            yticks=[0, 50, 100],
            xlabel=r"$(\Lambda-\Lambda_c)N^{1/\nu}$",
            ylabel=r"$N^{\zeta/\nu}\mathrm{IPR}(\Lambda)$",
        )
        collapse.legend(loc="upper left", bbox_to_anchor=(0, 0.86), fontsize=9)
        memory.axvline(data["scaling"][0], ls="--", color="0.55", lw=1.1)
        memory.plot(data["memory_coupling"], data["memory"], lw=1.8, color="#1f77b4")
        memory.set(
            xlim=(-0.5, 10.5),
            ylim=(-0.05, 1.04),
            xticks=[0, 5, 10],
            yticks=[0, 0.5, 1],
            xlabel=r"$\Lambda/T$",
            ylabel=r"$\mathcal{M}(\Lambda)$",
        )
        memory.set_yticklabels(["0.0", "0.5", "1.0"])
        for axis, letter in [(ipr, "b"), (collapse, "c"), (memory, "d")]:
            axis.text(
                0.027,
                0.963,
                f"({letter})",
                transform=axis.transAxes,
                va="top",
                fontsize=14,
            )
        fig.savefig(path, dpi=180)
        plt.close(fig)
