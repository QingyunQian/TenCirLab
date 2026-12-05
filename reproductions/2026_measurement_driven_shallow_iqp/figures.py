"""Paper-style views of the checkerboard, architecture spectrum and IQP collisions."""

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

BLUE = "#596fa0"
RED = "#b57979"
GRAY = "#999999"
STYLE = {
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "axes.edgecolor": "#aaa",
    "axes.linewidth": 0.75,
    "axes.axisbelow": True,
    "font.size": 10,
}


def architecture(path, lattice_path, spectra, edges):
    with plt.rc_context(STYLE):
        fig, (layout, ax) = plt.subplots(
            1, 2, figsize=(6.9, 2.85), gridspec_kw={"width_ratios": (0.92, 1.28)}
        )
        fig.subplots_adjust(left=0.055, right=0.98, bottom=0.18, top=0.89, wspace=0.34)
        side = int(np.sqrt(len(lattice_path)))
        y, x = np.divmod(lattice_path, side)
        layout.plot(x, y, color="#a2b4b5", lw=3.3, zorder=1)
        for i in range(side):
            layout.plot([0, side - 1], [i, i], ":", lw=0.65, color="#c4cece", zorder=0)
            layout.plot([i, i], [0, side - 1], ":", lw=0.65, color="#c4cece", zorder=0)
        layout.scatter(x[::2], y[::2], s=43, c="#617e83", zorder=3)
        layout.scatter(x[1::2], y[1::2], s=18, c="#b4c2c4", zorder=3)
        layout.legend(
            [
                Line2D([], [], ls="", marker="o", color="#617e83"),
                Line2D([], [], ls="", marker="o", markersize=4, color="#b4c2c4"),
            ],
            [r"$Q_i$", r"$\widetilde Q_i$"],
            loc="center right",
            bbox_to_anchor=(0.02, 0.5),
            fontsize=9,
            handlelength=0.8,
        )
        layout.set(aspect="equal", xlim=(-0.5, side - 0.65), ylim=(side - 0.55, -0.48))
        layout.axis("off")
        for group, color, label in zip(
            spectra,
            (BLUE, RED),
            (r"Dynamic circuits ($\mathfrak{D}=4$)", "w/o ancilla"),
        ):
            freq = np.histogram(group, bins=edges)[0]
            counts = freq / (freq.sum() * np.diff(edges))
            ax.stairs(counts, edges, fill=True, alpha=0.38, color=color, label=label)
        xx = np.linspace(0.002, 3.999, 450)
        line = ax.plot(
            xx,
            np.sqrt((4 - xx) / xx) / (2 * np.pi),
            "-.",
            color="#474747",
            lw=1.2,
            label="Marchenko–Pastur law",
        )[0]
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(
            [line, *handles[:2]],
            ["Marchenko–Pastur law", *labels[:2]],
            loc="upper right",
            fontsize=8,
            handlelength=1.8,
        )
        ax.set(
            xlabel="Eigenvalue",
            ylabel="Density",
            xlim=(-0.08, 4.2),
            ylim=(1e-4, 15),
            yscale="log",
            xticks=(0, 1, 2, 3, 4),
        )
        ax.grid(alpha=0.42)
        for a, letter in zip((layout, ax), ("a", "b")):
            a.text(-0.15, 1.025, f"({letter})", transform=a.transAxes, fontsize=11)
        fig.savefig(path, dpi=210)
        plt.close(fig)


def collision(path, rows):
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(3.8, 3.05))
        fig.subplots_adjust(left=0.2, right=0.98, top=0.84, bottom=0.18)
        models = ("MD IQP", "Z + CNOT", "Z + CZ + SWAP")
        labels = (
            "MD IQP",
            r"$Z_\theta$ + CNOT",
            r"$Z_\theta$ + $\mathrm{CZ}_\theta$ + SWAP",
        )
        marker = ("o", "2", "1")
        rng = np.random.default_rng(305)
        for i, (model, color) in enumerate(zip(models, (BLUE, RED, GRAY))):
            group = [z for z in rows if z["model"] == model]
            x = np.array([z["n"] for z in group]) + (0, 0.17, -0.17)[i]
            x = x + rng.normal(0, 0.12, len(x))
            y = np.array([z["absolute_deviation"] for z in group])
            ax.scatter(
                x,
                y,
                marker=marker[i],
                s=(3.0, 7.0, 7.0)[i],
                linewidths=0.45,
                alpha=(0.25, 0.3, 0.3)[i],
                color=color,
            )
        handles = [
            Line2D([], [], ls="", marker=m, color=c, markersize=4, label=l)
            for m, c, l in zip(marker, (BLUE, RED, GRAY), labels)
        ]
        ax.legend(
            handles=handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.04),
            ncol=3,
            fontsize=7,
            frameon=False,
            columnspacing=0.7,
            handlelength=0.9,
            handletextpad=0.25,
            borderpad=0.1,
        )
        sizes = sorted({z["n"] for z in rows})
        ax.set(
            xlabel=r"System size $n$",
            ylabel=r"$|\chi/\chi_{\mathrm{Haar}}-1|$",
            xlim=(min(sizes) - 1.5, max(sizes) + 1.5),
            ylim=(3e-4, 30),
            yscale="log",
            xticks=(6, 10, 14, 18, 22, 26) if max(sizes) == 25 else sizes,
        )
        ax.grid(alpha=0.42)
        ax.text(-0.22, 1.025, "(b)", transform=ax.transAxes, fontsize=11)
        fig.savefig(path, dpi=220)
        plt.close(fig)
