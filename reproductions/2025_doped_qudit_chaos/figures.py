"""Paper axes for Figures 1 and 2, plus a physical-circuit antiflatness check."""

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.ticker import NullLocator
import numpy as np


def save(fig, path):
    fig.savefig(path, dpi=180, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def magic(data, out):
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.99, wspace=0.20)
    gray = LogNorm(1, 80)
    colors = {3: ("Blues", 2048), 5: ("BuPu", 1024), 11: ("PuRd", 1048)}
    for d, (palette, limit) in colors.items():
        for size, curve in zip(data["sizes"], data[f"density{d}"]):
            color = plt.get_cmap(palette)(LogNorm(1, limit)(size))
            left.plot(data["grid"], curve, color=color, lw=2)
        left.axvline(
            data[f"qc{d}"], color=plt.get_cmap("Greys")(gray(2 * d)), ls="--", zorder=0
        )
    for size in data["sizes"]:
        left.plot(
            [], [], color=plt.get_cmap("Greys")(gray(size)), label=rf"$N={size}$", lw=2
        )
    for d, x, y in [(3, 0.86, 0.48), (5, 0.57, 0.68), (11, 0.30, 0.92)]:
        left.text(x, y, rf"$q_c({d})$", transform=left.transAxes, fontsize=17)
    left.set(ylabel=r"$m_\Omega$", xticks=[0, 1, 2, 3])
    left.set_yticks(np.arange(5) * 0.5)
    left.yaxis.set_major_formatter("${x:.1f}$")

    for n in data["chains"]:
        x = data[f"layers{n}"] / n
        right.plot(
            x,
            data[f"brick{n}"],
            "o",
            ms=8,
            label=rf"$N={n}$",
            color=plt.get_cmap("Blues")(LogNorm(1, 2048)(2 * n)),
        )
        last = n == data["chains"][-1]
        if last:
            right.plot(
                data["stairs"] / n,
                data["stair"],
                "^",
                ms=8,
                color=plt.get_cmap("BuPu")(LogNorm(1, 1024)(2 * n)),
                label=rf"$N={n}$",
            )
        right.plot(
            x,
            data[f"exact{n}"],
            "k--",
            alpha=0.7,
            lw=2,
            label=r"$\mathrm{Exact}$" if last else None,
        )
    right.set(ylabel=r"$M_\Omega$", xticks=[0, 2, 4])
    if data["chains"][-1] == 18:
        right.set_yticks([0, 5, 10, 15])
    right.yaxis.set_major_formatter("${x:g}$")
    for ax, label, loc in [(left, "a", "upper left"), (right, "b", "upper right")]:
        ax.set_xlabel(r"$q$")
        ax.xaxis.set_major_formatter("${x:g}$")
        ax.text(0.90, 0.05, f"$({label})$", transform=ax.transAxes, fontsize=23)
        ax.legend(
            loc=loc,
            bbox_to_anchor=(1, 0.96) if label == "b" else None,
            frameon=False,
            fontsize=17,
            handlelength=0.6,
            labelspacing=0.15,
            handletextpad=0.45,
        )
    save(fig, out / "figure1.png")


def chaos(data, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    fig.subplots_adjust(wspace=0.3, left=0.01, right=0.99, bottom=0.01, top=0.99)
    for ax, d, label, stride in zip(axes, (3, 5), ("a", "b"), (8, 10)):
        ax.axhline(1, linestyle="-.", color="black", zorder=0)
        for n in (8, 12, 16, 20, 24):
            q, ratio = data[f"otoc{d}_{n}"]
            ax.semilogy(
                q, ratio, color=plt.get_cmap("Purples")(n / 26), label=rf"$N={n}$"
            )
        ax.axvline(2 * data[f"qc{d}"], 0, 0.2, ls="--", color="C1", zorder=0)
        ax.set(
            xticks=np.linspace(0, 10, 5),
            xlim=(0, 10),
            xlabel=r"$N_T/N$" if d == 3 else r"$q$",
            ylabel=r"$\Delta\mathrm{OTOC}_6$",
        )
        ax.set_yticks(
            [10.0 ** (i * stride) for i in range(4)],
            [rf"$10^{{{i * stride}}}$" for i in range(4)],
        )
        ax.xaxis.set_major_formatter("${x:.1f}$")
        ax.tick_params(labelsize=19)
        ax.yaxis.set_minor_locator(NullLocator())
        ax.text(0.15, 0.90, rf"$({label})\ d={d}$", transform=ax.transAxes, fontsize=19)
        ax.legend(frameon=False, handlelength=1, loc="upper right", fontsize=18)
    save(fig, out / "figure2.png")


def antiflatness(data, out):
    fig, (magic_ax, flat_ax) = plt.subplots(
        1, 2, figsize=(10.6, 4.1), layout="constrained"
    )
    counts = data["counts"]
    zoom = flat_ax.inset_axes([0.23, 0.29, 0.31, 0.34])
    zoom.set(xlim=(3.5, 12.5), ylim=(0.93, 1.04), xticks=[4, 8, 12], yticks=[0.95, 1.0])
    zoom.tick_params(labelsize=10)
    for ax in (flat_ax, zoom):
        ax.axhline(1, color="0.5", lw=1, ls=":")
    for n, color, marker in zip(data["physical"], ("#6860a7", "#147fa1"), ("o", "^")):
        avg, error = data[f"mean{n}"], data[f"error{n}"]
        theory = data[f"global{n}"]
        haar = data[f"haar{n}"][0]
        for ax, x, y, se, line in [
            (
                magic_ax,
                counts / n,
                -np.log(avg[0]) / n,
                error[0] / (n * avg[0]),
                -np.log(theory[0]) / n,
            ),
            (flat_ax, counts, avg[2] / haar, error[2] / haar, theory[2] / haar),
            (zoom, counts, avg[2] / haar, error[2] / haar, theory[2] / haar),
        ]:
            ax.plot(np.r_[0, x], np.r_[0, line], "--", color=color, lw=1.6)
            ax.errorbar(
                x,
                y,
                yerr=se,
                fmt=marker,
                color=color,
                ms=4 if ax is zoom else 6,
                capsize=2,
                label=rf"$N={n}$",
            )
    magic_ax.set(xlabel=r"$N_T/N$", ylabel=r"$M_\Omega/N$")
    flat_ax.set(
        xlabel=r"$N_T$",
        ylabel=r"$\mathcal{F}/\mathcal{F}_{\rm Haar}"
        r"=\mathcal{A}/\mathcal{A}_{\rm Haar}$",
    )
    for ax, label in zip((magic_ax, flat_ax), ("a", "b")):
        ax.plot([], [], "--", color="0.3", label="Global Clifford")
        ax.text(
            0.94, 0.06, f"({label})", transform=ax.transAxes, ha="right", fontsize=15
        )
        ax.tick_params(labelsize=14)
        ax.legend(
            frameon=False, loc="lower right", bbox_to_anchor=(0.98, 0.14), fontsize=12
        )
    save(fig, out / "antiflatness.png")


def plot(data, out):
    with plt.rc_context(
        {
            "mathtext.fontset": "cm",
            "axes.formatter.use_mathtext": True,
            "font.family": "serif",
            "font.size": 21,
        }
    ):
        magic(data, out)
        chaos(data, out)
        antiflatness(data, out)
