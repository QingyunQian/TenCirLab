"""Plots in the panel order, colors and units of the main text."""

import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Rectangle
import numpy as np

BLUE, RED = "#21678a", "#b4040b"
DYNAMICS = ("#a3aa85", "#3887bd", "#f4bd39", "#be1018")
INTERACTIONS = ("#79add4", "#fb8072")


def labeled(ax, label, outside=False):
    if outside:
        ax.text(
            -0.17, 1.07, f"({label})", transform=ax.transAxes, va="top", fontsize=13
        )
    else:
        ax.text(
            0.025, 0.96, f"({label})", transform=ax.transAxes, va="top", fontsize=12
        )
    ax.grid(True, linestyle=":", color="#888888", linewidth=0.45)
    ax.set_axisbelow(True)


def save(fig, out, name):
    fig.savefig(out / name, dpi=185, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def cartoon(ax, sites, baseline, selection, color):
    ax.plot(range(sites), [baseline] * sites, color="#563e37", linewidth=1, zorder=1)
    ax.add_patch(
        Rectangle(
            (selection[0] - 0.42, baseline - 0.28),
            len(selection) - 0.16,
            0.56,
            facecolor=color,
            alpha=0.65,
            zorder=0,
        )
    )
    ax.scatter(
        range(sites),
        [baseline] * sites,
        s=15,
        color="gray",
        edgecolors="#292929",
        linewidths=0.6,
        zorder=2,
    )
    ax.set_xlim(-0.55, sites - 0.45)
    ax.set_ylim(-0.5, 1.5)
    ax.axis("off")


def figure1(out, v):
    fig, (ax, schema) = plt.subplots(1, 2, figsize=(6.35, 2.4), layout="constrained")
    pairs = (len(v["cut_mean"]) - 1) // 2
    x = np.arange(2 * pairs + 1)
    ax.plot(
        x / (2 * pairs),
        np.minimum(x, 2 * pairs - x) * np.log(2) / pairs,
        "--",
        color="#358cc2",
        lw=1.4,
    )
    ax.plot(x / (2 * pairs), v["cut_mean"] / pairs, ".", color="#a4bedf", ms=1.8)
    ax.set(
        xlabel=r"$\ell/2N$",
        ylabel=r"$S_{\rm av}/N$",
        xlim=(0, 1),
        ylim=(0, 0.745),
        xticks=np.linspace(0, 1, 5),
        yticks=np.arange(5) * np.log(2) / 4,
    )
    ax.yaxis.set_major_formatter("{x:.3f}")
    ax.xaxis.set_major_formatter("{x:.2f}")
    labeled(ax, "a")
    inset = ax.inset_axes([0.57, 0.75, 0.39, 0.24])
    for i in range(5):
        inset.add_patch(
            Rectangle(
                (i - 0.5, -0.4),
                1,
                0.8,
                facecolor=plt.get_cmap("Blues")(0.9 - 0.16 * i),
                edgecolor="#a9b7c4",
                linewidth=0.4,
            )
        )
    inset.plot(
        range(6),
        [0] * 6,
        "o-",
        color="#666666",
        markeredgecolor="#222222",
        ms=3,
        lw=0.7,
    )
    inset.plot([0.5, 4.5], [-0.70, -0.70], "|-", color="#292929", lw=0.5, ms=3)
    inset.text(2.5, -0.83, r"$\ell$", ha="center", va="top", fontsize=7)
    inset.set(xlim=(-0.6, 5.6), ylim=(-1.7, 0.6))
    inset.axis("off")
    schema.set_facecolor("#f8f8f8")
    for edge in schema.spines.values():
        edge.set_color("#b3b3b3")
    for i in range(4):
        width = 7 - 2 * i
        schema.add_patch(
            Arc(
                (3.5, 0),
                width,
                width * 0.68,
                theta1=0,
                theta2=180,
                lw=1.2,
                color="#242424",
            )
        )
    schema.scatter(
        range(8), [0] * 8, s=55, facecolor="gray", edgecolor="#222222", zorder=2
    )
    schema.text(0.045, 0.96, "(b)", transform=schema.transAxes, va="top", fontsize=12)
    schema.add_patch(Arc((0.82, -1.31), 1, 1.0, theta1=0, theta2=180, color="#444444"))
    schema.scatter(
        [0.32, 1.32], [-1.31] * 2, s=15, facecolor="gray", edgecolor="#333333"
    )
    schema.text(
        1.75,
        -1.25,
        r"$\frac{1}{\sqrt{2}}\,\left(|\!\uparrow,\uparrow\rangle"
        r"+|\!\downarrow,\downarrow\rangle\right)$",
        va="center",
        fontsize=10,
    )
    schema.set(xlim=(-0.85, 7.7), ylim=(-1.8, 3.05), xticks=[], yticks=[])
    save(fig, out, "figure1.png")


def figure2(out, v):
    fig, axes = plt.subplots(1, 2, figsize=(6.65, 2.6), layout="constrained")
    for ax, key, letter in zip(axes, ("gue", "trans"), "ab"):
        e, s = v[key + "_e"], v[key + "_s"]
        for series, colour in zip(s, (BLUE, RED)):
            ax.scatter(e, series, s=1.9, c=colour, linewidths=0, rasterized=True)
        ids = [np.argmax(v["gue_overlap"])] if key == "gue" else np.argsort(s[0])[-2:]
        for series, colour in zip(s, (BLUE, RED)):
            ax.scatter(e[ids], series[ids], s=16, c=colour, linewidths=0)
        ax.set_xlabel(r"$E$", fontsize=14)
        ax.set(yticks=range(5), ylim=(-0.2, 4.43))
        ax.tick_params(labelsize=10)
        labeled(ax, letter)
    axes[0].set_ylabel(r"$S^{(2)}$", fontsize=14)
    axes[0].set(xticks=np.arange(-30, 31, 10), xlim=(-34, 34))
    axes[1].set(xticks=[-0.5, 0, 0.5], xlim=(-0.75, 0.75))
    inset = axes[0].inset_axes([0.22, 0.28, 0.53, 0.30])
    cartoon(inset, 8, 0.95, range(4), BLUE)
    cartoon(inset, 8, 0.05, range(2, 6), RED)
    axes[1].text(
        0.97,
        0.94,
        r"$J_x\ne J_y\ne J_z$",
        transform=axes[1].transAxes,
        ha="right",
        va="top",
        fontsize=9,
        bbox={
            "boxstyle": "round,pad=.18",
            "facecolor": "#f5f5f5",
            "edgecolor": "#bbbbbb",
            "linewidth": 0.6,
        },
    )
    save(fig, out, "figure2.png")


def figure3(out, v):
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.9), layout="constrained")
    a, b, c, d = axes.ravel()
    for ax, key in zip(axes.ravel(), "abcd"):
        labeled(ax, key, True)
    idx = np.argsort(v["broken_e"])
    a.plot(v["broken_e"][idx], v["broken_overlap"][idx], color=BLUE, lw=0.35)
    a.scatter(v["u1_e"], v["u1_overlap"], color=RED, s=6, edgecolors="none")
    a.set(
        xlabel=r"$E$",
        ylabel=r"$|\langle E_n|I\rangle|$",
        xlim=(-8.6, 8.6),
        ylim=(-0.015, 0.59),
        xticks=np.arange(-8, 9, 2),
        yticks=np.arange(0, 0.6, 0.1),
    )
    b.scatter(v["zero_e"], v["zero_s"], s=2, color=BLUE, linewidths=0)
    for en in (-1.125, 0.375):
        hits = np.isclose(v["zero_e"], en)
        b.scatter(v["zero_e"][hits], v["zero_s"][hits], s=9, color=RED, linewidths=0)
    b.set(
        xlabel=r"$E$",
        ylabel=r"$S^{(2)}$",
        xlim=(v["zero_e"].min() - 0.15, v["zero_e"].max() + 0.15),
        ylim=(-0.45, 4.55),
        xticks=[-4, -2, 0, 2, 4],
        yticks=range(5),
    )
    b.add_patch(
        Rectangle(
            (0.23, 0.045),
            0.52,
            0.46,
            transform=b.transAxes,
            facecolor="white",
            edgecolor="#333333",
            lw=0.55,
            zorder=4,
        )
    )
    inset = b.inset_axes([0.305, 0.145, 0.415, 0.33], zorder=5)
    ent = v["tower_entropy"]
    loc = np.arange(len(ent)) - (len(ent) - 1) / 2 + 0.375
    inset.plot(loc, ent, ".", color=BLUE, ms=2.5)
    mid = len(ent) // 2
    inset.plot(loc[mid], ent[mid], ".", color=RED, ms=4)
    inset.set(
        xticks=np.arange(np.floor(loc.min()), np.ceil(loc.max()) + 1),
        yticks=np.arange(np.ceil(ent.max()) + 1),
    )
    inset.grid(True, linestyle=":", linewidth=0.3, color="#888888")
    inset.tick_params(labelsize=5, pad=1, length=1.5)
    t = v["spin_t"]
    choices = (0, 0.125, 0.25, 0.5)
    for delta, colour, label in zip(
        choices, DYNAMICS, ("0.0", "0.125", "0.25", "0.50")
    ):
        j = np.flatnonzero(np.isclose(v["deltas"], delta))[0]
        c.plot(t, v["spin"][-1, j], color=colour, lw=1.05, label=f"$D={label}$")
        c.plot(
            t,
            0.5 + 0.5 * np.exp(-v["rate"][-1, j] * t),
            "--",
            color=colour,
            lw=0.65,
        )
    c.set(
        xlabel=r"$t$",
        ylabel=r"$\langle(S^x(t))^2\rangle/N$",
        xlim=(0, t[-1]),
        ylim=(-0.05, 1.05),
    )
    c.legend(loc="lower right", fontsize=6.7, framealpha=0.82)
    strength = v["deltas"][1:]
    for i, (size, colour) in enumerate(zip(v["sites"], DYNAMICS)):
        d.plot(
            strength,
            v["rate"][i, 1:],
            "o",
            mew=0.45,
            mec="#333333",
            ms=3.4,
            color=colour,
            label=f"$2N={size}$",
        )
        grid = np.linspace(strength[0], strength[-1], 80)
        d.plot(grid, v["alpha"][i] * grid**2, "--", color=colour, lw=0.65)
    d.set(
        xlabel=r"$D$",
        ylabel=r"$1/\tau$",
        xlim=(0.01, 0.525),
        ylim=(-0.008, 0.133),
        xticks=np.arange(0.1, 0.6, 0.1),
        yticks=np.arange(0, 0.126, 0.025),
    )
    d.yaxis.set_major_formatter("{x:.3f}")
    d.legend(loc="upper left", fontsize=6.7)
    d.text(
        0.95,
        0.11,
        r"$\tau^{-1}\sim\alpha\,D^2$",
        transform=d.transAxes,
        ha="right",
        fontsize=8,
        bbox={
            "boxstyle": "round,pad=.18",
            "facecolor": "#f5f5f5",
            "edgecolor": "#bbbbbb",
            "linewidth": 0.6,
        },
    )
    save(fig, out, "figure3.png")


def figure4(out, v):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.45), layout="constrained")
    t = v["ryd_t"]
    for ax, key, symbol, panel in zip(axes, ("ryd_x", "ryd_z"), "xz", "cd"):
        labeled(ax, panel, True)
        for curve, colour, style, title in zip(
            v[key], INTERACTIONS, ("-", "--"), ("n.n", "all-to-all")
        ):
            ax.plot(t, curve, style, color=colour, lw=0.9, label=title)
        ax.set(
            xlabel=r"$t\Omega$",
            ylabel=(
                rf"$\overline{{\langle\sigma_i^{symbol}(t)"
                rf"\sigma_{{\tilde{{i}}}}^{symbol}(t)\rangle}}$"
            ),
            xlim=(0, t[-1]),
            yticks=[-1, -0.5, 0],
        )
        ax.set_ylim((-1.06, 0.22) if symbol == "x" else (-1.06, 0.46))
    end = t <= 1.5
    axes[0].add_patch(
        Rectangle(
            (0.345, 0.035),
            0.645,
            0.55,
            transform=axes[0].transAxes,
            facecolor="white",
            edgecolor="#333333",
            lw=0.55,
            zorder=4,
        )
    )
    inset = axes[0].inset_axes([0.423, 0.135, 0.54, 0.415], zorder=5)
    for curve, colour, style in zip(v["ryd_x"], INTERACTIONS, ("-", "--")):
        inset.plot(t[end], curve[end], style, color=colour, lw=0.65)
    inset.set(
        xlim=(0, 1.5), ylim=(-1.06, 0.2), xticks=[0, 0.5, 1, 1.5], yticks=[-1, -0.5, 0]
    )
    inset.tick_params(labelsize=5.8, length=2, pad=1)
    inset.grid(True, ls=":", lw=0.3)
    axes[1].legend(fontsize=7, loc="lower right")
    save(fig, out, "figure4cd.png")


def draw(out, values):
    with plt.rc_context(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "font.size": 8,
            "axes.labelsize": 11,
            "axes.linewidth": 0.65,
            "xtick.major.size": 2.6,
            "ytick.major.size": 2.6,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
        }
    ):
        for plot in (figure1, figure2, figure3, figure4):
            plot(out, values)
