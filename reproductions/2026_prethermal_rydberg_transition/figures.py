"""Numerical panels of the one-dimensional Rydberg quench in Nature 659, 324."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

DELTA = r"$\Delta/\Omega$"
ZZ = r"$\langle\hat{O}_{ZZ}\rangle$"
MEAN_ZZ = r"$\overline{\langle\hat{O}_{ZZ}\rangle}$"
BLUE, GREEN, RED, ORANGE = "#617fba", "#658981", "#ab484e", "#e49361"
RING_TONES = ("#bad2c9", "#9bbab1", "#7d9d93", "#658981", "#547b70", "#476c62")
BURGUNDY = ("#f0d3c8", "#e7aca0", "#d58273", "#b65143", "#84362d")
CHI_TONES = (
    "#f9e4d3",
    "#eab392",
    "#ce826b",
    "#b85f58",
    "#a94651",
    "#872c3d",
    "#1a172c",
)
SHORT_CMAP = LinearSegmentedColormap.from_list(
    "quench_time", ("#160f1b", "#642938", "#ad515a", "#e09c88", "#f6d6b2")
)
SOURCE = Path(__file__).resolve().parent / "reference" / "published.npz"


def panel(ax, letter, x=-0.115):
    ax.text(
        x,
        1.03,
        letter,
        transform=ax.transAxes,
        fontweight="bold",
        fontsize=13,
        va="bottom",
        ha="left",
    )


def line(ax, x, y, color, marker="o", **kwargs):
    return ax.plot(
        x,
        y,
        color=color,
        marker=marker,
        markersize=3.1,
        markeredgecolor=np.multiply(mpl.colors.to_rgb(color), 0.72),
        markeredgewidth=0.35,
        linewidth=0.85,
        **kwargs,
    )[0]


def detuning(ax):
    ax.set(xlabel=DELTA, xlim=(-4.10, 6.10), xticks=(-4, -2, 0, 2, 4, 6))


def figure2(v, experiment):
    fig = plt.figure(figsize=(8.2, 5.8), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=(1, 1.15), height_ratios=(0.96, 1))
    a = fig.add_subplot(grid[0, 0])
    b = fig.add_subplot(grid[0, 1])
    d = fig.add_subplot(grid[1, :])
    detuning(a)
    phase = a.pcolormesh(
        v["map_delta"],
        v["map_radius"],
        v["map_zz"],
        cmap="YlGnBu_r",
        vmin=-0.10,
        vmax=0.90,
        shading="nearest",
        rasterized=True,
    )
    color_scale = fig.colorbar(phase, ax=a, pad=0.015, fraction=0.045)
    color_scale.ax.set_xlabel(MEAN_ZZ, fontsize=9)
    color_scale.ax.xaxis.set_label_coords(1.0, -0.10)
    a.axhline(1.4, color="#ce5857", ls=(0, (2, 2)), lw=0.75)
    radii = np.linspace(1.2, 1.6, 100)
    a.plot(radii**6 / 2, radii, "--", color="#787878", lw=0.72)
    a.set(
        xlim=(-4.16, 6.16),
        ylim=(1.197, 1.603),
        ylabel=r"$R_b/a$",
        yticks=(1.2, 1.3, 1.4, 1.5, 1.6),
    )
    dx = v["trace_delta"]
    for i, x in enumerate(dx):
        a.plot(x, 1.4, "x", color="#d6504c", ms=5.5, mew=1.3)
        a.annotate(
            "ABCD"[i] + "′",
            (x, 1.4),
            xytext=(0, -12),
            textcoords="offset points",
            ha="center",
            color="#ba403d",
            fontsize=8,
            fontweight="bold",
        )
    a.text(
        0.73, 0.83, r"$V_1=2\Delta$", color="#494949", transform=a.transAxes, fontsize=8
    )
    a.text(0.035, 0.055, "Numerics", transform=a.transAxes, fontsize=8)
    n = int(v.get("ring_n", 16))
    ring = a.inset_axes([0.025, 0.52, 0.255, 0.47])
    angle = 2 * np.pi * np.arange(n) / n
    ring.scatter(
        np.cos(angle),
        np.sin(angle),
        s=7,
        facecolors="white",
        edgecolors="black",
        lw=0.48,
    )
    for i in (0, 1, 2, 3, 4, n - 1):
        ring.text(
            1.35 * np.cos(angle[i]),
            1.35 * np.sin(angle[i]),
            str(i + 1),
            ha="center",
            va="center",
            fontsize=5.6,
        )
    ring.set(xlim=(-1.25, 1.60), ylim=(-1.22, 1.51), aspect="equal")
    ring.set_axis_off()
    b.set(
        xlim=(-0.08, 4.30),
        ylim=(-0.66, 1.06),
        yticks=(0, 1),
        xticks=range(5),
        xlabel=r"Time $t$ (µs)",
        ylabel=ZZ,
    )
    proper_labels = (("A′", 0.97), ("B′", 0.03), ("C′", 0.47), ("D′", 0.82))
    for i, y in enumerate(v["trace_zz"]):
        b.plot(v["trace_t"], y, color=RING_TONES[2 + i], lw=0.85)
        label, level = proper_labels[i]
        b.text(4.05, level, label, color="#ba403d", fontweight="bold", fontsize=8)
    b.text(0.48, 0.04, "Numerics", transform=b.transAxes, fontsize=8)
    detuning(d)
    d.axvspan(-4.15, 0.2, color="#f5e0e0", lw=0)
    d.axvspan(0.2, 6.15, color="#fcebc9", lw=0)
    if experiment is not None:
        d.errorbar(
            experiment["exp_delta"],
            experiment["exp_zz"],
            yerr=experiment["exp_sem"],
            fmt="d-",
            color=BLUE,
            mfc="#a1b8db",
            mec=BLUE,
            mew=0.45,
            ms=3.2,
            lw=0.7,
            elinewidth=0.7,
            label="Time average (experiment)",
        )
    line(
        d,
        v["cut_delta"],
        v["cut_zz"],
        GREEN,
        marker="d",
        label="Time average (numerics)",
    )
    line(
        d,
        v["thermal_blockade_delta"],
        v["thermal_blockade"],
        ORANGE,
        marker="^",
        label="Thermal blockade (numerics)",
    )
    line(
        d,
        v["thermal_full_delta"],
        v["thermal_full"],
        RED,
        marker="D",
        label="Thermal full (numerics)",
    )
    d.set(ylabel=MEAN_ZZ, ylim=(-0.27, 1.025), yticks=(0, 0.5, 1))
    handles, labels = d.get_legend_handles_labels()
    if experiment is not None:
        handles.insert(0, handles.pop(labels.index("Time average (experiment)")))
    d.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0.01, 1.005),
        ncol=2,
        fontsize=8.2,
        borderaxespad=0,
        handlelength=1.25,
        columnspacing=1.8,
    )
    d.annotate(
        "",
        xy=(1.18, 0.82),
        xytext=(-0.81, 0.82),
        arrowprops={"arrowstyle": "<->", "lw": 0.65},
    )
    d.text(-0.27, 0.88, "Thermal", ha="right", fontsize=8)
    d.text(0.40, 0.88, "Prethermal", fontsize=8)
    for ax, letter, offset in ((a, "a", -0.16), (b, "b", -0.13), (d, "d", -0.075)):
        panel(ax, letter, offset)
    return fig


def island_note(ax, x, y, pattern):
    positions = x + 0.19 * (np.arange(len(pattern)) - 0.5 * (len(pattern) - 1))
    for i, (site, char) in enumerate(zip(positions, pattern)):
        if char == "…":
            ax.text(site, y, "…", ha="center", va="center", fontsize=8)
            continue
        if i and pattern[i - 1] != "…":
            ax.plot(positions[i - 1 : i + 1], [y, y], color="#37334e", lw=0.55)
        ax.plot(
            site,
            y,
            marker="o",
            ms=3.15,
            mec="#37334e",
            mew=0.8,
            mfc="#b54b62" if char == "1" else "white",
            zorder=3,
        )


def figure3(v):
    fig, ax = plt.subplots(figsize=(6.65, 2.55), layout="constrained")
    detuning(ax)
    for i, (y, c) in enumerate(zip(v["island"], (BLUE, "#c5868f", GREEN)), 1):
        line(ax, v["island_delta"], y, c, label=rf"$\hat{{O}}_L^{{({i})}}$")
    ax.set(
        ylim=(-0.014, 0.288),
        yticks=(0, 0.1, 0.2),
        ylabel=r"Time average of $\langle\hat{O}_L^{(k)}\rangle$",
    )
    ax.text(
        0.018, 0.89, rf"Numerics, $N={int(v.get('ring_n',16))}$", transform=ax.transAxes
    )
    # Product configurations attached to the three island resonances in the paper.
    island_note(ax, 2.4, 0.205, "010…0110")
    island_note(ax, 5.0, 0.245, "0110")
    ax.text(5, 0.220, "+", ha="center", va="center")
    island_note(ax, 5.0, 0.197, "010…01110")
    island_note(ax, 5.0, 0.121, "01110")
    for x, y in ((2.4, 0.177), (5.0, 0.172), (5.0, 0.095)):
        ax.text(x, y, r"$+\;\cdots$", ha="center", va="center", fontsize=8)
    for xs, ys in (
        ([2.4, 2.4], [0.108, 0.163]),
        ([3.7, 3.7, 4.03], [0.10, 0.218, 0.218]),
        ([5.0, 5.0], [0.059, 0.079]),
    ):
        ax.plot(xs, ys, lw=0.7, ls=(0, (3, 3)), color=RED)
    ax.legend(
        loc="upper right",
        bbox_to_anchor=(1.0, 1.24),
        ncol=3,
        fontsize=8,
        handlelength=1.2,
        columnspacing=1.5,
    )
    panel(ax, "b", -0.09)
    return fig


def figure9(v):
    fig, axes = plt.subplots(2, 2, figsize=(8.1, 5.85), layout="constrained")
    a, b, c, d = axes.flat
    for ax in (a, b, c):
        detuning(ax)
        ax.set(ylim=(-0.24, 1.01), yticks=(0, 0.5, 1))
    for y, col, sym in zip(v["ed9_obs"], (BLUE, GREEN, ORANGE), ("nn", "ZZ", "XX")):
        line(a, v["ed9_delta"], y, col, label=rf"$\hat{{O}}_{{{sym}}}$")
    a.set_ylabel(r"Time average of $\langle\hat{O}\rangle$")
    a.legend(
        loc="lower left", ncol=3, fontsize=8.2, handlelength=1.2, columnspacing=1.0
    )
    for i, (n, y) in enumerate(zip(v["sizes"], v["size_zz"])):
        line(b, v["size_delta"], y, RING_TONES[i], label=str(int(n)))
    b.legend(
        loc="lower left",
        fontsize=8.2,
        title=r"System size $N$",
        title_fontsize=8.5,
        handlelength=1.2,
        ncol=2,
        columnspacing=0.7,
    )
    b.set_ylabel(r"Time average of $\langle\hat{O}_{ZZ}\rangle$")
    norm = mpl.colors.Normalize(0, 0.5)
    for time, y in zip(v["short_t"], v["short_zz"]):
        c.plot(v["time_delta"], y, color=SHORT_CMAP(norm(time)), lw=0.65)
    c.plot(
        v["time_delta"],
        v["long_zz"],
        color="#24252a",
        ls=(0, (3, 2.7)),
        lw=0.8,
        label=r"$t_f=100$ µs",
    )
    c.plot(
        v["diag_delta"],
        v["diag_zz"],
        linestyle="none",
        marker="s",
        ms=4.0,
        mec="#535456",
        mew=0.65,
        mfc="#c5c5c6",
        label=r"$t_f\rightarrow\infty$",
    )
    c.set_ylabel(r"Time average of $\langle\hat{O}_{ZZ}\rangle$")
    c.legend(loc="lower left", fontsize=8, handlelength=1.0)
    color = fig.colorbar(
        mpl.cm.ScalarMappable(norm=norm, cmap=SHORT_CMAP),
        ax=c,
        ticks=[0, 0.25, 0.5],
        fraction=0.046,
        pad=0.011,
    )
    color.ax.set_xlabel(r"$t_f$, µs", fontsize=8.5)
    color.ax.xaxis.set_label_coords(1.15, -0.12)
    for i, (delta, y) in enumerate(zip(v["loss_delta"], v["loss_nn"])):
        err = v["loss_sem"][i] if "loss_sem" in v else None
        d.errorbar(
            v["loss_v"],
            y,
            yerr=err,
            fmt="o-",
            lw=0.85,
            ms=3.5,
            color=BURGUNDY[i],
            mfc=BURGUNDY[i],
            mec=np.multiply(mpl.colors.to_rgb(BURGUNDY[i]), 0.68),
            mew=0.3,
            elinewidth=0.55,
            label=f"{delta:.1f}",
        )
    d.set(
        xlabel=r"$V_1/\Omega$",
        ylabel=r"Time average of $\langle\hat{O}_{nn}\rangle$",
        yscale="log",
        xlim=(2.88, 9.08),
        xticks=range(3, 10),
        ylim=(2e-4, 0.43),
    )
    d.legend(
        loc="lower left",
        fontsize=8,
        title=DELTA,
        title_fontsize=8.5,
        ncol=2,
        handlelength=1.2,
        columnspacing=0.8,
    )
    for ax, letter in zip(axes.flat, "abcd"):
        panel(ax, letter)
    return fig


def figure10(v):
    """Both detunings in panel (a) share the time axis and bond-cap legend."""
    fig, axes = plt.subplots(2, 1, figsize=(4.75, 3.30), sharex=True)
    fig.subplots_adjust(left=0.15, right=0.77, top=0.93, bottom=0.15, hspace=0.10)
    palette = dict(zip((8, 16, 32, 64, 128, 256, 512), CHI_TONES))
    time = v["tebd_t"]
    for j, (delta, ax) in enumerate(zip(v["tebd_trace_delta"], axes)):
        for i, chi in enumerate(v["tebd_chi"]):
            ax.plot(
                time,
                v["tebd_trace"][i, j],
                color=palette.get(int(chi), GREEN),
                lw=1.0,
                label=rf"$\chi_{{\max}}={int(chi)}$",
            )
        ax.text(
            0.96,
            0.87,
            rf"$\Delta/\Omega={delta:.1f}$",
            transform=ax.transAxes,
            ha="right",
            va="top",
        )
        ax.set(xlim=(0, time[-1]), ylim=(-0.7, 1.08), yticks=(-0.5, 0, 0.5, 1))
    if time[-1] == 4.0:
        axes[1].set_xticks(range(5))
    axes[1].set_xlabel(r"Time $t$ [µs]")
    fig.text(0.025, 0.55, ZZ, rotation="vertical", ha="center", va="center")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="center left",
        bbox_to_anchor=(0.775, 0.54),
        handlelength=1.4,
        labelspacing=0.45,
        fontsize=8.0,
    )
    panel(axes[0], "a", -0.16)
    return fig


def plot(out, values):
    """Draw the numerical panels and published experimental comparison in Fig. 2(d)."""
    exp = None
    if SOURCE.exists():
        with np.load(SOURCE) as source:
            exp = {key: source[key] for key in ("exp_delta", "exp_zz", "exp_sem")}
    base = {
        "axes.linewidth": 0.7,
        "font.size": 9,
        "axes.labelsize": 9.6,
        "legend.frameon": False,
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "mathtext.fontset": "stix",
    }
    for name, func in (
        ("figure2", figure2),
        ("figure3", figure3),
        ("extended9", figure9),
        ("extended10", figure10),
    ):
        serif = name.startswith("extended")
        with mpl.rc_context(
            {**base, "font.family": "serif" if serif else "sans-serif"}
        ):
            fig = func(values, exp) if name == "figure2" else func(values)
            fig.savefig(
                out / f"{name}.png", dpi=175, bbox_inches="tight", pad_inches=0.035
            )
            plt.close(fig)
