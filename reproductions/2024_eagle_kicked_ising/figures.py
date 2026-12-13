"""Five-step light cones, deep evolution and the periodic unit cell."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

BLUE = "#1639bb"
ORANGE = "#ed840d"
RED = "#ce3830"
GREEN = "#008067"
THETA = r"$\theta_h$"


def angle_axis(ax):
    ax.set_xticks(
        np.arange(5) * np.pi / 8, ["0", r"$\pi/8$", r"$\pi/4$", r"$3\pi/8$", r"$\pi/2$"]
    )
    ax.set_xlim(-0.025, np.pi / 2 + 0.025)
    ax.set_xlabel(THETA)


def panel(ax, letter, x=-0.11):
    ax.text(x, 1.04, letter + ")", transform=ax.transAxes, weight="bold", size=13)


def split_axis(left, right):
    left.set_xlim(0, 0.12)
    left.set_xticks([0], ["0"])
    left.spines["right"].set_visible(False)
    right.set_xlim(0.75, np.pi / 2 + 0.02)
    right.set_xticks(np.arange(2, 5) * np.pi / 8, [r"$\pi/4$", r"$3\pi/8$", r"$\pi/2$"])
    right.spines["left"].set_visible(False)
    right.tick_params(axis="y", which="both", left=False, labelleft=False)
    for ax, x in [(left, 1), (right, 0)]:
        ax.plot(
            [x, x],
            [0, 1],
            ls="none",
            marker=[(-0.55, -0.7), (0.55, 0.7)],
            ms=7,
            color="black",
            mew=0.9,
            clip_on=False,
            transform=ax.transAxes,
        )


def figure3(v):
    fig = plt.figure(figsize=(12, 4.85))
    grid = fig.add_gridspec(
        2,
        3,
        height_ratios=[2.45, 1],
        width_ratios=[1, 1, 0.84],
        hspace=0.59,
        wspace=0.21,
        left=0.047,
        right=0.985,
        top=0.916,
        bottom=0.12,
    )
    names = [
        r"Magnetization $M_z$",
        r"$O=\langle X_{13,29,31}Y_{9,30}Z_{8,12,17,28,32}\rangle$",
        r"$O=-\langle X_{37,41,52,56,57,58,62,79}"
        r"Y_{75}Z_{38,40,42,63,72,80,90,91}\rangle$",
    ]
    angles, points = v["angles"], v["markers"]
    bonds = v["echo_bonds"]
    for i, name in enumerate(names):
        if i == 2:
            sub = grid[:, i].subgridspec(
                2,
                2,
                width_ratios=[0.14, 1],
                height_ratios=[2.45, 1],
                hspace=0.59,
                wspace=0.11,
            )
            tops = [fig.add_subplot(sub[0, k]) for k in range(2)]
            errs = [fig.add_subplot(sub[1, k]) for k in range(2)]
        else:
            tops = [fig.add_subplot(grid[0, i])]
            errs = [fig.add_subplot(grid[1, i])]
        ref = v["exact"][i]
        series = v["echo"][-2:, i - 1] if i else [v["mean"]]
        dims = bonds[-2:] if i else bonds[:1]
        colors = ["#3861e1", "#00008a"] if i else ["#6e7d8f"]
        for top, err in zip(tops, errs):
            top.axhline(0, color=".65", lw=0.5)
            top.plot(angles, ref, "k--", lw=1, label="Exact")
            top.set(yticks=[0, 0.5, 1], ylim=(-0.055, 1.07))
            for c, y, color in zip(dims, series, colors):
                top.plot(
                    angles[points], y[points], "x", ms=5, c=color, label=rf"$\chi={c}$"
                )
                diff = np.abs(y - ref)
                use = points[diff[points] > 0]
                err.plot(angles[use], diff[use], "x", ms=4.8, c=color)
            err.set_yscale("log")
            err.set_ylim([(1e-19, 1e-13), (1e-10, 0.1), (1e-8, 0.2)][i])
            err.set_yticks(
                [[1e-18, 1e-16, 1e-14], [1e-10, 1e-6, 1e-2], [1e-7, 1e-4, 0.1]][i]
            )
        panel(tops[0], "abc"[i], -1.16 if i == 2 else -0.11)
        tops[-1].set_title(
            name, fontsize=9.4 if i == 2 else 11, pad=8, x=0.39 if i == 2 else 0.5
        )
        errs[-1].set_title(
            r"$|O-O_{\rm Exact}|$" if i else r"$|M_z-M_{z,\rm Exact}|$", pad=3
        )
        if i == 2:
            for row in (tops, errs):
                split_axis(*row)
                row[-1].set_xlabel(THETA)
        else:
            tops[0].legend(
                loc="upper left" if i else "upper right",
                title="TNS (BP)" if i else "TNS",
            )
            for ax in (tops[0], errs[0]):
                angle_axis(ax)
        for ax in (tops[-1], errs[-1]):
            ax.xaxis.labelpad = 0
    return fig


def convergence(ax, v, ref, i):
    h = [0.7, 1.0][i]
    vals = [
        v["bp"][np.argmin(abs(v["grid"] - h)), -1],
        v["mid"][i, -1],
        *v["scan"][:, 1 + 3 * i, -1],
        v["high"][i, -1],
    ]
    inv = 1 / v["bonds"]
    x = np.array([0, inv.max()])
    ax.plot(x, np.polyval(np.polyfit(inv, vals, 1), x), "--", color=RED)
    ax.plot(inv, vals, "x", color=BLUE)
    ax.plot(
        1 / v["cell_bonds"][1:4],
        v["cell_fit"][:, i],
        "o",
        ms=4,
        mfc="none",
        color=GREEN,
    )
    if ref:
        j = np.argmin(abs(ref["theta"] - h))
        inv_paper = 1 / ref["large_bonds"]
        fit = np.polyfit(inv_paper, ref["series"][:, j], 1)
        span = np.array([0, inv_paper[0]])
        ax.plot(span, np.polyval(fit, span), color="0.35")
        ax.plot(inv_paper, ref["series"][:, j], "x", color="0.45", ms=4)
        ax.plot(0, ref["z20"][j], "D", ms=4, mfc="none", color="black")
    if i and ref:
        ax.text(
            0.53,
            0.09,
            r"$\circ$  cell" + "\n" + r"$\diamond$  paper, $\chi\to\infty$",
            fontsize=9,
            transform=ax.transAxes,
        )
    ax.text(0.07, 0.8, rf"$\theta_h={h:.1f}$", transform=ax.transAxes)
    if i:
        ax.set_xlabel(r"$1/\chi$")
    else:
        ax.set_title(r"$\langle Z_{62}\rangle(\theta_h)$")
        panel(ax, "c")


def figure4(v, ref):
    fig = plt.figure(figsize=(11.8, 6.4), layout="constrained")
    gs = fig.add_gridspec(2, 3, height_ratios=[1.4, 1])
    left = fig.add_subplot(gs[0, :2])
    panel(left, "b")
    lo, hi = v["bonds"][[0, 3]]
    rank, larger = v["temporal_bonds"]
    left.set_title(r"$O=\langle Z_{62}\rangle$")
    left.axhline(0, c=".6", lw=0.5)
    if ref:
        left.plot(
            ref["theta"],
            ref["z20"],
            "--",
            color=BLUE,
            label=r"TNS (BP), $\chi\to\infty$ (paper)",
        )
        left.fill_between(
            ref["theta"], ref["z20"], ref["series"][-1], color=BLUE, alpha=0.15
        )
    left.plot(v["grid"], v["bp"][:, -1], color=RED, label=rf"TNS (BP), $\chi={lo}$")
    left.plot(
        np.arange(6, 12) / 10,
        v["scan"][-1, :, -1],
        "x",
        color=BLUE,
        label=rf"TNS (BP), $\chi={hi}$",
    )
    left.plot(
        v["grid"], v["pauli"][:, -1], color=ORANGE, label=f"Pauli, {v['cluster']} sites"
    )
    bulk_z = v["influence"].real.copy()
    bulk_z[v["refinement"]] = v["refined"].real
    left.plot(
        v["grid"], bulk_z[:, -1], color=GREEN, label=rf"Tree IF, $D={rank},{larger}$"
    )
    left.legend(loc="upper right")
    left.set_yticks([0, 0.5, 1])
    angle_axis(left)
    right = gs[0, 2].subgridspec(2, 1)
    for i in range(2):
        convergence(fig.add_subplot(right[i]), v, ref, i)
    for i, h in enumerate([0.6, 0.8, 1.0]):
        ax = fig.add_subplot(gs[1, i])
        panel(ax, "def"[i])
        bp = v["scan"][-1, 2 * i]
        pp = v["pauli"][np.argmin(abs(v["grid"] - h))]
        ax.plot(bp, "x-", color=BLUE, ms=4, lw=0.7)
        ax.plot(pp, color=ORANGE)
        bulk = bulk_z[np.argmin(abs(v["grid"] - h))]
        ax.plot(bulk, color=GREEN, label=rf"Tree IF, $D={larger}$")
        if i == 0:
            ax.legend(loc="upper right", fontsize=9)
        if ref:
            truth = ref["traces"][i]
            ax.plot(truth, "--", color=BLUE)
            inset = ax.inset_axes([0.32, 0.09 if i == 0 else 0.60, 0.63, 0.28])
            for row, col in [(pp, ORANGE), (bp, BLUE), (bulk, GREEN)]:
                inset.semilogy(np.maximum(1e-16, np.abs(row - truth)), c=col, lw=1)
            inset.set(
                xlim=(0, 20),
                ylim=(1e-16, 1),
                xticks=[],
                yticks=[1e-16, 1e-8, 1],
                ylabel="Abs. diff.",
            )
            inset.tick_params(labelsize=8)
            inset.yaxis.label.set_size(8)
        ax.set(
            xlim=(0, 20),
            ylim=(-0.035, 1.04),
            xticks=[0, 10, 20],
            yticks=[0, 0.5, 1],
            xlabel="Trotter Step",
        )
        ax.set_title(rf"$\theta_h={h:.1f}$")
        if i == 0:
            ax.set_ylabel(r"$\langle Z_{62}\rangle(\theta_h)$")
    return fig


def figure5(v, ref):
    fig, (mag, entropy) = plt.subplots(2, 1, figsize=(7.2, 6.6), layout="constrained")
    small, large, higher, _, largest = v["cell_bonds"]
    mag.plot(
        v["cell"][-1],
        "x",
        ms=5,
        color=BLUE,
        label=rf"$\infty$ Qubit Heavy Hex, $\chi={small}$",
    )
    mag.plot(v["finite"], "k--", label=rf"127 Qubit Heavy Hex, $\chi={small}$")
    mag.plot(v["long"].real, c=GREEN, label=rf"Tree IF, $D={v['temporal_bonds'][0]}$")
    mag.plot(
        v["cell_peak"][0],
        "-.",
        c=BLUE,
        lw=1.1,
        label=rf"$\infty$ Qubit Heavy Hex, $\chi={largest}$",
    )
    if ref:
        mag.plot(
            ref["published_cell_time"],
            ref["published_finite"],
            ":",
            color="0.4",
            lw=1.8,
            label=r"Paper, $\chi=400$ (printed axis)",
        )
        mag.plot(
            ref["published_finite"],
            "o",
            mfc="none",
            color="0.4",
            ms=4,
            label=r"Paper, $\chi=400$ (sample index)",
        )
    mag.legend(loc="upper right", fontsize=9)
    mag.set(
        ylabel=r"$\langle Z\rangle(\theta_h=0.9)$", ylim=(0, 1.05), yticks=[0, 0.5, 1]
    )
    for i, h in enumerate(v["cell_angles"]):
        col = plt.get_cmap("Blues")(0.25 + 0.8 * h)
        entropy.plot(
            v["larger"][i, 1], c=col, label=rf"$\chi={large}$" if i == 0 else None
        )
        if ref:
            entropy.plot(
                ref["published_entropy"][round(10 * h) - 1],
                "--",
                lw=1,
                c=col,
                label=r"$\chi\to\infty$ (paper)" if i == 0 else None,
            )
    for i, h in enumerate([0.6, 0.7, 0.8, 0.9]):
        entropy.plot(
            v["cell_scan"][i, 1],
            "o",
            ms=3.8,
            markevery=4,
            mfc="none",
            c=plt.get_cmap("Blues")(0.25 + 0.8 * h),
            label=rf"$\chi={higher}$" if i == 0 else None,
        )
    entropy.plot(
        v["cell_peak"][1],
        "x-",
        lw=1,
        ms=4,
        markevery=3,
        c=GREEN,
        label=rf"$\chi={largest}$, $\theta_h=0.9$",
    )
    entropy.set(ylabel="Entanglement Entropy", ylim=(0, 10 if ref else None))
    entropy.legend(loc="upper left", ncol=2)
    entropy.annotate(
        THETA,
        xy=(30, 3.4 if ref else 1.5),
        xytext=(31, 0.7),
        arrowprops={"arrowstyle": "->"},
    )
    for ax in (mag, entropy):
        ax.set(xlim=(0, 50), xticks=[0, 25, 50], xlabel="Trotter Steps")
    return fig


def plot(v, out):
    path = Path(__file__).resolve().parent / "reference" / "tindall.npz"
    ref = dict(np.load(path)) if path.is_file() else None
    with plt.rc_context(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "font.size": 11,
            "lines.linewidth": 1.35,
            "legend.frameon": False,
            "legend.fontsize": 10,
        }
    ):
        for n, fig in enumerate((figure3(v), figure4(v, ref), figure5(v, ref)), 3):
            fig.savefig(out / f"figure{n}.png", dpi=180)
            plt.close(fig)
