"""Paper comparisons. Reference numbers here never enter the optimization."""

import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator, MaxNLocator
import numpy as np

# Liu et al., Table III, arXiv:1908.09359v3.
TRI_PEPS = np.array(
    [
        -0.481851,
        -0.479451,
        -0.477199,
        -0.475097,
        -0.473144,
        -0.471341,
        -0.469690,
        -0.468188,
    ]
)
TRI_ED = np.array(
    [
        -0.4818527,
        -0.4794522,
        -0.4772004,
        -0.4750979,
        -0.4731453,
        -0.4713428,
        -0.4696908,
        -0.4681894,
    ]
)
KAGOME = np.array([-0.4519551985, -0.4537396014])


def save(fig, out, name):
    fig.savefig(out / name, dpi=180, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)


def sampling(v, out):
    a = v["series"][:, :, :, 0]
    _, rounds, batch = a.shape
    k = np.arange(1, rounds + 1)
    means = a.mean(-1).cumsum(-1) / k
    x = k * batch
    paper = int(v["length"]) == 8
    indices = np.arange(max(1, rounds // 80) - 1, rounds, max(1, rounds // 80))
    fig, ax = plt.subplots(figsize=(7.1, 5.05))
    for trace, color, label in zip(means, ["black", "red"], ["random", "sequent"]):
        ax.plot(
            x[indices], trace[indices], "-o", ms=3.9, color=color, lw=1, label=label
        )
    ax.legend(loc="upper right", frameon=False)
    ax.text(
        0.04,
        0.94,
        rf"${v['length']}\times {v['length']}\quad D=2$",
        va="top",
        transform=ax.transAxes,
    )
    if paper:
        zoom = ax.inset_axes([0.22, 0.28, 0.69, 0.29])
        late = indices[x[indices] >= x[-1] // 4]
        for trace, color in zip(means, ["black", "red"]):
            zoom.plot(x[late], trace[late], "-o", ms=2.9, color=color, lw=0.9)
        zoom.tick_params(labelsize=10)
        zoom.xaxis.set_major_locator(MaxNLocator(4, integer=True))
        zoom.yaxis.set_major_locator(MaxNLocator(3))
        zoom.margins(y=0.16)
        ax.axhline(-0.619019, ls="--", lw=1.1, color="blue")
        ax.text(
            0.965,
            -0.61865,
            "Paper, $D=8$",
            color="blue",
            ha="right",
            va="bottom",
            transform=ax.get_yaxis_transform(),
        )
    ax.set(xlim=(0, x[-1]), xlabel="MC sweeps", ylabel="$E$")
    ax.xaxis.set_major_locator(MaxNLocator(6, integer=True))
    ax.margins(y=0.18)
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    save(fig, out, "figure1.png")


def optimization(v, out):
    y = v["history"]
    x = np.arange(1, len(y) + 1)
    fig, ax = plt.subplots(figsize=(7.45, 5.65))
    ax.plot(x, y, "o-", mfc="none", ms=3.7, mew=0.75, color="red", lw=0.85)
    lo, hi = y.min(), y.max()
    span = hi - lo
    ax.set(
        ylim=(lo - 0.10 * span, hi + 1.00 * span),
        xlim=(0, len(x) + 1),
        xlabel="Gradient optimization step",
        ylabel="$E$",
    )
    ax.text(0.04, 0.94, "(a)", transform=ax.transAxes)
    ax.text(
        0.04,
        0.81,
        rf"${v['length']}\times {v['length']}\quad D=2$",
        transform=ax.transAxes,
    )
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    inset = ax.inset_axes([0.43, 0.68, 0.53, 0.29])
    inset.text(0.06, 0.79, "(b)", transform=inset.transAxes)
    last = int(v["stages"][-1])
    inset.plot(x[-last:], y[-last:], "o-", ms=4, color="red", lw=1)
    inset.margins(y=0.32)
    inset.tick_params(labelsize=9)
    inset.yaxis.set_major_locator(MaxNLocator(4))
    inset.xaxis.set_major_locator(MaxNLocator(5, integer=True))
    if len(y) == 170:
        for start, end, rate in zip(
            [1, 26, 91, 151],
            np.cumsum(v["stages"]),
            ["0.005", "0.002", "0.001", "0.0005"],
        ):
            ax.vlines(
                end, lo - 0.09 * span, hi + 0.03 * span, color="blue", lw=0.8, ls="--"
            )
            ax.text(
                (start + end) / 2,
                hi + 0.09 * span,
                rf"$\delta\!=\!{rate}$",
                color="blue",
                ha="center",
                fontsize=10,
            )
    save(fig, out, "figure2.png")


def table(v, out):
    fig, ax = plt.subplots(figsize=(10.2, 5.85))
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    ax.text(
        0.5,
        0.96,
        "Table III    Ground-state energy per site",
        fontsize=17,
        ha="center",
        weight="bold",
    )
    ax.text(
        0.5,
        0.86,
        r"Triangular lattice, open $4\times4$     ·     $J_1=1$"
        rf"     ·     $D={v['tri_bond']}$",
        ha="center",
        fontsize=13,
    )
    xpos = [0.105, 0.36, 0.625, 0.89]

    def row(y, items, head=False):
        for i, (x, item) in enumerate(zip(xpos, items)):
            ax.text(
                x,
                y,
                item,
                ha="center",
                va="center",
                fontsize=12,
                color="#11546d" if i == 1 else "#17232a",
                weight="bold" if head else "normal",
            )

    ax.axvspan(0.228, 0.49, ymin=0.25, ymax=0.814, color="#eaf4f6")
    ax.axvspan(0.228, 0.49, ymin=0.016, ymax=0.202, color="#eaf4f6")
    for y in [0.814, 0.742, 0.25, 0.202, 0.136, 0.016]:
        ax.axhline(y, xmin=0.017, xmax=0.983, lw=0.85, color="#3f5660")
    row(0.78, ["$J_2$", "Projected PEPS", "Paper PEPS", "Paper ED"], True)
    for i, (j, e, p, r) in enumerate(zip(v["j2"], v["triangle"], TRI_PEPS, TRI_ED)):
        row(0.71 - 0.061 * i, [f"{j:.2f}", f"{e:.10f}", f"{p:.6f}", f"{r:.7f}"])
    row(0.169, ["Kagome $D$", "Projected PEPS", "Paper PEPS", "Paper ED"], True)
    for i, (d, e, p) in enumerate(zip(v["kag_bonds"], v["kagome"], KAGOME)):
        row(0.105 - 0.059 * i, [str(d), f"{e:.10f}", f"{p:.10f}", f"{KAGOME[-1]:.10f}"])
    save(fig, out, "table3.png")


def cutoff(v, out):
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for i, (color, marker) in enumerate(
        zip(["black", "magenta", "green", "orange"], "<v^v")
    ):
        ax.semilogy(
            v["cutoffs"],
            v["epsilon"][:, i],
            marker=marker,
            color=color,
            ms=7,
            lw=1,
            ls=(0, (1, 3)),
            label=rf"$S_{i}$",
        )
    ax.set(
        xticks=v["cutoffs"], xlabel=r"$D_{c1}$", ylabel=r"Relative Error $\epsilon_i$"
    )
    ax.legend(
        loc="upper right",
        frameon=True,
        fancybox=False,
        framealpha=1,
        edgecolor="black",
        numpoints=2,
        borderpad=0.2,
        handletextpad=0.35,
        fontsize=10,
    )
    ax.text(0.075, 0.90, "(a)", transform=ax.transAxes)
    ax.text(
        0.30,
        0.90,
        rf"${v['length']}\times {v['length']}\quad J_2/J_1=0$",
        transform=ax.transAxes,
    )
    ax.margins(y=0.19)
    save(fig, out, "figure11.png")


def plot(v, out):
    with plt.rc_context(
        {
            "font.family": "serif",
            "mathtext.fontset": "stix",
            "font.size": 13,
            "axes.labelsize": 16,
            "axes.linewidth": 1.3,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "axes.formatter.useoffset": False,
        }
    ):
        table(v, out)
        sampling(v, out)
        optimization(v, out)
        cutoff(v, out)
