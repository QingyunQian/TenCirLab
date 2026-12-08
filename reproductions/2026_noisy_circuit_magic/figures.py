"""Figures of the encoding-decoding and local amplitude-damping experiments."""

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D
import numpy as np

BLUES = ["#a0cde6", "#84a9d9", "#607fc3", "#414eac", "#24328f", "#101071"]


def panel(ax, letter, side="right"):
    x = 0.98 if side == "right" else 0.02
    ax.text(
        x, 0.98, f"({letter})", va="top", ha=side, transform=ax.transAxes, fontsize=14
    )
    ax.tick_params(which="both", direction="in", top=True, right=True)


def protocol(ax):
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    for x in (0.17, 0.37, 0.6, 0.8):
        ax.plot([x, x], [0.12, 0.85], "k", lw=1.1)
    for y, h, colour, text in [
        (0.16, 0.22, "#469ea8", r"$\mathcal{U}$"),
        (0.45, 0.105, "#e1a0b8", r"$\mathcal{C}(\rho)=\sum_j K_j\rho K_j^\dagger$"),
        (0.63, 0.19, "#469ea8", r"$\mathcal{U}^\dagger$"),
    ]:
        ax.add_patch(
            FancyBboxPatch(
                (0.065, y),
                0.86,
                h,
                boxstyle="round,pad=.006,rounding_size=.03",
                ec="k",
                fc=colour,
                lw=0.95,
                zorder=2,
            )
        )
        ax.text(
            0.495,
            y + h / 2,
            text,
            ha="center",
            va="center",
            fontsize=15 if h > 0.15 else 10,
        )
    ax.annotate(
        "",
        (0.025, 0.61),
        (0.025, 0.38),
        arrowprops={"arrowstyle": "->", "color": "k", "lw": 1},
    )
    ax.text(0.005, 0.49, r"$t$", ha="right")
    ax.text(0.25, 0.94, r"$\rho_L$", ha="center")
    ax.text(0.25, 0.86, r"$k$ logical qubits", ha="center", fontsize=8)
    ax.text(0.60, 0.875, r"$\langle0|$", ha="center", fontsize=10)
    ax.text(0.82, 0.875, r"$\langle0|$", ha="center", fontsize=10)
    ax.plot([0.15, 0.82], [0.075, 0.075], "k", lw=1.1, marker="|")
    ax.text(0.49, 0.012, r"$N$", ha="center")
    ax.text(0.01, 0.99, "(A)", ha="left", va="top", fontsize=14)


def figure_one(out, data):
    fig, (scheme, fidelity, magic) = plt.subplots(
        1,
        3,
        figsize=(12.1, 3.55),
        gridspec_kw={"width_ratios": [0.69, 1.08, 1.06]},
        layout="constrained",
    )
    protocol(scheme)
    p, dense = data["p"], data["dense"]
    for i, (n, curve) in enumerate(zip(data["theory_n"], data["theory"])):
        fidelity.plot(dense, curve, color=BLUES[i], label=str(n), lw=1.35)
    for i, n in enumerate(data["fidelity_n"]):
        fidelity.errorbar(
            p,
            data[f"fidelity_{n}"],
            yerr=data[f"fidelity_se_{n}"],
            fmt="o",
            ms=2.9,
            color=BLUES[i],
            elinewidth=0.65,
        )
    pc = np.interp(0.5, data["rates"], data["critical"])
    fidelity.plot([0, pc, pc, 1], [1, 1, 0, 0], "k--", lw=1, label=r"$\infty$")
    fidelity.set_title("Amplitude Damping", fontsize=12, pad=7)
    fidelity.set(
        xlabel=r"Damping strength, $p$",
        ylabel=r"Fidelity, $F$",
        xlim=(-0.01, 1.01),
        ylim=(-0.015, 1.02),
        xticks=[0, 0.25, 0.5, 0.75, 1],
    )
    fidelity.legend(title=r"$N=$", loc="center right", fontsize=7.5, title_fontsize=9)
    fidelity.text(0.62, 0.88, r"$r=1/2$", transform=fidelity.transAxes)
    inset = fidelity.inset_axes([0.10, 0.13, 0.39, 0.39])
    inset.set_facecolor("#f6bfca")
    inset.fill_betweenx(data["rates"], 0, data["critical"], color="#acd6e1")
    inset.plot(data["critical"], data["rates"], "k", lw=0.8)
    inset.text(0.06, 0.17, "Error\nProtecting", fontsize=6)
    inset.text(0.52, 0.71, "Error\nVulnerable", fontsize=6)
    inset.set(xlim=(0, 1), ylim=(0, 1), xlabel=r"$p$", ylabel=r"$r$")
    inset.tick_params(labelsize=6, direction="in", pad=1)
    inset.xaxis.label.set_size(8)
    inset.yaxis.label.set_size(8)
    for i, n in enumerate(data["magic_n"]):
        magic.errorbar(
            p,
            data[f"rom_{n}"][0],
            yerr=data[f"rom_se_{n}"][0],
            color=BLUES[2 * i],
            fmt="o-",
            lw=1.1,
            ms=3,
            capsize=1.6,
            label=rf"$N={n}$",
        )
    magic.set(
        xlabel=r"Damping strength, $p$",
        ylabel="Robustness of Magic,\n" + r"$\mathcal{R}(\rho_L)$",
    )
    magic.text(0.06, 0.9, r"$r=1/2$", transform=magic.transAxes)
    magic.legend(loc="upper right", bbox_to_anchor=(1, 0.87), fontsize=8)
    for ax, letter in [(fidelity, "B"), (magic, "C")]:
        ax.text(
            -0.065,
            1.035,
            f"({letter})",
            va="bottom",
            ha="right",
            transform=ax.transAxes,
            fontsize=13,
        )
        ax.tick_params(direction="in", top=True, right=True)
    fig.align_xlabels([fidelity, magic])
    fig.savefig(out / "figure1.png", dpi=195)
    plt.close(fig)


def figure_two(out, data):
    fig, (local, phase, mixed) = plt.subplots(
        1, 3, figsize=(12.1, 3.1), layout="constrained"
    )
    for curve, col, label in zip(
        data["local"],
        ["#552cff", "#18bb91", "#e9a334"],
        [r"$|H\rangle\langle H|$", r"$|+\rangle\langle+|$", r"$|0\rangle\langle0|$"],
    ):
        local.plot(data["local_p"], curve, "o-", color=col, ms=2.6, lw=1.3, label=label)
    local.axhline(1, color="black", ls="--", lw=1, label="Stabilizer")
    local.legend(title=r"$\rho_0=$", loc="center left", fontsize=8, title_fontsize=9)
    local.set(
        xlabel=r"$p$",
        ylabel=r"$\mathcal{R}\,(\mathcal{N}_p(\rho_0))$",
        ylim=(0.985, 1.52),
        xticks=[0, 0.25, 0.5, 0.75, 1],
    )
    x, angle = data["phase_p"], data["phase_alpha"]
    phase.set_facecolor("#fb999a")
    phase.fill_between(x, 0, angle, color="#83bc82")
    phase.plot(x, angle, color="black", lw=1.15)
    phase.text(0.05, 0.23, "Error-Protecting", fontsize=10)
    phase.text(0.43, 1.01, "Error-Vulnerable", fontsize=10)
    phase.text(0.83, 0.13, r"$r=\frac{1}{2}$")
    phase.set(
        xlabel=r"$p$",
        ylabel=r"$\alpha$",
        xlim=(0, 1),
        ylim=(0, 1.57),
        yticks=[0, 0.5, 1, 1.5],
    )
    phase.text(
        x[-1], -0.04, r"$p_c$", transform=phase.get_xaxis_transform(), ha="center"
    )
    phase.text(
        -0.02,
        angle[0],
        r"$\alpha_c$",
        ha="right",
        transform=phase.get_yaxis_transform(),
    )
    p = data["p"][:-1]
    inset = mixed.inset_axes([0.36, 0.51, 0.50, 0.45])
    for i, n in enumerate(data["magic_n"]):
        curve = data[f"rom_{n}"][1, :-1]
        colour = BLUES[2 * i]
        mixed.errorbar(
            p,
            curve,
            yerr=data[f"rom_se_{n}"][1, :-1],
            fmt="o-",
            lw=1.15,
            ms=2.6,
            color=colour,
            elinewidth=0.55,
            capsize=1.0,
            label=str(n),
        )
        scaled = np.log(curve) / (n / 2)
        se = data[f"rom_se_{n}"][1, :-1] / (curve * (n / 2))
        inset.fill_between(p, scaled - se, scaled + se, color=colour, alpha=0.12)
        inset.plot(p, scaled, "o-", ms=1.7, lw=0.8, color=colour)
    inset.set(xlim=(0.07, 0.45), xlabel=r"$p$", ylabel=r"$\ln\mathcal{R}(\rho)/k$")
    inset.tick_params(labelsize=6, direction="in", pad=1)
    inset.xaxis.label.set_size(8)
    inset.yaxis.label.set_size(8)
    mixed.axhline(1, color="black", ls="--", lw=1)
    mixed.text(0.04, 0.13, r"$\alpha=1.3$", transform=mixed.transAxes)
    mixed.legend(
        title=r"$N=$", fontsize=7.7, loc="center right", bbox_to_anchor=(1, 0.34)
    )
    mixed.set(xlabel=r"$p$", ylabel=r"$\mathcal{R}(\rho_L)$", ylim=(0.93, None))
    for ax, letter in zip([local, phase, mixed], "ABC"):
        panel(ax, letter)
    fig.savefig(out / "figure2.png", dpi=195)
    plt.close(fig)


def figure_three(out, data):
    fig, (ad, coherent, entropy) = plt.subplots(
        3, 1, figsize=(6.55, 7.9), layout="constrained"
    )
    for i, n in enumerate(data["ad_n"]):
        distance, squared = data[f"hs_ad_{n}"]
        color = BLUES[i + 1]
        ad.plot(data["p"][:-1], squared, "o-", ms=3, lw=1.2, color=color, label=str(n))
        ad.plot(data["p"][:-1], distance, "--", lw=1, color=color)
    handles, labels = ad.get_legend_handles_labels()
    size_legend = ad.legend(
        handles, labels, title=r"$N=$", loc="upper left", fontsize=7.8, ncol=2
    )
    ad.add_artist(size_legend)
    ad.legend(
        [Line2D([], [], color=".2", lw=1.1), Line2D([], [], color=".2", lw=1, ls="--")],
        [r"$\mathbb{E}D^2$", r"$\mathbb{E}D$"],
        loc="upper center",
        fontsize=8,
    )
    ad.set(xlabel=r"$p$", ylabel=r"$D=\|\tilde\rho_U-\bar\rho\|_2$")
    entropy_sizes = (
        data["coherent_n"][1:] if 16 in data["coherent_n"] else data["coherent_n"]
    )
    for i, n in enumerate(data["coherent_n"]):
        dist, sre = data[f"coherent_{n}"]
        coherent.plot(
            data["angle_grid"], dist, "o-", ms=3, lw=1.25, color=BLUES[i], label=str(n)
        )
        if n in entropy_sizes:
            entropy.plot(
                data["angle_grid"],
                sre,
                "o-",
                ms=3,
                lw=1.25,
                color=BLUES[i],
                label=str(n),
            )
    entropy.legend(title=r"$N=$", loc="upper left", fontsize=7.8, ncol=2)
    coherent.legend(title=r"$N=$", loc="upper left", fontsize=7.8, ncol=2)
    coherent.set(
        ylabel=r"$\mathbb{E}_U[\|\tilde\rho_U-\bar\rho\|_2]$", ylim=(-0.02, 1.035)
    )
    entropy.set(xlabel=r"$\alpha$", ylabel=r"$\widetilde{\mathcal{M}}_2$")
    for ax, letter in zip([ad, coherent, entropy], "ABC"):
        ax.text(
            0.98,
            0.04,
            f"({letter})",
            va="bottom",
            ha="right",
            transform=ax.transAxes,
            fontsize=14,
        )
        ax.tick_params(direction="in", top=True, right=True)
    coherent.tick_params(labelbottom=False)
    fig.savefig(out / "figure3.png", dpi=195)
    plt.close(fig)


def figure_four(out, data):
    fig, ax = plt.subplots(figsize=(7, 3.15), layout="constrained")
    ax.plot(data["heralded_p"], data["heralded_sre"], color="#0874ff", lw=1.55)
    ax.set(
        xlabel=r"$p$",
        ylabel=r"$\widetilde{\mathcal{M}}_2(|\Psi_p\rangle)$",
        xlim=(-0.03, 1.03),
        ylim=(-0.008, 0.299),
        xticks=[0, 0.25, 0.5, 0.75, 1],
        yticks=np.arange(0, 0.26, 0.05),
    )
    ax.tick_params(direction="in", top=True, right=True)
    circuit = ax.inset_axes([0.025, 0.48, 0.57, 0.48])
    circuit.set(xlim=(0, 1), ylim=(0, 1))
    circuit.axis("off")
    upper, lower = 0.49, 0.17
    for y, label in [(upper, r"$S$"), (lower, r"$A$")]:
        circuit.plot([0.06, 0.86], [y, y], color="black", lw=0.95)
        circuit.text(0.045, y, label, va="center", ha="right")
    circuit.plot([0.22, 0.22], [lower, upper], color="black", lw=0.9)
    circuit.plot(0.22, upper, "ko", ms=2.7)
    circuit.plot(0.22, lower, "ko", mfc="white", ms=7)
    circuit.plot(0.22, lower, "k+", ms=6)
    circuit.annotate(
        "Assert\nNo Click",
        (0.47, upper),
        (0.47, 0.81),
        ha="center",
        va="bottom",
        fontsize=7.8,
        arrowprops={"arrowstyle": "<-", "lw": 0.7, "shrinkA": 0, "shrinkB": 0},
    )
    for x, y, label in [
        (0.125, upper, r"$H$"),
        (0.375, upper, r"$\mathrm{AD}_p$"),
        (0.55, upper, r"$H$"),
        (0.66, upper, r"$M_Z$"),
        (0.84, lower, r"$Z^b$"),
    ]:
        circuit.text(
            x,
            y,
            label,
            ha="center",
            va="center",
            fontsize=8.5,
            zorder=3,
            bbox={
                "boxstyle": "square,pad=.16",
                "fc": "white",
                "ec": "black",
                "lw": 0.8,
            },
        )
    for shift in (-0.008, 0.008):
        circuit.plot(
            [0.685, 0.84 + shift, 0.84 + shift],
            [upper + shift, upper + shift, lower + 0.04],
            color="black",
            lw=0.7,
        )
    circuit.text(0.825, upper + 0.09, r"$b\in\{0,1\}$", ha="center", fontsize=8)
    circuit.text(0.895, lower, r"$|\Psi_p\rangle$", va="center", fontsize=9)
    fig.savefig(out / "figure4.png", dpi=195)
    plt.close(fig)


def draw(out, data):
    with plt.rc_context(
        {
            "font.family": "serif",
            "mathtext.fontset": "stix",
            "font.size": 10.5,
            "legend.frameon": False,
            "axes.linewidth": 0.7,
            "savefig.facecolor": "white",
        }
    ):
        figure_one(out, data)
        figure_two(out, data)
        figure_three(out, data)
        figure_four(out, data)
