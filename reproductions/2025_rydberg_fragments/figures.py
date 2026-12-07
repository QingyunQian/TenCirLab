"""Plot the published scar and thermalization panels selected for reproduction."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

GREEN = "#559750"
GRAY = "#777777"
BROWN = "#9f4f24"
BLUE = "#2171ae"
RABI_SCAR = 1.48
OMEGA_F = 0.43 * RABI_SCAR
MICROSTATE_COLORS = LinearSegmentedColormap.from_list(
    "microstate_probability", ("#080303", "#a50f1f", "#ee2d24", "#ffb21c", "#fff9d0")
)
REFERENCE = Path(__file__).resolve().parent / "reference" / "zhao_data.npz"


def label(axis, letter, x=-0.16, y=1.08):
    axis.text(x, y, f"({letter})", transform=axis.transAxes, fontsize=11, va="top")


def density_image(axis, clock, density, every=1):
    return axis.pcolormesh(
        clock[::every],
        1 + np.arange(density.shape[1]),
        (2 * density[::every] - 1).T,
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        shading="nearest",
        rasterized=True,
    )


def density_colorbar(fig, axis, view, *, ticks, label_text):
    fig.colorbar(view, ax=axis, pad=0.045, label=label_text, ticks=ticks, fraction=0.05)


def figure2(values, exp):
    fig, ax = plt.subplots(figsize=(6.2, 4.4), layout="constrained")
    label(ax, "e", -0.13, 1.05)
    series = (
        ("z4", r"$\mathbb{Z}_4$", GREEN, "#7ad46a", "d"),
        ("z6", r"$\mathbb{Z}_6$", GRAY, "#c0c0c0", "o"),
    )
    if exp is not None:
        for key, title, color, _, _ in series:
            ax.plot(
                exp[f"{key}_author_frequency"],
                exp[f"{key}_author_power"],
                color=color,
                alpha=0.49,
                linewidth=1.6,
                label=title + " Theory",
            )
    for key, title, color, _, _ in series:
        ax.plot(
            values[f"{key}_frequency"],
            values[f"{key}_power"],
            color=color,
            ls="--",
            linewidth=1.2,
            label=title + " TCNG",
        )
    if exp is not None:
        for key, title, color, face, marker in series:
            ax.errorbar(
                exp[f"{key}_frequency"],
                exp[f"{key}_power"],
                exp[f"{key}_error"],
                fmt=marker,
                ms=4,
                color=color,
                mfc=face,
                mec=color,
                mew=0.4,
                linewidth=0.6,
                label=title + " Experiment",
            )
    highest = max(float(values["z4_power"].max()), float(values["z6_power"].max()))
    ax.set(
        xlabel=r"$\omega/\Omega$",
        ylabel=r"$|S_A(\omega)|^2$",
        xlim=(-0.1, 3.5),
        xticks=(0, 1, 2, 3),
        yticks=(0, 0.2, 0.4, 0.6),
        ylim=(-0.03, max(0.71, 1.045 * highest)),
    )
    ax.legend(frameon=False, loc="upper right", fontsize=8)
    inset = ax.inset_axes([0.45, 0.28, 0.48, 0.34])
    for i, (key, color, name, size) in enumerate(
        (("z6_pb", "#a65e48", "$P_B$", 3.0), ("z6_pc", "#237dae", "$P_C$", 2.3))
    ):
        inset.plot(
            values["t_z6"],
            values[key],
            color=color,
            label=name,
            ls=(3 * i, (3, 3)),
            lw=0.85,
        )
        if exp is not None:
            inset.errorbar(
                exp["z6_inset_time"],
                exp["z6_inset_ground"][i],
                exp["z6_inset_error"][i],
                fmt="o",
                ms=size,
                color=color,
                mew=0.35,
                lw=0.55,
            )
    inset.set(
        xlabel=r"$t$ ($\mu$s)",
        ylabel="$P$",
        xlim=(-0.03, 2.5),
        xticks=(0, 1, 2),
        ylim=(0, 1),
        yticks=(0, 0.5, 1),
    )
    inset.tick_params(labelsize=7)
    inset.legend(fontsize=7, loc="lower right", frameon=False)
    return fig


def matrix_panel(axis, data):
    limit = 1.43 * data["v0"][0]
    col, row = data["krt_sorted"]
    visible = (col < limit) & (row < limit)
    axis.scatter(
        col[visible], row[visible], s=0.7, color="#292721", alpha=0.8, linewidths=0
    )
    for boundary in data["v0"][data["v0"] < limit]:
        axis.axhline(boundary, color="#ec4a37", lw=0.8)
        axis.axvline(boundary, color="#ec4a37", lw=0.8)
    sectors = data["sectors"]
    for bounds, color in ((data["v1"], "#8959a2"), (sectors, "#536ead")):
        for start, end in zip(np.r_[0, bounds], bounds):
            if start < limit:
                axis.add_patch(
                    Rectangle(
                        (start, start),
                        end - start,
                        end - start,
                        fill=False,
                        ec=color,
                        lw=0.68,
                    )
                )
    for name, start, end in zip(("Odd", "Mixed", "Even"), np.r_[0, sectors], sectors):
        axis.text(
            sectors[-1] * 1.02,
            0.6 * start + 0.4 * end,
            name + "\nsubspace",
            color="#536ead",
            fontsize=7,
            va="center",
        )
    axis.text(
        0.04,
        0.19,
        "Primary $V_0$ block",
        transform=axis.transAxes,
        color="#da392b",
        fontsize=8,
    )
    axis.set(
        xlim=(0, limit),
        ylim=(limit, 0),
        xlabel="Product states",
        ylabel="Product states",
        aspect="equal",
    )
    for axisline in (axis.xaxis, axis.yaxis):
        axisline.set_major_locator(MaxNLocator(5, integer=True))


def micro_panel(
    fig, axis, clock, probability, title, frequency, limits, ticks, *, color_label=""
):
    view = axis.pcolormesh(
        clock * frequency,
        np.arange(1, probability.shape[1] + 1),
        np.maximum(probability.T, limits[0]),
        shading="nearest",
        cmap=MICROSTATE_COLORS,
        norm=LogNorm(*limits),
        rasterized=True,
    )
    axis.set_title(title, loc="right")
    axis.set(
        xlim=(0, clock[-1] * frequency),
        xlabel=r"$\Omega_Ft/(2\pi)$" if frequency == OMEGA_F else r"$\Omega t/(2\pi)$",
    )
    count = probability.shape[1]
    axis.set_yticks(np.linspace(1, count, min(count, 7), dtype=int))
    options = {"format": "%.2g"} if limits[1] < 1 else {}
    colorbar = fig.colorbar(
        view,
        ax=axis,
        pad=0.025,
        fraction=0.05,
        ticks=ticks,
        label=color_label,
        **options,
    )
    colorbar.minorticks_off()


def microstate_panels(fig, scar, krt, scar_clock, krt_clock, values):
    micro_panel(
        fig,
        scar,
        scar_clock,
        values["scar_micro"],
        "QPXPQ",
        RABI_SCAR,
        (0.02, 0.25),
        (0.02, 0.08, 0.25),
    )
    micro_panel(
        fig,
        krt,
        krt_clock,
        values["krt_micro"],
        "KRT",
        OMEGA_F,
        (0.001, 1),
        (0.01, 0.1, 1),
        color_label="Probability",
    )
    krt.set_ylabel("Microstate projections")
    krt.set_xlim(0, min(3.6, krt_clock[-1] * OMEGA_F))
    krt.xaxis.set_major_locator(MaxNLocator(4, integer=True))


def figure4(data, exp):
    fig = plt.figure(figsize=(8.8, 7.4), layout="constrained")
    gs = fig.add_gridspec(3, 2, height_ratios=(0.67, 1, 1.32))
    matrix = fig.add_subplot(gs[:2, 0])
    matrix_panel(matrix, data)
    label(matrix, "a")
    scar, krt = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])
    if exp is None:
        microstate_panels(fig, scar, krt, data["t"], data["t_entropy"], data)
    else:
        # The published panels label the measured rows in reverse storage order.
        measured = {key: exp[key][:, ::-1] for key in ("scar_micro", "krt_micro")}
        microstate_panels(fig, scar, krt, exp["scar_t"], exp["krt_t"], measured)
    label(scar, "c")
    b, entropy = fig.add_subplot(gs[2, 0]), fig.add_subplot(gs[2, 1])
    label(b, "b")
    label(entropy, "d")
    protocols = (
        (data["t_entropy"], OMEGA_F, "krt", "$A'$, KRT", BROWN, BLUE, True),
        (data["t"], RABI_SCAR, "scar", "$A$, QPXPQ", "#b4a49d", "#9bbbd3", False),
    )
    inset = b.inset_axes([0.50, 0.13, 0.46, 0.32])
    for clock, frequency, key, name, color_a, color_b, ends in protocols:
        time = clock * frequency
        protocol = name.split(", ")[1]
        b.plot(time, data[f"{key}_m"], color=color_a, label=name)
        inset.plot(time, data[f"{key}_p"], lw=0.85, color=color_b, label=protocol)
        s = data[f"{key}_entropy"]
        active = s[:, ::2] if ends else s[:, 2:-2:2]
        entropy.plot(time, active.mean(axis=1), color=color_a, label=name)
        entropy.plot(
            time, s[:, 1::2].mean(axis=1), color=color_b, label="$B$, " + protocol
        )
        if exp is not None:
            exp_t = exp[f"{key}_t"] * frequency
            for axis, obs, color in ((b, "m", color_a), (inset, "p", color_b)):
                axis.errorbar(
                    exp_t,
                    exp[f"{key}_{obs}"],
                    exp[f"{key}_{obs}_error"],
                    fmt="o",
                    color=color,
                    ms=2,
                    lw=0.6,
                )
    b.axhline(data["thermal"][0], color="#654e37", lw=0.8)
    entropy.axhline(np.log(2), color="#666666", ls="--", lw=0.8)
    entropy.text(0.18, 0.73, r"$\ln(2)$", fontsize=8)
    duration = min(4.45, data["t"][-1] * RABI_SCAR)
    high = max(0.5, float(data["krt_m"].max()), float(data["scar_m"].max()))
    time_axis = r"$\Omega_Ft/(2\pi)$ (KRT), $\Omega t/(2\pi)$ (QPXPQ)"
    b.set(
        xlabel=time_axis,
        ylabel="$M$",
        xlim=(0, duration),
        ylim=(-1, high + 0.03),
        yticks=(-1, -0.5, 0, 0.5),
    )
    inset.set(ylabel="$P_B$", xlim=(0, duration), ylim=(0.5, 1.05))
    inset.tick_params(labelsize=7)
    inset.legend(fontsize=6, loc="lower right", frameon=False)
    entropy.set(
        xlabel=time_axis,
        ylabel=r"$S_{\mathrm{ent}}$",
        xlim=(0, min(3.6, duration)),
        ylim=(0, 0.95),
    )
    entropy.xaxis.set_major_locator(MaxNLocator(4, integer=True))
    b.legend(fontsize=8, loc="upper right", frameon=False)
    entropy.legend(fontsize=7, ncol=2, loc="upper center", frameon=False)
    return fig


def figure4_comparison(data):
    fig, (scar, krt) = plt.subplots(2, 1, figsize=(4.8, 4.8), layout="constrained")
    microstate_panels(fig, scar, krt, data["t"], data["t_entropy"], data)
    fig.suptitle("TCNG microstate projections")
    return fig


def site_dynamics_panel(fig, axis, clock, density, every=1):
    view = density_image(axis, clock, density, every=every)
    axis.set(
        xlabel=r"Excitation time ($\mu$s)",
        ylabel="Sites",
        yticks=np.arange(1, density.shape[1] + 1),
        xlim=(0, clock[-1]),
    )
    density_colorbar(
        fig,
        axis,
        view,
        ticks=np.linspace(-1, 1, 5),
        label_text=r"$\langle\hat Z\rangle$",
    )


def figure5(data, exp):
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 5.2), layout="constrained")
    end = data["t"] >= 0.9 * data["t"][-1]
    sites = np.arange(1, data["opposite_ground"].shape[-1] + 1)
    for i, (left, right) in enumerate(axes):
        if exp is None:
            site_dynamics_panel(fig, left, data["t"], data["opposite_density"][i], 10)
        else:
            site_dynamics_panel(
                fig, left, exp["opposite_t"], exp["opposite_density"][i]
            )
        name = ("Even", "Odd")[i]
        left.text(
            -0.27,
            0.5,
            name + " subspace",
            rotation=90,
            va="center",
            transform=left.transAxes,
            color=("#775b4c", "#366e7e")[i],
        )
        label(left, "ab"[i], -0.29)
        colors = np.where(sites % 2 == 1, "#437476", "#b9b6a8")
        simulated = data["opposite_ground"][i, end].mean(axis=0)
        heights = simulated if exp is None else exp["opposite_mean"][i]
        errors = None if exp is None else exp["opposite_error"][i]
        right.bar(
            sites,
            heights,
            yerr=errors,
            color=colors,
            edgecolor="#31312d",
            lw=0.45,
            label="TCNG" if exp is None else "Experiment",
            error_kw={"capsize": 2, "lw": 0.7},
        )
        right.axhline(data["thermal"][i + 1], color="#333333", ls="--", lw=0.8)
        if exp is not None:
            right.plot(
                sites,
                simulated,
                "d",
                ms=3.4,
                mfc="white",
                mec="#242424",
                mew=0.6,
                label="TCNG",
            )
        right.set(
            xlabel="Site",
            ylabel="Ground state probability",
            xticks=sites,
            xlim=(0.32, sites[-1] + 0.68),
            ylim=(0, 1.07),
        )
        if i == 0 and exp is not None:
            right.legend(
                fontsize=7,
                loc="lower center",
                bbox_to_anchor=(0.5, 1),
                ncol=2,
                borderaxespad=0.15,
                frameon=False,
            )
    return fig


def figure5_comparison(data):
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 2.8), layout="constrained")
    for axis, name, ground in zip(axes, ("Even", "Odd"), data["opposite_ground"]):
        site_dynamics_panel(fig, axis, data["t"], 1 - ground, every=10)
        axis.set_title(name + " subspace")
    fig.suptitle("TCNG site dynamics with readout correction")
    return fig


def figure8(data):
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 5.2), layout="constrained")
    time = data["appendix_t"]
    for axis, key, ylabel, stride, letter in (
        (axes[0, 0], "appendix_large", "Site", 5, "a"),
        (axes[1, 0], "appendix_mixed", "Site", 3, "b"),
    ):
        density = data[key]
        view = density_image(axis, time, density)
        axis.set(
            xlabel=r"$\Omega t/(2\pi)$",
            ylabel=ylabel,
            xlim=(0, time[-1]),
            yticks=np.arange(stride, density.shape[1] + 1, stride),
        )
        density_colorbar(
            fig,
            axis,
            view,
            ticks=np.linspace(-1, 1, 9),
            label_text=r"$\langle Z\rangle$",
        )
        label(axis, letter, -0.16, 1.05)
    energy = data["scar_energy"]
    tower = data["scar_tower"]
    for axis, key, ylabel, color in (
        (axes[0, 1], "scar_weight", "Overlap with the initial state", "#4187b6"),
        (axes[1, 1], "scar_alternating_entropy", "Entanglement entropy", "#288e27"),
    ):
        values = data[key]
        axis.plot(energy, values, "o", ms=3, mew=0.25, color=color, alpha=0.58)
        axis.plot(energy[tower], values[tower], "x", ms=5, mew=0.9, color="#d72020")
        edge = 1.1 * np.max(np.abs(energy))
        axis.set(ylabel=ylabel, xlim=(-edge, edge))
        axis.xaxis.set_major_locator(MaxNLocator(9, integer=True))
    axes[0, 1].set(yscale="log", ylim=(1e-6, 1))
    axes[1, 1].set(xlabel="Energy")
    if energy.size == 610:
        axes[1, 1].set(ylim=(0.9, 3.2))
    label(axes[0, 1], "c", -0.22, 1.05)
    return fig


def draw(out, values, *, compare):
    """Render the paper panels and, at full scale, the simulation comparisons."""
    if compare:
        with np.load(REFERENCE, allow_pickle=False) as source:
            experiment = dict(source.items())
    else:
        experiment = None
    with plt.rc_context(
        {
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 10,
            "axes.linewidth": 0.73,
            "legend.handlelength": 1.8,
        }
    ):
        plots = (
            ("figure2", figure2(values, experiment)),
            ("figure4", figure4(values, experiment)),
            ("figure5", figure5(values, experiment)),
            ("figure8", figure8(values)),
        )
        if compare:
            plots += (
                ("figure4_comparison", figure4_comparison(values)),
                ("figure5_comparison", figure5_comparison(values)),
            )
        for name, fig in plots:
            fig.savefig(
                out / f"{name}.png",
                dpi=180,
                bbox_inches="tight",
                pad_inches=0.06,
            )
            plt.close(fig)
