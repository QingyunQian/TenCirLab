"""Figure layout and conventions of arXiv:2405.14514v2 and its supplement."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FormatStrFormatter

TF = (0.4, 0.6, 0.8, 1.2)
TF_COLORS = ["#67000d", "#b21218", "#e53228", "#fca588"]
ANNEALED = r"$\Delta\widetilde{S}^{(2)}$"
BOTH = r"$\Delta\overline{S}^{(2)},\ \Delta\widetilde{S}^{(2)}$"
LOG = r"$\log(|\langle S_i^+(t)\rangle|^2)$"


def save(fig, out, name):
    fig.savefig(out / (name + ".png"), dpi=180, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


def axis(ax, title, label, *, x=0.05, y=0.1, xlabel=r"$t$", position=0.75):
    ax.set_title(title, pad=7)
    ax.set_xlabel(xlabel)
    ax.xaxis.set_label_coords(position, -0.06)
    ax.text(x, y, f"$({label})$", transform=ax.transAxes)
    ax.tick_params(direction="out", length=4)


def curve(ax, x, y, c, theta):
    ax.plot(x, y, color=c, lw=2, label=rf"$\theta={theta:g}$")


def sampled(ax, values, offset):
    times = np.arange(values.shape[-1]) + offset
    for theta, c, mean, ratio in zip(TF[1:], TF_COLORS[1:], *values):
        curve(ax, times, mean, c, theta)
        ax.plot(times, ratio, "kx", ms=7, mew=1.4)


def crossings(ax, data):
    sizes = sorted(
        int(k[5:-5]) for k in data if k.startswith("cross") and k.endswith("0406")
    )
    full = len(sizes) > 1
    for tag in ("0406", "0608"):
        for n, marker, c in zip(sizes, "soh", ["darkorange", "red", "darkred"]):
            key = f"cross{n}_{tag}"
            if key in data:
                tm = data[key]
                ax.plot(
                    np.arange(1, len(tm) + 1),
                    tm,
                    marker + "-",
                    ms=7,
                    lw=1.2,
                    mfc="none",
                    color=c,
                    label=f"$N={n}$" if tag == "0406" else None,
                )
        x = np.linspace(1, 32 if full else 3, 200)
        ax.plot(x, np.polyval(data["fit" + tag], x), color="black", lw=1.8)
    if full:
        ax.set(
            xlim=(0, 32), ylim=(0, 400), xticks=[0, 20], yticks=np.arange(0, 401, 100)
        )
        ax.text(
            16,
            200,
            r"$\theta_1=0.4,\theta_2=0.6$",
            rotation=55,
            color="brown",
            fontsize=13,
        )
        ax.text(
            20,
            80,
            r"$\theta_1=0.6,\theta_2=0.8$",
            rotation=55,
            color="blue",
            fontsize=13,
        )
    ax.legend(loc="upper left", fontsize=18)


def figure1(data, out):
    fig, (a, b, c, d) = plt.subplots(1, 4, figsize=(16, 3.8))
    fig.subplots_adjust(wspace=0.25, left=0.01, right=0.99, bottom=0.02, top=0.98)
    for th, clr, line in zip(TF, TF_COLORS, data["tf"]):
        curve(a, np.arange(1, len(line) + 1), line, clr, th)
    if data["cut"] == 16:
        a.set(
            xlim=(0, 250),
            xticks=[0, 100, 200],
            ylim=(-0.096, 1.99),
            yticks=[0, 0.5, 1, 1.5],
        )
    a.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    a.legend(title=r"$\mathrm{TF}$", loc="upper right")
    axis(a, ANNEALED, "a", position=0.95)
    sampled(b, data["taf"], 0)
    b.set(
        xlim=(-0.05, 11.05),
        xticks=[0, 5, 10],
        ylim=(-0.055, 1.13),
        yticks=[0, 0.25, 0.50, 0.75, 1],
    )
    b.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    b.legend(title=r"$\mathrm{TAF}$", loc="upper right")
    axis(b, BOTH, "b")
    crossings(c, data)
    axis(c, r"$t_M$", "c", x=0.85, xlabel=r"$N_A$", position=0.95)
    for th, line, rate in zip([0.2, 0.4, 0.6, 0.8], data["op1"], data["rate"]):
        x = np.sqrt(np.arange(1, len(line) + 1))
        curve(d, x, np.log(line), plt.get_cmap("Reds")(th / 1.2), th)
        d.plot(x[15:], np.log(th**2 / 4) - rate * x[15:], "k--", lw=1.3)
    d.set(xlim=(1, 6.4), ylim=(-8, 0), yticks=[0, -2, -4, -6, -8])
    d.legend(fontsize=18, loc="upper right")
    axis(d, LOG, "d", xlabel=r"$\sqrt{t}$")
    save(fig, out, "figure1")


def figure3(data, out):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.4))
    fig.subplots_adjust(wspace=0.30, left=0.01, right=0.99, bottom=0.02, top=0.98)
    angles = [0.05, 0.1, 0.15, 0.2, 0.4, 0.6, 0.8]
    for ax, label, group, palette, span in zip(
        axes,
        "ab",
        [range(4), range(4, 7)],
        [plt.get_cmap("Reds"), plt.get_cmap("Blues")],
        [0.4, 1.6],
    ):
        for idx in group:
            theta = angles[idx]
            signal = data["op2"][idx]
            times = np.arange(1, len(signal) + 1)
            curve(ax, times, np.log(signal), palette(theta / span), theta)
        ax.set(
            xlim=(1, 15),
            ylim=(-20, 0),
            xticks=[5, 10, 15],
            yticks=[0, -5, -10, -15, -20],
        )
        ax.legend(loc="upper right")
        axis(ax, LOG, label)
    save(fig, out, "figure3")


def supplement(data, out):
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(13.2, 4.8))
    fig.subplots_adjust(wspace=0.23, left=0.01, right=0.99, bottom=0.02, top=0.98)
    sampled(a, data["color_tf"], 1)
    a.set(yscale="log", ylim=(0.001, 3), xlim=(-0.06, 12), xticks=[0, 5, 10])
    axis(a, BOTH, "a", x=0.85, y=0.9, position=0.69)
    for th, clr, line in zip(TF[1:], TF_COLORS[1:], data["color_bulk"]):
        curve(b, np.arange(len(line)), line, clr, th)
    b.set(yscale="log", ylim=(0.001, 10), xlim=(-0.06, 25), xticks=[0, 10, 20])
    axis(b, ANNEALED, "b", x=0.85, y=0.9, position=0.69)
    for ax in (a, b):
        ax.legend(title=r"$\mathrm{TF}$", loc="lower left", handlelength=1.7)
    sampled(c, data["color_taf"], 1)
    c.set(ylim=(-0.04, 0.925), xlim=(-0.05, 12), xticks=[0, 5, 10])
    c.legend(title=r"$\mathrm{TAF}$", loc="upper right")
    axis(c, BOTH, "c", position=0.69)
    save(fig, out, "figureS2")

    fig, ax = plt.subplots(figsize=(6.5, 4.9))
    for th, line in zip(TF, data["large_taf"]):
        curve(ax, np.arange(1, len(line) + 1), line, plt.get_cmap("Reds")(th / 1.2), th)
    ax.set(xlabel=r"$t$", ylabel=r"$\Delta\widetilde S_A^{(2)}$")
    ax.legend(title=r"$\mathrm{TAF}$", loc="upper right")
    ax.set_xticks([5, 10, 15] if data["cut"] == 16 else [1, 3, 5, 7])
    save(fig, out, "figureS3")


def plot(data, out):
    with plt.rc_context(
        {
            "mathtext.fontset": "cm",
            "font.family": "serif",
            "font.size": 19,
            "axes.formatter.use_mathtext": True,
            "legend.frameon": False,
            "legend.handlelength": 1.1,
            "legend.fontsize": 20,
            "legend.labelspacing": 0.48,
            "legend.handletextpad": 0.7,
        }
    ):
        figure1(data, out)
        figure3(data, out)
        supplement(data, out)
