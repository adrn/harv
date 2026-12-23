"""Make the figures for the math note on Thiele-Innes priors.

Run from the repository root::

    uv run --group dev python docs/math-notes/make_figures.py

Every curve is evaluated from the formulas in ``thiele-innes-priors.md``; nothing is
fit or simulated except the dots in the RV figure, which are draws from the priors.
"""

from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch
from matplotlib.patheffects import Normal

from harv.kepler.orbits import thiele_innes_unit

OUT = Path(__file__).parent / "figures"

INK, MUTED, GRID = "#191919", "#666666", "#dddddd"
PHYSICAL, GAUSSIAN = "#257de0", "#f47230"  # the two priors
PLUS, MINUS = "#00b894", "#6a4ce2"  # z_+ and z_-
# Draws text as outlines: rasterized mathtext clips the minus sign off "z_-".
OUTLINE = {"path_effects": [Normal()]}
COMPONENT = "#aaaaaa"  # members of a mixture
SAMPLED, LINEAR = "#f2a600", "#ee7fac"  # how a variable is handled (diagram only)

plt.style.use("default")  # not whatever the local matplotlibrc says
plt.rcParams.update(
    {
        "font.size": 11,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "axes.titlesize": 11.5,
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "text.color": INK,
        "lines.linewidth": 2,
        "legend.frameon": False,
        "savefig.dpi": 160,
        "savefig.facecolor": "white",
    }
)


def rayleigh(r, scale):
    """Density of the length of a 2-vector of Gaussians of width ``scale``."""
    return r / scale**2 * np.exp(-0.5 * (r / scale) ** 2)


def half_normal(x):
    """Density of ``|x|`` for a unit Gaussian ``x``."""
    return np.sqrt(2 / np.pi) * np.exp(-0.5 * x**2)


def maxwell(a, scale):
    """Density of the length of a 3-vector of Gaussians of width ``scale``."""
    return np.sqrt(2 / np.pi) * a**2 / scale**3 * np.exp(-0.5 * (a / scale) ** 2)


def z_from_campbell(a0, cos_i, omega, node):
    """``z_+`` and ``z_-`` from harv's own Thiele-Innes constants."""
    A, B, F, G = (
        a0 * float(c)
        for c in thiele_innes_unit(
            np.cos(omega), np.sin(omega), np.cos(node), np.sin(node), cos_i
        )
    )
    return ((A + G) + 1j * (B - F)) / 2, ((A - G) + 1j * (B + F)) / 2


def arrow(ax, start, end, color):
    """Draw a vector; complex numbers are (North, East), and East is plotted as x."""
    ax.annotate(
        "",
        xy=(end.imag, end.real),
        xytext=(start.imag, start.real),
        arrowprops={
            "arrowstyle": "-|>",
            "color": color,
            "lw": 2.4,
            "shrinkA": 0,
            "shrinkB": 0,
            "mutation_scale": 15,
        },
        zorder=5,
    )


def sky_axes(ax, lim, *, compass=True):
    """Equal axes with North up and East to the left."""
    ax.set(xlim=(lim, -lim), ylim=(-lim, lim), aspect="equal", xticks=[], yticks=[])
    ax.spines[:].set_visible(False)
    if compass:
        x0, y0, size = -0.62 * lim, -0.95 * lim, 0.25 * lim
        style = {"arrowstyle": "->", "color": MUTED, "lw": 1.2}
        ax.annotate("", (x0, y0 + size), (x0, y0), arrowprops=style)
        ax.annotate("", (x0 + size, y0), (x0, y0), arrowprops=style)
        ax.text(x0, y0 + 1.08 * size, "N", ha="center", va="bottom", color=MUTED)
        ax.text(x0 + 1.12 * size, y0, "E", ha="right", va="center", color=MUTED)


def figure_circles():
    """The projected orbit as the sum of two counter-rotating circular motions."""
    fig = plt.figure(figsize=(10, 8.4), layout="constrained")
    fig.get_layout_engine().set(h_pad=0.08)
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.75, 1])
    ax1, ax2 = top.subplots(1, 2)

    cos_i, omega, node = 0.5, np.radians(30), np.radians(50)
    zp, zm = z_from_campbell(1.0, cos_i, omega, node)
    f = np.linspace(0, 2 * np.pi, 400)

    # (a) the two complex numbers
    sky_axes(ax1, 1.08)
    ax1.axhline(0, color=GRID, lw=1, zorder=0)
    ax1.axvline(0, color=GRID, lw=1, zorder=0)
    arrow(ax1, 0j, zp, PLUS)
    arrow(ax1, 0j, zm, MINUS)
    for radius, start, color in ((0.44, zp, PLUS), (0.17, zm, MINUS)):
        t = np.linspace(0, np.angle(start), 50)
        ax1.plot(radius * np.sin(t), radius * np.cos(t), color=color, lw=1.3)
    ax1.text(0.80, 0.15, r"$z_+$", fontsize=16, ha="right", va="center")
    ax1.text(
        0.44, -0.05, r"length $a_0(1+\cos i)/2$", ha="center", va="top", fontsize=10.5
    )
    ax1.text(0.33, 0.40, r"angle $\Omega+\omega$", ha="right")
    ax1.text(0.10, 0.30, r"$z_-$", fontsize=16, ha="right", va="center", **OUTLINE)
    ax1.text(-0.06, 0.24, r"length $a_0(1-\cos i)/2$", ha="left", fontsize=10.5)
    ax1.text(-0.06, 0.12, r"angle $\Omega-\omega$", ha="left", fontsize=10.5)
    ax1.set_title(r"(a) $z_+$ and $z_-$: two lengths and two angles on the sky")

    # (b) they rotate in opposite senses and add up to the ellipse
    sky_axes(ax2, 1.08, compass=False)
    orbit = zp * np.exp(1j * f) + zm * np.exp(-1j * f)
    ax2.plot(orbit.imag, orbit.real, color=INK, zorder=3)
    f0 = np.radians(12)
    p, q = zp * np.exp(1j * f0), zm * np.exp(-1j * f0)
    ax2.add_patch(Circle((0, 0), abs(zp), fill=False, ec=PLUS, ls=(0, (4, 3)), lw=1.3))
    ax2.add_patch(
        Circle((p.imag, p.real), abs(zm), fill=False, ec=MINUS, ls=(0, (4, 3)), lw=1.3)
    )
    arrow(ax2, 0j, p, PLUS)
    arrow(ax2, p, p + q, MINUS)
    ax2.plot(
        (p + q).imag, (p + q).real, "o", ms=9, mfc=INK, mec="white", mew=1.5, zorder=6
    )
    ax2.plot(0, 0, "+", color=INK, ms=8)
    ax2.text(0.36, -0.05, r"$z_+e^{+\mathrm{i}f}$", ha="center", va="top", fontsize=14)
    ax2.annotate(
        r"$z_-e^{-\mathrm{i}f}$",
        ((p + q / 2).imag, (p + q / 2).real),
        (0.86, -0.45),
        ha="center",
        va="center",
        **OUTLINE,
        fontsize=14,
        arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.8},
    )
    ax2.annotate(
        "position at\ntrue anomaly $f$",
        ((p + q).imag, (p + q).real),
        (0.36, 0.42),
        ha="center",
        va="center",
        fontsize=10.5,
        arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.8, "shrinkB": 6},
    )
    ax2.set_title("(b) turning them in opposite directions traces the orbit")

    # (c) inclination is the balance between the two
    axes = bottom.subplots(2, 5, height_ratios=[2.2, 1])
    for k, c in enumerate((1.0, 0.5, 0.0, -0.5, -1.0)):
        ax = axes[0, k]
        zp, zm = z_from_campbell(1.0, c, omega, node)
        orbit = zp * np.exp(1j * f) + zm * np.exp(-1j * f)
        sky_axes(ax, 1.12, compass=False)
        ax.plot(orbit.imag, orbit.real, color=INK, lw=1.8)
        ax.plot(0, 0, "+", color=INK, ms=6)
        if c != 0:  # direction of motion
            j = 60
            ax.annotate(
                "",
                (orbit[j + 6].imag, orbit[j + 6].real),
                (orbit[j].imag, orbit[j].real),
                arrowprops={"arrowstyle": "-|>", "color": INK, "lw": 1.5},
            )
        name = {1.0: "face-on", 0.0: "edge-on", -1.0: "face-on, reversed"}.get(c, "")
        ax.set_title(
            rf"$\cos i={c:g}$" + (f"\n{name}" if name else "\n"),
            loc="center",
            fontsize=10.5,
        )
        bar = axes[1, k]
        bar.barh([1, 0], [abs(zp), abs(zm)], color=[PLUS, MINUS], height=0.55)
        bar.set(xlim=(0, 1.25), ylim=(-0.6, 1.6), xticks=[], yticks=[])
        bar.spines["bottom"].set_visible(False)
        for y, value in ((1, abs(zp)), (0, abs(zm))):
            bar.text(value + 0.04, y, f"{value:.2g}", va="center", fontsize=9.5)
        if k == 0:
            bar.set_yticks([1, 0], [r"$|z_+|/a_0$", r"$|z_-|/a_0$"])
            bar.tick_params(length=0, labelcolor=INK)
    bottom.suptitle(
        "(c) the inclination is the balance between their lengths, "
        r"which always add up to $a_0$",
        x=0.012,
        ha="left",
        fontsize=11.5,
    )
    fig.savefig(OUT / "z-plus-minus.png")


def figure_rv():
    """The RV amplitude plane, the two priors, and the mixture."""
    rng = np.random.default_rng(42)
    fig, axes = plt.subplots(
        1, 3, figsize=(9.4, 3.9), layout="constrained", width_ratios=[1, 1, 1.15]
    )
    n = 1500
    K, omega = rng.normal(size=n), rng.uniform(0, 2 * np.pi, n)
    clouds = (
        (
            np.array([K * np.cos(omega), K * np.sin(omega)]),
            PHYSICAL,
            "(a) physical prior:\nGaussian $K$, uniform $\\omega$",
        ),
        (
            rng.normal(size=(2, n)),
            GAUSSIAN,
            "(b) Gaussian prior\non each amplitude",
        ),
    )
    for ax, (xy, color, title) in zip(axes, clouds, strict=False):
        ax.plot(*xy, "o", ms=2.6, mec="none", mfc=color, alpha=0.6)
        ax.set(
            xlim=(-3.2, 3.2),
            ylim=(-3.2, 3.2),
            aspect="equal",
            xlabel=r"$K\cos\omega\,/\,\sigma_K$",
            ylabel=r"$K\sin\omega\,/\,\sigma_K$",
            title=title,
        )

    ax, r = axes[2], np.linspace(1e-4, 3.4, 600)
    for k, lam in enumerate((0.02, 0.1, 0.3, 0.7)):
        ax.plot(
            r,
            rayleigh(r, np.sqrt(lam)),
            color=COMPONENT,
            lw=1.1,
            label="members of the mixture" if k == 0 else None,
        )
    ax.plot(r, half_normal(r), color=PHYSICAL, label="physical prior")
    ax.plot(r, rayleigh(r, 1), color=GAUSSIAN, label="Gaussian prior on each amplitude")
    ax.set(
        xlim=(0, 3.4),
        ylim=(0, 2.4),
        xlabel=r"$|K|\,/\,\sigma_K$",
        ylabel="prior density",
        title="(c) what each prior\nsays about $|K|$",
    )
    fig.legend(
        *axes[2].get_legend_handles_labels(), loc="outside lower center", ncols=3
    )
    fig.savefig(OUT / "rv-priors.png")


def figure_uv():
    """What U and V each do to the prior on the size and inclination."""
    fig, axes = plt.subplots(
        1, 3, figsize=(9.6, 3.9), layout="constrained", width_ratios=[1.15, 1, 1]
    )

    # (a) the map between (|z+|, |z-|) and (a0, cos i)
    ax = axes[0]
    for a0 in (0.5, 1.0, 1.5):
        ax.plot([0, a0], [a0, 0], color=INK, lw=1.3)
        ax.text(a0 + 0.02, 0.03, rf"$a_0={a0:g}$", fontsize=8.5, ha="left")
    for c in (0.6, 0.0, -0.6):
        w = (1 + c) / 2
        ax.plot([0, 1.62 * w], [0, 1.62 * (1 - w)], color=MUTED, lw=1, ls=(0, (4, 3)))
        ax.text(
            1.66 * w,
            1.66 * (1 - w),
            rf"$\cos i={c:g}$",
            fontsize=9.5,
            rotation=0,
            ha="left",
            va="center",
        )
    ax.set(
        xlim=(0, 1.95),
        ylim=(0, 1.95),
        aspect="equal",
        xticks=[0, 0.5, 1, 1.5],
        yticks=[0, 0.5, 1, 1.5],
        xlabel=r"$|z_+|\,/\,\sigma_a$",
        ylabel=r"$|z_-|\,/\,\sigma_a$",
        title="(a) lines of constant size\nand constant inclination",
    )

    # (b) U: the distribution of a0
    ax, a = axes[1], np.linspace(1e-3, 3.6, 500)
    for k, u in enumerate((0.25, 0.5, 0.75, 1.0)):
        ax.plot(
            a,
            maxwell(a, u),
            color=COMPONENT,
            lw=1.1,
            label="members of the mixture" if k == 0 else None,
        )
    # Gaussian prior: |z+-| both Rayleigh of width sqrt(1/2), summed.
    r = np.linspace(0, 1, 401)[None, :] * a[:, None]
    s = np.sqrt(0.5)
    gauss_a = np.trapezoid(rayleigh(r, s) * rayleigh(a[:, None] - r, s), r, axis=1)
    ax.plot(a, half_normal(a), color=PHYSICAL, label="physical prior")
    ax.plot(a, gauss_a, color=GAUSSIAN, label="Gaussian prior on $A,B,F,G$")
    ax.set(
        xlim=(0, 3.6),
        ylim=(0, 2.5),
        xlabel=r"$a_0\,/\,\sigma_a$",
        ylabel="prior density",
        title="(b) $U$ sets the scale\nof the orbit size",
    )

    # (c) V: the distribution of cos i
    ax, c = axes[2], np.linspace(-1, 1, 601)
    w = (1 + c) / 2

    def p_cos_i(v):
        q = w**2 / v + (1 - w) ** 2 / (1 - v)
        return w * (1 - w) / (v * (1 - v) * q**2)

    for v in (0.05, 0.2, 0.8, 0.95):
        ax.plot(
            c,
            p_cos_i(v),
            color=COMPONENT,
            lw=1.1,
        )
    ax.plot(c, np.full_like(c, 0.5), color=PHYSICAL)
    ax.plot(c, p_cos_i(0.5), color=GAUSSIAN)
    ax.set(
        xlim=(-1, 1),
        ylim=(0, 2.5),
        xlabel=r"$\cos i$",
        ylabel="prior density",
        title="(c) $V$ favors a range\nof inclinations",
    )
    fig.legend(
        *axes[1].get_legend_handles_labels(), loc="outside lower center", ncols=3
    )
    fig.savefig(OUT / "u-v-mixture.png")


def figure_map():
    """How the variables of the astrometric model depend on each other."""
    fig, ax = plt.subplots(figsize=(10, 4.9), layout="constrained")
    ax.set(xlim=(0, 11), ylim=(0, 5.4))
    ax.axis("off")

    def box(x, y, w, h, title, kind, text, edge=MUTED, face="white"):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.02,rounding_size=0.09",
                ec=edge,
                fc=face,
                lw=1.6,
            )
        )
        style = {"ha": "center", "va": "center"}
        ax.text(x + w / 2, y + h - 0.24, title, fontsize=13, **style)
        if kind:
            ax.text(x + w / 2, y + h - 0.58, kind, fontsize=9.8, **style)
        y_text = y + (h - (0.72 if kind else 0.4)) / 2
        ax.text(x + w / 2, y_text, text, fontsize=9.8, color=MUTED, **style)

    def link(x0, y0, x1, y1, style="-|>", label=None):
        ax.annotate(
            "",
            (x1, y1),
            (x0, y0),
            arrowprops={
                "arrowstyle": style,
                "color": INK,
                "lw": 1.5,
                "mutation_scale": 14,
                "shrinkA": 2,
                "shrinkB": 2,
            },
        )
        if label:
            x, y = (x0 + x1) / 2, (y0 + y1) / 2 + 0.13
            ax.text(x, y, label, ha="center", va="bottom", fontsize=9.5)

    sampled = {"edge": SAMPLED, "face": "#fef6e5"}
    linear = {"edge": LINEAR, "face": "#fdf0f6"}
    y, h = 1.85, 1.4
    text = "set the prior widths of\n$z_+$ and $z_-$; not physical"
    box(0.1, y, 2.3, h, "$U,\\ V$", "2 real numbers", text, **sampled)
    text = "two circular motions;\nGaussian given $U,V$"
    box(3.5, y, 2.1, h, "$z_+,\\ z_-$", "2 complex numbers", text, **linear)
    text = "Thiele-Innes\nconstants"
    box(6.4, y, 1.9, h, "$A,\\ B,\\ F,\\ G$", "4 real numbers", text, **linear)
    box(9.1, y, 1.8, h, "data", None, "measured\npositions")
    title = "$a_0,\\ \\cos i,\\ \\omega,\\ \\Omega$"
    text = "size and orientation\n(Campbell elements)"
    box(3.15, 3.8, 2.8, h, title, "4 real numbers", text)
    text = "position along the\norbit at each time"
    box(6.05, 0.1, 2.6, h, "$P,\\ e,$ phase", "3 real numbers", text, **sampled)

    mid = y + h / 2
    link(2.4, mid, 3.5, mid, label="prior\nwidths")
    link(5.6, mid, 6.4, mid, "<|-|>", "linear\nmap")
    link(8.3, mid, 9.1, mid, label="linear")
    link(4.55, 3.8, 4.55, y + h, "<|-|>")
    label = "same information (up to the mirror orbit)"
    ax.text(4.7, (3.8 + y + h) / 2, label, fontsize=9.5, va="center")
    link(8.65, 0.85, 9.75, y)
    ax.text(9.35, 1.18, "shape of the\nlinear terms", fontsize=9.5, va="center")

    keys = (
        (0.15, sampled, "nonlinear: sampled\n($U,V$ can be integrated instead)"),
        (3.2, linear, "linear: marginalized\nanalytically"),
    )
    for x, color, text in keys:
        ax.add_patch(
            FancyBboxPatch(
                (x, 0.55),
                0.3,
                0.3,
                ec=color["edge"],
                fc=color["face"],
                lw=1.6,
                boxstyle="round,pad=0.02,rounding_size=0.05",
            )
        )
        ax.text(x + 0.45, 0.7, text, va="center", fontsize=9.8)
    fig.savefig(OUT / "variables.png")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for make in (figure_map, figure_circles, figure_rv, figure_uv):
        make()
