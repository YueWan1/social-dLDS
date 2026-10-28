"""Fig 5 (Interpreting the geometry operators), as pieces at their printed size:

  F5a.pdf    130.7 x 32 mm   a: left, the median of z (solid) and s (dashed) of f_4, f_11, f_10 against the separation (band: 25-75% of
                             f_4), dashed line where P(c_4 != 0) = 0.5; right, P(c_4 != 0) against the separation, one line per bearing
                             octant of the intruder
  F5b.pdf    130.7 x 42 mm   b: the intruder's position in the resident's frame on frames with c_4 != 0 (left; dashed circle where
                             P(c_4 != 0) = 0.5) and with c_11 or c_10 != 0 in eight groups by sign (right; stars, group means; lines, the
                             bearing axes u_11 and u_10)

Panels a, b of the Fig 5 that held all four dyadic operators until 2026-10-27 (its c-f are now Fig 6, F6_social_operators.py).
Reads out/statistics/F5/geometry_operators.json.  Writes out/figures/F5/.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from dlds_release.data import paths
from dlds_release.plotting import labels as lb, panels as pn, skeleton as sk, style

OPC = style.OPERATOR_COLOUR
GREY = "#4a4f55"
OCTANT_COLOURS = [plt.get_cmap("twilight")(o / 8) for o in range(8)]
# b right, the colours of the published panel (fig_c11_with_f7f10.py --both4top): the four one-operator lobes, then the four co-active
# sign pairs drawn on top, a little more opaque
COMPASS = {"f11+": ("#8e4585", 0.11), "f11-": ("#2e7d8f", 0.15), "f10+": ("#e08a2b", 0.10), "f10-": ("#c0392b", 0.10),
           "f11+f10+": ("#2ca02c", 0.12), "f11+f10-": ("#1f5fbf", 0.12), "f11-f10+": ("#d6278a", 0.20), "f11-f10-": ("#d4a000", 0.16)}
AXIS_COLOUR = {11: "#5b2c6f", 10: "#8a4b12"}
# the left and right plots of a and b one above the other (user 2026-10-27); the left edge as in Fig 6c
LEFT, RIGHT = style.LEFT_MM, 61.0
PLOT = 33.0  # the width of each plot of a and b


page = sk.points_to_page  # (n, 2) points (forward, left) -> page (x, y)


# ---- a ---------------------------------------------------------------------------------------------------------------------------
def piece_a(g, path, W=style.TEXTWIDTH_MM, H=32.0):
    fig = style.figure(W, H)
    pn.letter(fig, W, H, 0.5, H - 0.3, "a")
    ze = np.asarray(g["z_edges"])
    xc = (ze[:-1] + ze[1:]) / 2
    ax = pn.axes_mm(fig, W, H, LEFT, 7.0, PLOT, H - 14.5)
    pn.heading(fig, W, H, LEFT + PLOT / 2, H - 0.4, "$z$ and $s$ against the separation")
    for key, m in (("f_4", 4), ("f_11", 11), ("f_10", 10)):
        e = g["scalars"][key]
        for name, ls in (("z", "-"), ("s", (0, (3, 1.5)))):
            q = np.array([[np.nan if v is None else v for v in r] for r in e[name]])
            if m == 4:
                ax.fill_between(xc, q[:, 0], q[:, 2], color=OPC[m], alpha=0.15, lw=0)
            ax.plot(xc, q[:, 1], color=OPC[m], lw=1.0, ls=ls)
    gate = g["gate"]["half_separation"]
    ax.axvline(gate, color=GREY, lw=0.5, ls=(0, (2, 2)), zorder=0)
    ax.set_xlim(ze[0], ze[-1])
    ax.set_ylim(0, 2.6)
    ax.set_yticks([0, 1, 2])
    ax.set_xlabel("separation (px)", labelpad=1)
    ax.set_ylabel("$z$, $s$", labelpad=1)
    pn.tidy(ax)
    handles = [Line2D([], [], color=OPC[m], lw=1.0) for m in (4, 11, 10)] + [Line2D([], [], color="black", lw=1.0),
                                                                             Line2D([], [], color="black", lw=1.0, ls=(0, (3, 1.5)))]
    ax.legend(handles, [lb.op(4), lb.op(11), lb.op(10), "$z$", "$s$"], loc="upper left", ncol=5, frameon=False, handlelength=1.3,
              columnspacing=0.7, handletextpad=0.3, borderaxespad=0.1)
    # right: the gate by bearing octant
    ge = np.asarray(g["gate_edges"])
    xg = (ge[:-1] + ge[1:]) / 2
    bx = pn.axes_mm(fig, W, H, RIGHT, 7.0, PLOT, H - 14.5)
    pn.heading(fig, W, H, RIGHT + PLOT / 2, H - 0.4, "$P(c_4\\neq0)$, one line per bearing octant")
    p = np.array([[np.nan if v is None else v for v in r] for r in g["gate"]["p"]])
    for o in range(8):
        bx.plot(xg, p[:, o], color=OCTANT_COLOURS[o], lw=0.9, label=g["octants"][o])
    bx.set_xlim(ge[0], ge[-1])
    bx.set_ylim(0, 1.02)
    bx.set_yticks([0, 0.5, 1])
    bx.set_xlabel("separation (px)", labelpad=1)
    bx.set_ylabel("$P(c_4\\neq0)$", labelpad=1)
    pn.tidy(bx)
    style.save(fig, path, W, H)


# ---- b ---------------------------------------------------------------------------------------------------------------------------
def polar_frame(ax, lim=800):
    for r in (200, 400, 600):
        ax.add_patch(plt.Circle((0, 0), r, fill=False, ec="#d8d8d8", lw=0.4, zorder=0))
    ax.axhline(0, color="#e6e6e6", lw=0.4, zorder=0)
    ax.axvline(0, color="#e6e6e6", lw=0.4, zorder=0)
    ax.annotate("", xy=(0, 110), xytext=(0, -40), arrowprops=dict(arrowstyle="-|>", color="black", lw=0.8, mutation_scale=6), zorder=12)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xticks([-600, 0, 600])
    ax.set_yticks([-600, 0, 600])
    ax.set_xlabel("right of the resident (px)", labelpad=1)
    pn.tidy(ax)


def piece_b(g, path, W=style.TEXTWIDTH_MM, H=42.0):
    fig = style.figure(W, H)
    pn.letter(fig, W, H, 0.5, H - 0.3, "b")
    S = PLOT
    ax = pn.axes_mm(fig, W, H, LEFT, 6.5, S, S)
    f4 = g["f4_positions"]
    pn.heading(fig, W, H, LEFT + S / 2, H - 0.4, "intruder position, $c_4\\neq0$")
    pts = page(f4["points"])
    ax.scatter(pts[:, 0], pts[:, 1], s=0.5, color=OPC[4], alpha=0.08, linewidths=0, rasterized=True, zorder=2)
    polar_frame(ax)
    r = f4["gate_radius"]
    t = np.linspace(0, 2 * np.pi, 400)
    ax.plot(r * np.cos(t), r * np.sin(t), color="black", lw=0.7, ls=(0, (3, 2)), zorder=9)
    ax.text(r * 0.72, -r * 0.72 - 30, f"{r:.0f} px", fontsize=style.MIN_PT, ha="left", va="top", zorder=11,
            bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.8))
    ax.set_ylabel("ahead (px)", labelpad=1)
    # right: the compass
    cp = g["compass"]
    bx = pn.axes_mm(fig, W, H, RIGHT, 6.5, S, S)
    pn.heading(fig, W, H, RIGHT + S / 2, H - 0.4, "$c_{11}$ or $c_{10}\\neq0$")
    for z, grp in enumerate(cp["groups"]):  # the json lists the four lobes first, so the co-active groups are drawn on top
        p_ = page(grp["points"])
        colour, alpha = COMPASS[grp["name"]]
        bx.scatter(p_[:, 0], p_[:, 1], s=0.5, color=colour, alpha=alpha, linewidths=0, rasterized=True, zorder=2 + z * 0.1)
    for grp in cp["groups"]:
        mx, my = page([grp["mean"]])[0]
        bx.scatter(mx, my, marker="*", s=28, color=COMPASS[grp["name"]][0], edgecolors="white", linewidths=0.4, zorder=10)
    polar_frame(bx)
    for m in (11, 10):
        a = page([cp["axes"][str(m)]["px"]])[0] * 760
        bx.plot([-a[0], a[0]], [-a[1], a[1]], color=AXIS_COLOUR[m], lw=0.9 if m == 11 else 0.6, ls="-", zorder=8)
        bx.text(a[0] * 1.02, a[1] * 1.02, lb.vec("u", m), fontsize=style.MIN_PT, ha="left" if a[0] > 0 else "right",
                va="bottom" if a[1] > 0 else "top", zorder=11)
    names = {"f11+": f"{lb.phase(11, '+')} alone", "f11-": f"{lb.phase(11, '-')} alone", "f10+": f"{lb.phase(10, '+')} alone",
             "f10-": f"{lb.phase(10, '-')} alone"}
    y = H - 6.0
    for grp in cp["groups"]:
        n = grp["name"]
        label = names.get(n) or (lb.phase(11, n[3]) + lb.phase(10, n[7]))
        fig.add_artist(Line2D([(RIGHT + S + 3.0) / W], [y / H], marker="o", ms=3, color=COMPASS[n][0], lw=0, transform=fig.transFigure))
        pn.text(fig, W, H, RIGHT + S + 5.0, y, f"{label}: {grp['share']:.0%}")
        y -= 3.6
    style.save(fig, path, W, H)


def main():
    g = paths.read_statistics("F5", "geometry_operators")
    out = paths.out_dir("figures", "F5")
    piece_a(g, out / "F5a.pdf")
    piece_b(g, out / "F5b.pdf")
    pn.preview(out / "F5_preview.pdf", [(32, [(out / "F5a.pdf", 0)]), (42, [(out / "F5b.pdf", 0)])], gap_mm=1.5)


if __name__ == "__main__":
    main()
