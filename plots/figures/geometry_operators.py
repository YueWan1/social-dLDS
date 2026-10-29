"""The geometry operators f_4, f_11 and f_10: their two scalars against the separation, the gate of f_4, and where the intruder is
when they are active, from out/analyses/geometry.json (analyses/geometry.py).  One file per panel, in
out/figures/geometry_operators/:

  z_and_s_against_separation.pdf   the median of z (solid) and s (dashed) of the three operators against the separation (band: 25-75%
                                   for f_4); dashed line, the separation where P(c_4 != 0) = 0.5; in the key, the range of each z
                                   median over its mean and r(s, separation)
  gate_by_bearing_octant.pdf       P(c_4 != 0) against the separation, one line per bearing octant of the intruder; the share of the
                                   variance of P left to the bearing, and the separation where P(c_4 != 0) = 0.5
  intruder_position_f4.pdf         the intruder's position in the resident's frame (resident at the origin, facing up) on frames with
                                   c_4 != 0; dashed circle, the centroid distance where P(c_4 != 0) = 0.5, and the share of the active
                                   frames inside it
  intruder_position_f11_f10.pdf    the same on frames with c_11 or c_10 != 0 in the eight sign groups (stars, group means; lines, the
                                   bearing axes u_11 and u_10); the share of each group, and the share of frames on the side (one
                                   operator active) or in the quadrant (both active) that the signs select

The draw_* functions draw the data of a panel on an axes and are shared with the print layout of the paper's figure (kept by the
authors, not in the release); everything else here is the plain layout of this release.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from dlds_release.data import paths
from dlds_release.plotting import labels as lb, panels as pn, skeleton as sk, style

OPC = style.OPERATOR_COLOUR
GREY = "#4a4f55"
S_DASH = (0, (3, 1.5))  # the dash of s
OCTANT_COLOURS = [plt.get_cmap("twilight")(o / 8) for o in range(8)]
# the colours of the published compass panel (fig_c11_with_f7f10.py --both4top): the four one-operator lobes, then the four
# co-active sign pairs drawn on top, a little more opaque
COMPASS = {"f11+": ("#8e4585", 0.11), "f11-": ("#2e7d8f", 0.15), "f10+": ("#e08a2b", 0.10), "f10-": ("#c0392b", 0.10),
           "f11+f10+": ("#2ca02c", 0.12), "f11+f10-": ("#1f5fbf", 0.12), "f11-f10+": ("#d6278a", 0.20), "f11-f10-": ("#d4a000", 0.16)}
AXIS_COLOUR = {11: "#5b2c6f", 10: "#8a4b12"}

page = sk.points_to_page  # (n, 2) points (forward, left) -> page (x, y)


# ---- the data of each panel ----------------------------------------------------------------------------------------------------
def nan_rows(rows):
    """a json table with None for empty cells, as floats with nan"""
    return np.array([[np.nan if v is None else v for v in r] for r in rows])


def draw_z_and_s(ax, G):
    """the median of z (solid) and s (dashed) of f_4, f_11, f_10 in the separation bins, the 25-75% band for f_4, and the
    separation where P(c_4 != 0) = 0.5 (grey dashed); returns the bin edges"""
    ze = np.asarray(G["settings"]["scalar_edges"])
    xc = (ze[:-1] + ze[1:]) / 2
    for key, m in (("f_4", 4), ("f_11", 11), ("f_10", 10)):
        e = G["results"]["scalars"][key]
        for name, ls in (("z", "-"), ("s", S_DASH)):
            q = nan_rows(e[name])
            if m == 4:
                ax.fill_between(xc, q[:, 0], q[:, 2], color=OPC[m], alpha=0.15, lw=0)
            ax.plot(xc, q[:, 1], color=OPC[m], lw=1.0, ls=ls)
    ax.axvline(G["results"]["gate"]["half_separation"], color=GREY, lw=0.5, ls=(0, (2, 2)), zorder=0)
    return ze


def z_and_s_handles():
    """legend handles of draw_z_and_s: the three operators, then z (solid) and s (dashed)"""
    return [Line2D([], [], color=OPC[m], lw=1.0) for m in (4, 11, 10)] + [Line2D([], [], color="black", lw=1.0),
                                                                           Line2D([], [], color="black", lw=1.0, ls=S_DASH)]


def draw_gate_by_octant(ax, G):
    """P(c_4 != 0) in the separation bins, one line per bearing octant (labelled with the octant's name); returns the bin edges"""
    ge = np.asarray(G["settings"]["gate_edges"])
    xg = (ge[:-1] + ge[1:]) / 2
    p = nan_rows(G["results"]["gate"]["p"])
    for o in range(8):
        ax.plot(xg, p[:, o], color=OCTANT_COLOURS[o], lw=0.9, label=G["settings"]["octants"][o])
    return ge


def draw_polar_frame(ax, lim=800):
    """the resident's frame: rings at 200, 400 and 600 px, the two axes, the resident at the origin facing up (arrow); square
    limits +-lim"""
    for r in (200, 400, 600):
        ax.add_patch(plt.Circle((0, 0), r, fill=False, ec="#d8d8d8", lw=0.4, zorder=0))
    ax.axhline(0, color="#e6e6e6", lw=0.4, zorder=0)
    ax.axvline(0, color="#e6e6e6", lw=0.4, zorder=0)
    ax.annotate("", xy=(0, 110), xytext=(0, -40), arrowprops=dict(arrowstyle="-|>", color="black", lw=0.8, mutation_scale=6), zorder=12)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")


def draw_f4_positions(ax, G, dot=0.5, alpha=0.08):
    """the intruder's position on (a sample of) the frames with c_4 != 0 (dots of size `dot`), the polar frame and the radius where
    P(c_4 != 0) = 0.5 (black dashed circle); returns the radius"""
    pts = page(G["display"]["f4_points"])
    ax.scatter(pts[:, 0], pts[:, 1], s=dot, color=OPC[4], alpha=alpha, linewidths=0, rasterized=True, zorder=2)
    draw_polar_frame(ax)
    r = G["results"]["gate"]["radius"]
    t = np.linspace(0, 2 * np.pi, 400)
    ax.plot(r * np.cos(t), r * np.sin(t), color="black", lw=0.7, ls=(0, (3, 2)), zorder=9)
    return r


def draw_compass(ax, G, dot=0.5, alpha_gain=1.0, star=28):
    """the intruder's position on (a sample of) the frames of each sign group of c_11 and c_10 (the four one-operator groups first,
    so the co-active groups lie on top; dots of size `dot`, each group's alpha x alpha_gain), the group means (stars of size `star`),
    the polar frame and the bearing axes u_11 (thicker) and u_10; returns {m: the end of the drawn axis u_m}"""
    cp, points = G["results"]["compass"], G["display"]["compass_points"]
    for z, grp in enumerate(cp["groups"]):
        p_ = page(points[grp["name"]])
        colour, alpha = COMPASS[grp["name"]]
        ax.scatter(p_[:, 0], p_[:, 1], s=dot, color=colour, alpha=alpha * alpha_gain, linewidths=0, rasterized=True, zorder=2 + z * 0.1)
    for grp in cp["groups"]:
        mx, my = page([grp["mean"]])[0]
        ax.scatter(mx, my, marker="*", s=star, color=COMPASS[grp["name"]][0], edgecolors="white", linewidths=0.4, zorder=10)
    draw_polar_frame(ax)
    ends = {}
    for m in (11, 10):
        a = page([cp["axes"][str(m)]["px"]])[0] * 760
        ax.plot([-a[0], a[0]], [-a[1], a[1]], color=AXIS_COLOUR[m], lw=0.9 if m == 11 else 0.6, ls="-", zorder=8)
        ends[m] = a
    return ends


def compass_label(name):
    """the name of a sign group: 'f_11+ alone', 'f_11+ f_10-'"""
    if len(name) == 4:
        return f"{lb.phase(int(name[1:3]), name[3])} alone"
    return lb.phase(11, name[3]) + lb.phase(10, name[7])


# ---- the release panels --------------------------------------------------------------------------------------------------------
def polar_axes(ax):
    ax.set_xticks([-600, 0, 600])
    ax.set_yticks([-600, 0, 600])
    ax.set_xlabel("right of the resident (px)")
    ax.set_ylabel("ahead of the resident (px)")


def main():
    G = paths.read_result("geometry")
    R = G["results"]
    gate, comp = R["gate"], R["compass"]
    out = paths.out_dir("figures", "geometry_operators")

    fig, ax = plt.subplots(figsize=(6.5, 4))
    ze = draw_z_and_s(ax, G)
    ax.set_xlim(ze[0], ze[-1])
    ax.set_ylim(0, 2.6)
    ax.set_xlabel("separation (px)")
    ax.set_ylabel("median $z$, $s$")
    sc, of = R["scalars"], r"s,\,{\rm separation}"
    names = [f"{lb.op(m)}: $z$ range {sc[k]['z_range_over_mean']:.0%} of its mean, {lb.r(sc[k]['r_s_separation'], of=of)}"
             for k, m in (("f_4", 4), ("f_11", 11), ("f_10", 10))]
    ax.legend(z_and_s_handles(), names + ["$z$", "$s$"], loc="upper left", frameon=False, fontsize=8)
    ax.text(gate["half_separation"] + 8, 0.1, f"$P(c_4\\neq0)$ = 0.5\nat {gate['half_separation']:.0f} px", fontsize=8, va="bottom")
    ax.set_title("$z$ (solid) and $s$ (dashed) against the separation; band, 25–75% for " + lb.op(4))
    pn.despine(ax)
    style.save_panel(fig, out / "z_and_s_against_separation.pdf")

    fig, ax = plt.subplots(figsize=(6.5, 4))
    ge = draw_gate_by_octant(ax, G)
    ax.set_xlim(ge[0], ge[-1])
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("separation (px)")
    ax.set_ylabel("$P(c_4\\neq0)$")
    ax.legend(title="bearing of the intruder", loc="lower right", frameon=False, fontsize=8)
    ax.text(0.98, 0.76, f"bearing: {gate['bearing_share']:.1%} of the variance of $P$\n"
                        f"$P(c_4\\neq0)$ = 0.5 at {gate['half_separation']:.0f} px\n(all bearings)", transform=ax.transAxes, ha="right",
            va="top")
    ax.set_title("$P(c_4\\neq0)$ against the separation, one line per bearing octant")
    pn.despine(ax)
    style.save_panel(fig, out / "gate_by_bearing_octant.pdf")

    fig, ax = plt.subplots(figsize=(5, 5))
    r = draw_f4_positions(ax, G, dot=2.0, alpha=0.15)
    polar_axes(ax)
    ax.text(r * 0.72, -r * 0.72 - 30, f"{r:.0f} px", ha="left", va="top", zorder=11,
            bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.8))
    ax.text(0.02, 0.98, f"dashed circle: $P(c_4\\neq0)$ = 0.5 at {r:.0f} px\ncentroid distance; {gate['inside_radius']:.0%} of the "
                        "active frames inside", transform=ax.transAxes, va="top", fontsize=8)
    ax.set_title("intruder position on frames with $c_4\\neq0$")
    style.save_panel(fig, out / "intruder_position_f4.pdf")

    fig, ax = plt.subplots(figsize=(5, 5))
    ends = draw_compass(ax, G, dot=2.0, alpha_gain=1.5, star=90)
    polar_axes(ax)
    for m, a in ends.items():
        ax.text(a[0] * 1.02, a[1] * 1.02, lb.vec("u", m), ha="left" if a[0] > 0 else "right", va="bottom" if a[1] > 0 else "top", zorder=11)
    handles = [Line2D([], [], marker="o", ls="", ms=5, color=COMPASS[g["name"]][0]) for g in comp["groups"]]
    ax.legend(handles, [f"{compass_label(g['name'])}: {g['share']:.0%}" for g in comp["groups"]], title="sign group: share of frames",
              loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False, fontsize=8)
    side = comp["alone_side"]
    ax.text(1.04, 0.02, f"one active, intruder on the side\nits sign selects: {lb.op(11)} {side['11']:.1%}, {lb.op(10)} {side['10']:.1%}\n"
                        f"both active, in the quadrant\nthe signs select: {comp['both_quadrant']:.1%}", transform=ax.transAxes,
            va="bottom", fontsize=8)
    ax.set_title("intruder position on frames with $c_{11}$ or $c_{10}\\neq0$")
    style.save_panel(fig, out / "intruder_position_f11_f10.pdf")


if __name__ == "__main__":
    main()
