"""Fig 5 (Interpreting the four dyadic operators), as pieces at their printed size:

  F5a.pdf    130.7 x 32 mm   a: left, the median of z (solid) and s (dashed) of f_4, f_11, f_10 against the separation (band: 25-75% of
                             f_4), dashed line where P(c_4 != 0) = 0.5; right, P(c_4 != 0) against the separation, one line per bearing
                             octant of the intruder
  F5b.pdf    130.7 x 42 mm   b: the intruder's position in the resident's frame on frames with c_4 != 0 (left; dashed circle where
                             P(c_4 != 0) = 0.5) and with c_11 or c_10 != 0 in eight groups by sign (right; stars, group means; lines, the
                             bearing axes u_11 and u_10)
  F5cd.pdf   130.7 x 36 mm   c, d: the SELF and DIRC rows of f_9 and f_15 for c > 0 (c) and c < 0 (d): mean pose (blue) over the mean pose
                             (grey, dashed), measured deviation (red) and predicted direction (green) at the same length, arrows x1.25; the
                             predicted intruder bearing +-u'_k (grey arrow) and the measured one (orange star); |cos| and Delta
  F5cd_key.pdf 106 x 4 mm    the key of the bearing marks of c, d (grey arrow, star, Delta) on a transparent page, placed by hand
  F5ef.pdf  130.7 x 64 mm   e: f_9+ and f_15+ on the near frames, the heading group drawn (f_9+ same heading, f_15+ the group with the
                             largest attack enrichment): the resident (blue) with its deviation from the mean shape (red, x1.25), the
                             intruder's mean shape (orange) and its centre on each frame (dots); below, P(attack) against the separation
                             over all frames and on the frames of f_15+, f_9+, f_6+, f_3+, f_2+; f: f_9- and f_15- on the near
                             frames, the resident's mean shape and the intruder's mean shape in each of the four heading groups (dashed)

Reads out/statistics/F5/{geometry_operators,social_operators}.json.  Writes out/figures/F5/.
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
# e bottom, the colours of the published panel (make_fig6_f15_attack_vs_distance.py)
PHASE_COLOUR = {15: "#d62728", 9: "#2ca02c", 6: "#1f77b4", 3: "#9467bd", 2: "#8c564b"}
GROUP_COLOURS = ["#e67e22", "#8e44ad", "#8c564b", "#d6589f"]  # heading groups: same heading, faces left, opposite, faces right
STAR = "#e67e22"
# c, d and their key: the predicted intruder bearing (dashed grey arrow) and the measured one (star)
BEARING_ARROW = dict(arrowstyle="-|>", color="#8a9096", lw=0.8, ls=(0, (2, 1.2)), mutation_scale=6)
BEARING_STAR = dict(marker="*", s=30, color=STAR, edgecolors="black", linewidths=0.3)
MIN_BIN = 50  # e bottom: a bin is drawn with at least this many frames
# one column grid for the figure (user 2026-10-27: a and b left / right plots one above the other, the right column on panel f):
# left plots start at LEFT, right plots and panel f at RIGHT; the plots of a and b are PLOT wide; c, d cells sit over the e, f cells
LEFT, RIGHT, PLOT = 10.0, 61.0, 33.0
CELL_CENTRES = (14.5, 42.5, 77.5, 112.5)  # e cells (x 1, 29; 27 wide) and f cells (x 61, 96; 33 wide)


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


# ---- c, d ------------------------------------------------------------------------------------------------------------------------
def piece_cd(s, path, W=style.TEXTWIDTH_MM, H=36.0):
    fig = style.figure(W, H)
    K = np.asarray(s["self_px"])
    order = ["f_9+", "f_15+", "f_9-", "f_15-"]
    cells = [dict(s["readouts"][k]) for k in order]
    mean_xy = pn.readout_cells(cells, K, s["xbar"])
    hx, y_bot, y_top = pn.readout_box(cells, mean_xy)
    r_star = max(hx, y_top, -y_bot) + 6.0  # the bearing marks sit just outside every skeleton
    half = r_star + 30.0
    S = H - 10.5
    for j, c in enumerate(cells):
        x = CELL_CENTRES[j] - S / 2
        if j in (0, 2):
            pn.letter(fig, W, H, 0.5 if j == 0 else RIGHT - 1.5, H - 0.3, "c" if j == 0 else "d")
        pn.heading(fig, W, H, x + S / 2, H - 0.4, lb.phase(c["op"], c["sign"]))
        ax = pn.axes_mm(fig, W, H, x, 7.0, S, S)
        pn.draw_readout(ax, c, mean_xy, (half, -half, half))
        a = np.radians(c["dirc_pred_deg"])
        v = np.array([-np.sin(a), np.cos(a)])
        ax.annotate("", xy=v * (r_star + 2), xytext=v * (r_star * 0.62), zorder=6, arrowprops=BEARING_ARROW)
        ax.text(*(v * (r_star + 18 + 18 * abs(v[0]))), lb.vec_prime(c["op"], c["sign"]), fontsize=style.MIN_PT, ha="center", va="center",
                zorder=7)  # farther out where the label lies across the ray
        a = np.radians(c["dirc_emp_deg"])
        ax.scatter(*(np.array([-np.sin(a), np.cos(a)]) * r_star), zorder=9, **BEARING_STAR)
        pn.text(fig, W, H, x + S / 2, 6.6, f"{lb.cos(c['cos'])}\n{lb.delta(c['dirc_delta_deg'])}", ha="center", va="top", linespacing=1.1)
    style.save(fig, path, W, H)


def piece_cd_key(path, W=106.0, H=4.0):
    """one row on a transparent page: the predicted bearing arrow, the measured bearing star and Delta, as drawn in c, d"""
    fig = style.figure(W, H)
    fig.patch.set_alpha(0)
    ax = pn.axes_mm(fig, W, H, 0, 0, W, H)  # data units are mm
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    r = fig.canvas.get_renderer()
    y, x = 2.05, 0.3
    for mark, label in (("arrow", f"predicted intruder bearing (±{lb.vec_prime('k')})"), ("star", "measured intruder bearing"),
                        (None, "$\\Delta$, prediction error")):
        if mark == "arrow":
            ax.annotate("", xy=(x + 4.0, y), xytext=(x, y), arrowprops=dict(BEARING_ARROW, shrinkA=0, shrinkB=0))
            x += 4.8
        elif mark == "star":
            ax.scatter(x + 1.2, y, **BEARING_STAR)
            x += 2.8
        # every label goes through mathtext (a trailing thin space for the plain one): the pdf backend rounds the mathtext descent to
        # whole points, so plain and mathtext labels at one y can be up to 0.24 mm apart; all-mathtext labels share the baseline
        t = ax.text(x, y, label if "$" in label else label + r"$\,$", fontsize=style.MIN_PT, color="black", ha="left",
                    va="center_baseline")
        x += t.get_window_extent(r).width / fig.dpi * 25.4 + 3.5
    style.save(fig, path, W, H)


# ---- e, f ------------------------------------------------------------------------------------------------------------------------
def piece_ef(s, path, W=style.TEXTWIDTH_MM, H=64.0):
    fig = style.figure(W, H)
    near = s["near"]
    cells = [(near["f_9+"], near["f_9+"]["drawn"]), (near["f_15+"], near["f_15+"]["drawn"])]
    def bounds(shapes, pad):
        pts = np.vstack(shapes)
        return (pts[:, 0].min() - pad, pts[:, 0].max() + pad, pts[:, 1].min() - pad, pts[:, 1].max() + pad)

    lim = bounds([np.vstack([page(e["groups"][gi]["resident"]), page(e["groups"][gi]["intruder"]),
                             page(e["groups"][gi]["resident"]) + sk.ARROW_GAIN * page(e["groups"][gi]["deviation"])]) for e, gi in cells], 18.0)
    lim_f = {k: bounds([page(near[k]["resident_phase"])] + [page(g["intruder"]) for g in near[k]["groups"]], 30.0) for k in ("f_9-", "f_15-")}
    k_f = min(min(33.0 / (b[1] - b[0]), (H - 19.0) / (b[3] - b[2])) for b in lim_f.values())  # one scale (mm per px) for both cells
    mean_shape = None
    # e: the two positive phases
    pn.letter(fig, W, H, 0.5, H - 0.3, "e")
    for j, (e, gi) in enumerate(cells):
        g = e["groups"][gi]
        x = 1.0 + j * 28.0
        ax = pn.axes_mm(fig, W, H, x, 30.0, 27.0, 26.0)
        pn.two_animal_cell(ax, page(g["resident"]), [(page(g["intruder"]), sk.INTRUDER, False)], lim, dots=page(g["dots"]),
                           deviation=page(g["deviation"]), mean_shape=mean_shape)
        label = "mount" if e["drawn_label"] == 2 else "attack"
        pn.heading(fig, W, H, x + 13.5, H - 0.4, f"{lb.phase(e['op'], '+')}, {g['name']}")
        pn.text(fig, W, H, x + 13.5, 29.6, f"{lb.share(g['share'], 'of near frames')}\n{label} {lb.fold(e['drawn_fold'])}", ha="center",
                va="top", linespacing=1.1)
    # e bottom: attack against the separation
    ad = s["attack_distance"]
    ed = np.asarray(ad["edges"])
    xc = (ed[:-1] + ed[1:]) / 2
    ax = pn.axes_mm(fig, W, H, LEFT, 6.5, 43.0, 14.0)
    def curve(cur):
        """P and s.e. per bin, bins with fewer than MIN_BIN frames left out"""
        n = np.asarray(cur["n"])
        p = np.array([np.nan if v is None or k < MIN_BIN else v for v, k in zip(cur["p"], n)])
        se = np.array([np.nan if v is None or k < MIN_BIN else v for v, k in zip(cur["se"], n)])
        return p, se

    for m in ("9", "6", "3", "2"):
        ax.plot(xc, curve(ad["phases"][m])[0], color=PHASE_COLOUR[int(m)], lw=0.7, zorder=2)
    for cur, colour, lw in ((ad["all"], "#444444", 0.9), (ad["phases"]["15"], PHASE_COLOUR[15], 1.0)):
        p, se = curve(cur)
        ax.fill_between(xc, p - se, p + se, color=colour, alpha=0.2, lw=0, zorder=3)
        ax.plot(xc, p, color=colour, lw=lw, zorder=4)
    ax.set_xlim(0, 700)
    ax.set_ylim(0, None)
    ax.set_xticks([0, 200, 400, 600])
    ax.set_xlabel("separation (px)", labelpad=1)
    ax.set_ylabel("$P$(attack)", labelpad=1)
    pn.tidy(ax)
    ax.legend([Line2D([], [], color="#444444", lw=0.9)] + [Line2D([], [], color=PHASE_COLOUR[m], lw=1.0) for m in (15, 9, 6, 3, 2)],
              ["all frames"] + [lb.phase(m, "+") for m in (15, 9, 6, 3, 2)], loc="upper right", ncol=2, frameon=False, handlelength=1.2,
              handletextpad=0.3, columnspacing=0.8, borderaxespad=0, labelspacing=0.15)
    # f: the two negative phases, the four heading groups' intruders
    pn.letter(fig, W, H, RIGHT - 1.5, H - 0.3, "f")
    for j, key in enumerate(("f_9-", "f_15-")):
        e = near[key]
        x = RIGHT + j * 35.0
        lf = lim_f[key]
        dx, dy = lf[1] - lf[0], lf[3] - lf[2]  # the cell has the aspect of its data, so nothing is clipped or moved
        ax = pn.axes_mm(fig, W, H, x + (33.0 - dx * k_f) / 2, 14.0 + (H - 19.0 - dy * k_f) / 2, dx * k_f, dy * k_f)
        pn.heading(fig, W, H, x + 16.5, H - 0.4, f"{lb.phase(e['op'], '-')}, near frames")
        intr = [(page(g["intruder"]), GROUP_COLOURS[i], True) for i, g in enumerate(e["groups"])]
        pn.two_animal_cell(ax, page(e["resident_phase"]), intr, lf)
        # each share beside its intruder's nose, at the candidate farthest from every skeleton and every label placed so far
        res = page(e["resident_phase"])
        shapes = [page(g["intruder"]) for g in e["groups"]]
        placed = []
        for i, g in enumerate(e["groups"]):
            nose = shapes[i][0]
            others = np.vstack([res] + [sh for k, sh in enumerate(shapes) if k != i] + [shapes[i][1:]] + ([np.array(placed)] if placed else []))
            cands = [nose + r * np.array([np.cos(t), np.sin(t)]) for r in (18.0, 26.0) for t in np.linspace(0, 2 * np.pi, 16, endpoint=False)]
            inside = [q for q in cands if lf[0] + 12 < q[0] < lf[1] - 12 and lf[2] + 6 < q[1] < lf[3] - 6] or cands
            q = max(inside, key=lambda q: np.min(np.linalg.norm(others - q, axis=1)))
            placed.append(q)
            ax.text(q[0], q[1], f"{g['share']:.0%}", fontsize=style.MIN_PT, ha="center", va="center", zorder=12)
    y = 10.5
    for i, name in enumerate(("same heading", "faces left", "opposite", "faces right")):
        x0 = 62.0 + (i % 2) * 34.0
        yy = y - (i // 2) * 3.6
        fig.add_artist(Line2D([x0 / W, (x0 + 4) / W], [yy / H, yy / H], color=GROUP_COLOURS[i], lw=1.0, ls=(0, (3, 1.5)),
                              transform=fig.transFigure))
        pn.text(fig, W, H, x0 + 5.0, yy, f"intruder {name}" if i == 0 else name)
    style.save(fig, path, W, H)


def main():
    g = paths.read_statistics("F5", "geometry_operators")
    s = paths.read_statistics("F5", "social_operators")
    out = paths.out_dir("figures", "F5")
    piece_a(g, out / "F5a.pdf")
    piece_b(g, out / "F5b.pdf")
    piece_cd(s, out / "F5cd.pdf")
    piece_cd_key(out / "F5cd_key.pdf")
    piece_ef(s, out / "F5ef.pdf")
    pn.preview(out / "F5_preview.pdf", [(32, [(out / "F5a.pdf", 0)]), (42, [(out / "F5b.pdf", 0)]), (36, [(out / "F5cd.pdf", 0)]),
                                        (64, [(out / "F5ef.pdf", 0)])], gap_mm=1.5)


if __name__ == "__main__":
    main()
