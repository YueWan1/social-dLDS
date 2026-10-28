"""Fig 6 (Interpreting the social operators), as pieces at their printed size; one row per operator (user 2026-10-27):

  F6a.pdf      130.7 x 38.5 mm  a: f_9, four cells from left: the SELF and DIRC rows for c > 0 and for c < 0 (mean pose (blue) over the
                                mean pose (grey, dashed), measured deviation (red) and predicted direction (green) at the same length,
                                arrows x1.25; the predicted intruder bearing +-u'_k (grey arrow) and the measured one (orange star); |cos|
                                and Delta); f_9+ on the near frames, its same-heading group (the resident (blue) with its deviation from
                                the mean shape (red, x1.25), the intruder's mean shape (orange) and its centre on each frame (dots));
                                f_9- on the near frames, the resident's mean shape and the intruder's mean shape in each of the four
                                heading groups (dashed)
  F6b.pdf      130.7 x 38.5 mm  b: the same for f_15 (third cell: the f_15+ group with the largest attack enrichment)
  F6c.pdf      130.7 x 24 mm    c: P(attack) against the separation over all frames and on the frames of f_15+, f_9+, f_6+, f_3+, f_2+;
                                right, the key of the heading groups
  F6ab_key.pdf 106 x 4 mm       the key of the bearing marks of a, b (grey arrow, star, Delta) on a transparent page, placed by hand

The cells of one kind share one scale across the two rows.  Panels c-f of the Fig 5 that held all four dyadic operators until
2026-10-27 (its a, b stay Fig 5, F5_geometry_operators.py), regrouped by operator.  Reads out/statistics/F6/social_operators.json.
Writes out/figures/F6/.
"""

import numpy as np
from matplotlib.lines import Line2D

from dlds_release.data import paths
from dlds_release.plotting import labels as lb, panels as pn, skeleton as sk, style

# c, the colours of the published panel (make_fig6_f15_attack_vs_distance.py)
PHASE_COLOUR = {15: "#d62728", 9: "#2ca02c", 6: "#1f77b4", 3: "#9467bd", 2: "#8c564b"}
GROUP_COLOURS = ["#e67e22", "#8e44ad", "#8c564b", "#d6589f"]  # heading groups: same heading, faces left, opposite, faces right
GROUPS = ("same heading", "faces left", "opposite", "faces right")
STAR = "#e67e22"
# a, b and their key: the predicted intruder bearing (dashed grey arrow) and the measured one (star)
BEARING_ARROW = dict(arrowstyle="-|>", color="#8a9096", lw=0.8, ls=(0, (2, 1.2)), mutation_scale=6)
BEARING_STAR = dict(marker="*", s=30, color=STAR, edgecolors="black", linewidths=0.3)
MIN_BIN = 50  # c: a bin is drawn with at least this many frames
LEFT = style.LEFT_MM  # c: the plot starts where the left plots of Fig 5 do
ROW_H = 38.5  # a, b
COLUMNS = (17.0, 49.5, 82.0, 114.5)  # centres of a row's cells: c > 0 read-out, c < 0 read-out, c > 0 near frames, c < 0 near frames
CELL, CELL_Y = 27.0, 8.0  # the read-out and positive-phase cells: square, bottom above the two lines of text under them
GROUP_BOX = (31.0, 34.0, 1.0)  # the room of a negative-phase cell (width, height, bottom; no text under it)


page = sk.points_to_page  # (n, 2) points (forward, left) -> page (x, y)


def bounds(shapes, pad):
    pts = np.vstack(shapes)
    return (pts[:, 0].min() - pad, pts[:, 0].max() + pad, pts[:, 1].min() - pad, pts[:, 1].max() + pad)


def scales(s):
    """what the two rows share: one box for the four read-outs (and the radius of the bearing marks), one frame for the two
    positive-phase cells, one mm-per-px scale for the two negative-phase cells (each with the aspect of its own data)"""
    ro = {k: dict(s["readouts"][k]) for k in ("f_9+", "f_15+", "f_9-", "f_15-")}
    mean_xy = pn.readout_cells(list(ro.values()), np.asarray(s["self_px"]), s["xbar"])
    hx, y_bot, y_top = pn.readout_box(list(ro.values()), mean_xy)
    r_star = max(hx, y_top, -y_bot) + 6.0  # the bearing marks sit just outside every skeleton
    near = s["near"]
    drawn = [near[k]["groups"][near[k]["drawn"]] for k in ("f_9+", "f_15+")]
    lim = bounds([np.vstack([page(g["resident"]), page(g["intruder"]), page(g["resident"]) + sk.ARROW_GAIN * page(g["deviation"])])
                  for g in drawn], 18.0)
    lim_f = {k: bounds([page(near[k]["resident_phase"])] + [page(g["intruder"]) for g in near[k]["groups"]], 30.0) for k in ("f_9-", "f_15-")}
    k_f = min(min(GROUP_BOX[0] / (b[1] - b[0]), GROUP_BOX[1] / (b[3] - b[2])) for b in lim_f.values())
    return dict(readouts=ro, mean_xy=mean_xy, r_star=r_star, half=r_star + 30.0, lim=lim, lim_f=lim_f, k_f=k_f)


# ---- a, b: one row per operator --------------------------------------------------------------------------------------------------
def readout_cell(fig, W, H, c, xc, L):
    r_star, half = L["r_star"], L["half"]
    pn.heading(fig, W, H, xc, H - 0.4, lb.phase(c["op"], c["sign"]))
    ax = pn.axes_mm(fig, W, H, xc - CELL / 2, CELL_Y, CELL, CELL)
    pn.draw_readout(ax, c, L["mean_xy"], (half, -half, half))
    a = np.radians(c["dirc_pred_deg"])
    v = np.array([-np.sin(a), np.cos(a)])
    ax.annotate("", xy=v * (r_star + 2), xytext=v * (r_star * 0.62), zorder=6, arrowprops=BEARING_ARROW)
    ax.text(*(v * (r_star + 18 + 18 * abs(v[0]))), lb.vec_prime(c["op"], c["sign"]), fontsize=style.MIN_PT, ha="center", va="center",
            zorder=7)  # farther out where the label lies across the ray
    a = np.radians(c["dirc_emp_deg"])
    ax.scatter(*(np.array([-np.sin(a), np.cos(a)]) * r_star), zorder=9, **BEARING_STAR)
    pn.text(fig, W, H, xc, CELL_Y - 0.4, f"{lb.cos(c['cos'])}\n{lb.delta(c['dirc_delta_deg'])}", ha="center", va="top", linespacing=1.1)


def positive_cell(fig, W, H, e, xc, L):
    """the drawn heading group of a positive phase on the near frames"""
    g = e["groups"][e["drawn"]]
    ax = pn.axes_mm(fig, W, H, xc - CELL / 2, CELL_Y, CELL, CELL)
    pn.two_animal_cell(ax, page(g["resident"]), [(page(g["intruder"]), sk.INTRUDER, False)], L["lim"], dots=page(g["dots"]),
                       deviation=page(g["deviation"]))
    label = "mount" if e["drawn_label"] == 2 else "attack"
    pn.heading(fig, W, H, xc, H - 0.4, f"{lb.phase(e['op'], '+')}, {g['name']}")
    pn.text(fig, W, H, xc, CELL_Y - 0.4, f"{lb.share(g['share'], 'of near frames')}\n{label} {lb.fold(e['drawn_fold'])}", ha="center",
            va="top", linespacing=1.1)


def negative_cell(fig, W, H, e, key, xc, L):
    """a negative phase on the near frames: the resident's mean shape and the intruder's mean shape in each heading group"""
    lf, k_f = L["lim_f"][key], L["k_f"]
    dx, dy = lf[1] - lf[0], lf[3] - lf[2]  # the cell has the aspect of its data, so nothing is clipped or moved
    _, bh, by = GROUP_BOX
    ax = pn.axes_mm(fig, W, H, xc - dx * k_f / 2, by + (bh - dy * k_f) / 2, dx * k_f, dy * k_f)
    pn.heading(fig, W, H, xc, H - 0.4, f"{lb.phase(e['op'], '-')}, near frames")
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


def piece_row(s, L, m, letter, path, W=style.TEXTWIDTH_MM, H=ROW_H):
    fig = style.figure(W, H)
    pn.letter(fig, W, H, 0.5, H - 0.3, letter)
    readout_cell(fig, W, H, L["readouts"][f"f_{m}+"], COLUMNS[0], L)
    readout_cell(fig, W, H, L["readouts"][f"f_{m}-"], COLUMNS[1], L)
    positive_cell(fig, W, H, s["near"][f"f_{m}+"], COLUMNS[2], L)
    negative_cell(fig, W, H, s["near"][f"f_{m}-"], f"f_{m}-", COLUMNS[3], L)
    style.save(fig, path, W, H)


def piece_ab_key(path, W=106.0, H=4.0):
    """one row on a transparent page: the predicted bearing arrow, the measured bearing star and Delta, as drawn in a, b"""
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


# ---- c ---------------------------------------------------------------------------------------------------------------------------
def piece_c(s, path, W=style.TEXTWIDTH_MM, H=24.0):
    fig = style.figure(W, H)
    pn.letter(fig, W, H, 0.5, H - 0.3, "c")
    pn.heading(fig, W, H, LEFT + 43.0 / 2, H - 0.4, "$P$(attack) against the separation")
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
    # the key of the heading groups (the dashed intruders of the fourth cells)
    pn.heading(fig, W, H, 96.0, H - 0.4, "intruder heading relative to the resident")
    for i, name in enumerate(GROUPS):
        x0 = 66.0 + (i % 2) * 34.0
        yy = 17.5 - (i // 2) * 3.6
        fig.add_artist(Line2D([x0 / W, (x0 + 4) / W], [yy / H, yy / H], color=GROUP_COLOURS[i], lw=1.0, ls=(0, (3, 1.5)),
                              transform=fig.transFigure))
        pn.text(fig, W, H, x0 + 5.0, yy, name)
    style.save(fig, path, W, H)


def main():
    s = paths.read_statistics("F6", "social_operators")
    out = paths.out_dir("figures", "F6")
    L = scales(s)
    piece_row(s, L, 9, "a", out / "F6a.pdf")
    piece_row(s, L, 15, "b", out / "F6b.pdf")
    piece_c(s, out / "F6c.pdf")
    piece_ab_key(out / "F6ab_key.pdf")
    pn.preview(out / "F6_preview.pdf", [(ROW_H, [(out / "F6a.pdf", 0)]), (ROW_H, [(out / "F6b.pdf", 0)]), (24, [(out / "F6c.pdf", 0)])],
               gap_mm=1.5)


if __name__ == "__main__":
    main()
