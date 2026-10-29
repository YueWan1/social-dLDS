"""The social operators f_9 and f_15, from out/analyses/action_prediction.json (the resident's action, the SELF row) and
out/analyses/social.json (the intruder's bearing, the near frames (c_4 = 0) by relative heading, attack against the distance).  One
file per panel, in out/figures/social_operators/; per operator k (9, 15):

  f<k>_action_and_bearing.pdf    the two phases f_k+ and f_k-: the phase's mean pose (blue) over the mean pose of all frames (grey,
                                 dashed), the measured deviation d_emp (red) and the predicted direction d_pred at the same length (green),
                                 arrows x skeleton.ARROW_GAIN; the intruder bearing the DIRC row predicts, +-u'_k (grey arrow), and the
                                 measured mean bearing (star); |cos(d_pred, d_emp)|, the bearing error Delta and the share of frames with
                                 the intruder on the predicted side
  f<k>_plus_near_frames.pdf      f_k+ on the near frames, in its tested heading group (f_9+: same heading, tested for mount; f_15+: the
                                 group most enriched in attack): the resident's mean shape with its deviation from the mean shape of all
                                 frames (red arrows), the intruder's mean shape and its centre on each frame (dots); the group's share
                                 of the phase's near frames, the enrichment with its circular-shift null and p
  f<k>_minus_near_frames.pdf     f_k- on the near frames: the resident's mean shape and the intruder's mean shape in each of the four
                                 heading groups (dashed), with each group's share of the phase's near frames

and attack_against_distance.pdf: P(attack) against the centroid distance over all present transitions and on the frames of f_15+,
f_9+, f_6+, f_3+ and f_2+ (bands, +-1 s.e. for all frames and f_15+; bins with fewer than MIN_BIN frames left out), with the range of
P(attack | f_15+) / P(attack) at 50-200 px and the share of attack frames below 200 px.

The cells of one kind share one scale across the two operators.  The draw_* functions draw the data of a panel on an axes and are
shared with the print layout of the paper's figure (kept by the authors, not in the release); everything else here is the plain
layout of this release.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from dlds_release.data import dyadic as dy, paths
from dlds_release.plotting import labels as lb, panels as pn, skeleton as sk, style

# the attack-distance plot, the colours of the published panel (make_fig6_f15_attack_vs_distance.py)
PHASE_COLOUR = {15: "#d62728", 9: "#2ca02c", 6: "#1f77b4", 3: "#9467bd", 2: "#8c564b"}
ALL_FRAMES = "#444444"
GROUP_COLOURS = ["#e67e22", "#8e44ad", "#8c564b", "#d6589f"]  # heading groups: same heading, faces left, opposite, faces right
GROUPS = ("same heading", "faces left", "opposite", "faces right")
STAR = "#e67e22"
# the predicted intruder bearing (dashed grey arrow) and the measured one (star)
BEARING_ARROW = dict(arrowstyle="-|>", color="#8a9096", lw=0.8, ls=(0, (2, 1.2)), mutation_scale=6)
BEARING_STAR = dict(marker="*", s=30, color=STAR, edgecolors="black", linewidths=0.3)
MIN_BIN = 50  # attack against distance: a bin is drawn with at least this many frames

page = sk.points_to_page  # (n, 2) points (forward, left) -> page (x, y)


# ---- what the cells share -------------------------------------------------------------------------------------------------------
def view(A, S):
    """the two analyses as the cells draw them: the SELF-row prediction of each phase (action_prediction) with its DIRC bearing
    (social), and the near frames by heading with their display dots and the tested group"""
    AP, R, dots = A["results"]["operators"], S["results"], S["display"]["dots"]
    predictions = {k: dict(AP[k[:-1]]["phases"][k[-1]], **R["bearing"][k], op=int(k[2:-1]), sign=1 if k[-1] == "+" else -1)
                   for k in ("f_9+", "f_9-", "f_15+", "f_15-")}
    near = {}
    for k, h in R["headings"].items():
        near[k] = dict(h, groups=[dict(g, dots=dots[k][i]) if k in dots else dict(g) for i, g in enumerate(h["groups"])])
        if "drawn" in h:
            t = S["tests"]["headings"][k]
            near[k].update(drawn_fold=t["obs"], drawn_p=t["p"], drawn_null_mean=t["null_mean"])
    return dict(predictions=predictions, near=near, attack_distance=R["attack_distance"], self_px=A["display"]["self_px"],
                xbar=A["display"]["xbar"])


def bounds(shapes, pad):
    pts = np.vstack(shapes)
    return (pts[:, 0].min() - pad, pts[:, 0].max() + pad, pts[:, 1].min() - pad, pts[:, 1].max() + pad)


def scales(s):
    """what the two operators share (px): one box for the four predictions (and the radius of the bearing marks), one frame for the
    two positive-phase cells, and the frame of each negative-phase cell"""
    cells = {k: dict(s["predictions"][k]) for k in ("f_9+", "f_15+", "f_9-", "f_15-")}
    mean_xy = pn.prediction_cells(list(cells.values()), np.asarray(s["self_px"]), s["xbar"])
    hx, y_bot, y_top = pn.prediction_box(list(cells.values()), mean_xy)
    r_star = max(hx, y_top, -y_bot) + 6.0  # the bearing marks sit just outside every skeleton
    near = s["near"]
    drawn = [near[k]["groups"][near[k]["drawn"]] for k in ("f_9+", "f_15+")]
    lim = bounds([np.vstack([page(g["resident"]), page(g["intruder"]), page(g["resident"]) + sk.ARROW_GAIN * page(g["deviation"])])
                  for g in drawn], 18.0)
    lim_f = {k: bounds([page(near[k]["resident_phase"])] + [page(g["intruder"]) for g in near[k]["groups"]], 30.0) for k in ("f_9-", "f_15-")}
    return dict(predictions=cells, mean_xy=mean_xy, r_star=r_star, half=r_star + 30.0, lim=lim, lim_f=lim_f)


# ---- the data of each panel ----------------------------------------------------------------------------------------------------
def unit(deg):
    """a bearing (degrees, 0 = ahead, positive to the resident's left) as a unit vector on the page"""
    a = np.radians(deg)
    return np.array([-np.sin(a), np.cos(a)])


def draw_prediction_cell(ax, c, L):
    """one phase: the SELF-row prediction (panels.draw_prediction), the predicted intruder bearing (grey dashed arrow) and the
    measured one (star) on a circle just outside the skeletons; returns where the label of the predicted bearing goes"""
    r_star, half = L["r_star"], L["half"]
    pn.draw_prediction(ax, c, L["mean_xy"], (half, -half, half))
    v = unit(c["dirc_pred_deg"])
    ax.annotate("", xy=v * (r_star + 2), xytext=v * (r_star * 0.62), zorder=6, arrowprops=BEARING_ARROW)
    ax.scatter(*(unit(c["dirc_emp_deg"]) * r_star), zorder=9, **BEARING_STAR)
    return v * (r_star + 18 + 18 * abs(v[0]))  # farther out where the label lies across the ray


def draw_positive_cell(ax, e, L):
    """the drawn heading group of a positive phase on the near frames (panels.two_animal_cell: the intruder's centre on each frame,
    its mean shape, the resident's mean shape and its deviation); returns the group"""
    g = e["groups"][e["drawn"]]
    pn.two_animal_cell(ax, page(g["resident"]), [(page(g["intruder"]), sk.INTRUDER, False)], L["lim"], dots=page(g["dots"]),
                       deviation=page(g["deviation"]))
    return g


def draw_negative_cell(ax, e, key, L):
    """a negative phase on the near frames: the resident's mean shape and the intruder's mean shape in each heading group (dashed,
    GROUP_COLOURS)"""
    intr = [(page(g["intruder"]), GROUP_COLOURS[i], True) for i, g in enumerate(e["groups"])]
    pn.two_animal_cell(ax, page(e["resident_phase"]), intr, L["lim_f"][key])


def share_positions(e, lf):
    """where each group's share is written: beside its intruder's nose, at the candidate farthest from every skeleton and every
    label placed so far (data units of the negative cell, frame lf)"""
    res = page(e["resident_phase"])
    shapes = [page(g["intruder"]) for g in e["groups"]]
    placed = []
    for i, g in enumerate(e["groups"]):
        nose = shapes[i][0]
        others = np.vstack([res] + [sh for k, sh in enumerate(shapes) if k != i] + [shapes[i][1:]] + ([np.array(placed)] if placed else []))
        cands = [nose + r * np.array([np.cos(t), np.sin(t)]) for r in (18.0, 26.0) for t in np.linspace(0, 2 * np.pi, 16, endpoint=False)]
        inside = [q for q in cands if lf[0] + 12 < q[0] < lf[1] - 12 and lf[2] + 6 < q[1] < lf[3] - 6] or cands
        placed.append(max(inside, key=lambda q: np.min(np.linalg.norm(others - q, axis=1))))
    return placed


def attack_curve(cur):
    """P and s.e. per bin, bins with fewer than MIN_BIN frames left out"""
    n = np.asarray(cur["n"])
    p = np.array([np.nan if v is None or k < MIN_BIN else v for v, k in zip(cur["p"], n)])
    se = np.array([np.nan if v is None or k < MIN_BIN else v for v, k in zip(cur["se"], n)])
    return p, se


def draw_attack_distance(ax, ad):
    """P(attack) per distance bin on the frames of f_9+, f_6+, f_3+, f_2+ (thin), then over all frames (grey) and on f_15+ (red),
    each of these two with a +-1 s.e. band"""
    ed = np.asarray(ad["edges"])
    xc = (ed[:-1] + ed[1:]) / 2
    for m in ("9", "6", "3", "2"):
        ax.plot(xc, attack_curve(ad["phases"][m])[0], color=PHASE_COLOUR[int(m)], lw=0.7, zorder=2)
    for cur, colour, lw in ((ad["all"], ALL_FRAMES, 0.9), (ad["phases"]["15"], PHASE_COLOUR[15], 1.0)):
        p, se = attack_curve(cur)
        ax.fill_between(xc, p - se, p + se, color=colour, alpha=0.2, lw=0, zorder=3)
        ax.plot(xc, p, color=colour, lw=lw, zorder=4)


def attack_handles():
    """legend handles of draw_attack_distance: all frames, then f_15+, f_9+, f_6+, f_3+, f_2+"""
    return [Line2D([], [], color=ALL_FRAMES, lw=0.9)] + [Line2D([], [], color=PHASE_COLOUR[m], lw=1.0) for m in (15, 9, 6, 3, 2)]


# ---- the release panels --------------------------------------------------------------------------------------------------------
def cell_axes(ax):
    """a cell keeps the frame its draw function sets: the box, not the data limits, takes the equal aspect"""
    ax.set_aspect("equal", adjustable="box")


def arrow_mark(colour, dashed=False):
    """a legend mark for an arrow: a line with a head"""
    return Line2D([], [], color=colour, lw=1.0, ls=(0, (2, 1.2)) if dashed else "-", marker=">", ms=4, mec=colour)


def prediction_key():
    """legend of a prediction cell"""
    marks = [Line2D([], [], color=sk.RESIDENT, lw=1.1, marker="o", ms=3), Line2D([], [], color=sk.MEAN_POSE, lw=0.6, ls=(0, (3, 2))),
             arrow_mark(sk.EMPIRICAL), arrow_mark(sk.PREDICTED), arrow_mark(BEARING_ARROW["color"], dashed=True),
             Line2D([], [], marker="*", ms=9, ls="", color=STAR, mec="black", mew=0.3)]
    names = ["mean pose of the phase", lb.KEY_MEAN_POSE, lb.KEY_MEASURED + " (×1.25)", lb.KEY_PREDICTION + " (×1.25)",
             f"predicted intruder bearing ±{lb.vec_prime('k')}", "measured intruder bearing"]
    return marks, names


def main():
    A, S = paths.read_result("action_prediction"), paths.read_result("social")
    s = view(A, S)
    L = scales(s)
    floor = 1 / (S["settings"]["n_shift"] + 1)
    out = paths.out_dir("figures", "social_operators")

    for m in (9, 15):
        fig, axes = plt.subplots(1, 2, figsize=(7, 3.6))
        fig.subplots_adjust(left=0.02, right=0.98, top=0.78, bottom=0.02, wspace=0.1)
        for ax, sign in zip(axes, "+-"):
            c = L["predictions"][f"f_{m}{sign}"]
            xy = draw_prediction_cell(ax, c, L)
            cell_axes(ax)
            ax.text(*xy, lb.vec_prime(m, sign), ha="center", va="center", zorder=7)
            ax.set_title(f"{lb.phase(m, sign)}\n{lb.cos(c['cos'])}, {lb.delta(c['dirc_delta_deg'])}\n"
                         f"intruder on the predicted side: {c['dirc_side']:.0%}", fontsize=9)
        fig.legend(*prediction_key(), loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False, fontsize=9)
        fig.suptitle(f"{lb.op(m)}: the resident's action (SELF row) and the intruder's bearing (DIRC row)", y=1.0)
        style.save_panel(fig, out / f"f{m}_action_and_bearing.pdf")

        e = s["near"][f"f_{m}+"]
        fig, ax = plt.subplots(figsize=(4.6, 4.6))
        g = draw_positive_cell(ax, e, L)
        cell_axes(ax)
        label = dy.LABELS[e["drawn_label"]]
        ax.set_title(f"{lb.phase(m, '+')} on the near frames, {g['name']} group:\n{lb.share(g['share'], 'of the phase on the near frames')}"
                     f"\n{label} {lb.fold(e['drawn_fold'])} (null {lb.fold(e['drawn_null_mean'])}), {lb.p_label(e['drawn_p'], floor)}",
                     fontsize=9)
        marks = [Line2D([], [], color=sk.RESIDENT, lw=1.0, marker="o", ms=3), arrow_mark(sk.EMPIRICAL),
                 Line2D([], [], color=sk.INTRUDER, lw=1.0, marker="o", ms=3), Line2D([], [], color=sk.INTRUDER_DOT, marker="o", ms=3, ls="")]
        ax.legend(marks, ["resident, mean shape", "its deviation from the mean shape\nof all frames (×1.25)", "intruder, mean shape",
                          "intruder centre on each frame"], loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False, fontsize=8)
        style.save_panel(fig, out / f"f{m}_plus_near_frames.pdf")

        key = f"f_{m}-"
        e = s["near"][key]
        fig, ax = plt.subplots(figsize=(4.6, 4.6))
        draw_negative_cell(ax, e, key, L)
        cell_axes(ax)
        for q, g in zip(share_positions(e, L["lim_f"][key]), e["groups"]):
            ax.text(q[0], q[1], f"{g['share']:.0%}", ha="center", va="center", zorder=12, fontsize=9)
        ax.set_title(f"{lb.phase(m, '-')} on the near frames ({e['n']:,} frames):\nthe intruder by its heading relative to the resident",
                     fontsize=9)
        marks = [Line2D([], [], color=sk.RESIDENT, lw=1.0, marker="o", ms=3)] + \
                [Line2D([], [], color=GROUP_COLOURS[i], lw=1.6, ls=(0, (3, 2))) for i in range(len(e["groups"]))]
        ax.legend(marks, ["resident"] + [f"intruder, {g['name']}: {g['share']:.0%}" for g in e["groups"]],
                  title="mean shape; share of the phase's near frames", loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2,
                  frameon=False, fontsize=8, title_fontsize=8)
        style.save_panel(fig, out / f"f{m}_minus_near_frames.pdf")

    ad = s["attack_distance"]
    fig, ax = plt.subplots(figsize=(7, 4))
    draw_attack_distance(ax, ad)
    ax.set_xlim(0, 700)
    ax.set_ylim(0, None)
    ax.set_xlabel("centroid distance (px)")
    ax.set_ylabel("$P$(attack)")
    ax.legend(attack_handles(), ["all frames"] + [lb.phase(k, "+") for k in (15, 9, 6, 3, 2)], loc="upper right", ncol=2, frameon=False)
    f15 = ad["folds_50_200"]["15"]
    ax.text(0.98, 0.62, f"$P$(attack | {lb.phase(15, '+')}) / $P$(attack):\n{min(f15):.1f}–{max(f15):.1f}$\\times$ at 50–200 px\n"
                        f"{ad['share_below_200']:.0%} of attack frames below 200 px", transform=ax.transAxes, ha="right", va="top")
    ax.set_title("$P$(attack) against the centroid distance; bands, ±1 s.e.")
    pn.despine(ax)
    style.save_panel(fig, out / "attack_against_distance.pdf")


if __name__ == "__main__":
    main()
