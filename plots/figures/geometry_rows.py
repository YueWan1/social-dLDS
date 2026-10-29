"""The output rows of the geometry operators f_4, f_11 and f_10 (the operators in style.OPERATOR_COLOUR), from
out/analyses/geometry.json (analyses/geometry.py).  One file per panel, in out/figures/geometry_rows/:

  v_s_on_mean_pose.pdf             v_{k,s} of each operator as a skeleton (drawn at the length of the mean pose) over the mean pose (grey,
                                   dashed), with the angle between the two
  distance_weights.pdf             -u_4 and v_{k,d} of the three operators (unit length) on the eleven distances, in the fixed display
                                   order, against the uniform weights 1/sqrt(11) (dashed); in the key, the angle of each to uniform
  level_form.pdf                   the level form on the active frames: 2-D histogram of y_t = u_k . x_{t+1} against
                                   w_t = c_k sigma_k v_k . x_t with the least-squares line; the pooled r and the p of its circular-shift
                                   null, and the median r over sessions
  labels_and_separation_by_c4.pdf  the shares of 'other' and of the social labels in bins of |c_4| (c_4 = 0, then equal-count bins of
                                   |c_4| > 0), with the median separation of each bin (right axis); the share of social frames with
                                   c_4 = 0 and of 'other' among the frames with c_4 != 0

The draw_* functions draw the data of a panel on an axes and are shared with the print layout of the paper's figure (kept by the
authors, not in the release); everything else here is the plain layout of this release.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D

from dlds_release.data import dyadic as dy, paths
from dlds_release.plotting import labels as lb, panels as pn, skeleton as sk, style

OPS = [("f_4", 4), ("f_11", 11), ("f_10", 10)]
COL = style.OPERATOR_COLOUR
GATE = {"other": "#6b6b6b", "social": "#1f4e79", "separation": COL[4]}


# ---- the data of each panel ----------------------------------------------------------------------------------------------------
def v_s_poses(G):
    """[(m, angle of v_{m,s} to the mean pose, mean pose, v_{m,s}), ...] in px; v_{m,s} scaled to the length of the mean pose"""
    D, rows = G["display"], G["results"]["rows"]
    K = np.asarray(D["self_px"])
    xbar = K * np.asarray(D["mean_pose"])
    out = []
    for key, m in OPS:
        e = rows[key]
        vs = K * np.asarray(e["v_s"])
        vs *= np.linalg.norm(xbar) / np.linalg.norm(vs)
        out.append((m, e["angle_vs_mean_pose"], xbar, vs))
    return out


def draw_v_s(ax, xbar, vs, colour):
    """v_{k,s} as a skeleton in the operator's colour over the mean pose (grey, dashed), facing up, no frame"""
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_axis_off()
    sk.draw_pose(ax, sk.to_page(xbar), colour=sk.MEAN_POSE, lw=0.6, dashed=True, dots=False, zorder=0)
    sk.draw_pose(ax, sk.to_page(vs), colour=colour, lw=1.1)


def distance_profiles(G):
    """the lines of draw_distance_lines: -u_4 (dashed), then v_{k,d} of each operator at unit length; [(weights, colour, label, dashed)],
    each label with its angle to the uniform vector"""
    rows = G["results"]["rows"]
    e4 = rows["f_4"]
    profiles = [(-np.asarray(e4["u"]), COL[4], lb.angle_to(r"$-\mathbfit{u}_4$", e4["angle_u_uniform"]), True)]
    for key, m in OPS:
        e = rows[key]
        v = np.asarray(e["v_d"])
        profiles.append((v / np.linalg.norm(v), COL[m], lb.angle_to(lb.vec_part("v", m, "d"), e["angle_vd_uniform"]), False))
    return profiles


def draw_distance_lines(ax, profiles, order, uniform=True):
    """weights of unit vectors on the eleven distances, one line each (labelled), in the display order `order` (dyadic.DIST_ORDER),
    against the uniform vector 1 / sqrt(11) (black dashed).  profiles: [(weights, colour, label, dashed), ...]"""
    x = np.arange(11)
    for w, colour, label, dashed in profiles:
        ax.plot(x, np.asarray(w)[list(order)], color=colour, lw=1.0, ls=(0, (3, 1.5)) if dashed else "-", marker="o", ms=2.2,
                mfc="white" if dashed else colour, mec=colour, mew=0.7, label=label)
    if uniform:
        ax.axhline(1 / np.sqrt(11), color=pn.BLACK, lw=0.6, ls=(0, (2, 2)), zorder=0)


def draw_level_form(ax, lf, line_colour=pn.BLACK):
    """a 2-D histogram of the active frames (grey, log counts; empty cells blank) with its least-squares line, on the histogram's
    range; lf: display.level_form[f_k].  Returns the mesh, for a colour bar."""
    H, xedges, yedges, line = np.asarray(lf["hist"], float), lf["xedges"], lf["yedges"], lf["line"]
    mesh = ax.pcolormesh(xedges, yedges, np.where(H > 0, H, np.nan), cmap="Greys", norm=LogNorm(vmin=1, vmax=H.max()), rasterized=True)
    if line is not None:
        x = np.array([xedges[0], xedges[-1]])
        ax.plot(x, line[0] * x + line[1], color=line_colour, lw=1.0)
    ax.set_xlim(xedges[0], xedges[-1])
    ax.set_ylim(yedges[0], yedges[-1])
    return mesh


def level_form_axis_labels(m, lf, rows):
    """the x (w_t) and y (y_t) labels of a level-form plot, with the sign flip that makes the line rise"""
    neg = "-" if lf["flip"] < 0 else ""
    return (f"${neg}c_{{{m}}}\\,\\sigma_{{{m}}}\\,\\mathbfit{{v}}_{{{m}}}^{{\\top}}\\mathbfit{{x}}_t$",
            f"${neg}\\mathbfit{{u}}_{{{m}}}^{{\\top}}\\mathbfit{{x}}^{{\\rm {rows}}}_{{t+1}}$")


def draw_label_shares(ax, bins):
    """the shares of 'other' and of the social labels per |c_4| bin (x = 0, 1, ...), with a dotted line after the c_4 = 0 bin"""
    x = np.arange(len(bins))
    ax.plot(x, [b["label_shares"][dy.OTHER] for b in bins], "-o", color=GATE["other"], ms=2.4, lw=1.0, label="'other'")
    ax.plot(x, [b["social"] for b in bins], "-o", color=GATE["social"], ms=2.4, lw=1.0, label="social labels")
    ax.axvline(0.5, color=pn.BLACK, lw=0.5, ls=(0, (1, 1.5)))
    return x


def draw_separation(ax, bins):
    """the median separation per |c_4| bin (for a twin axis)"""
    ax.plot(np.arange(len(bins)), [b["median_separation"] for b in bins], "--s", color=GATE["separation"], ms=2.2, lw=0.9, label="separation")


def strength_tick_labels(edges):
    """'0' for the c_4 = 0 bin, then the range of |c_4| of each bin"""
    return ["0"] + [f"{edges[i]:.2f}–{edges[i + 1]:.2f}" for i in range(len(edges) - 1)]


# ---- the release panels --------------------------------------------------------------------------------------------------------
def main():
    G = paths.read_result("geometry")
    D, R, T = G["display"], G["results"], G["tests"]
    out = paths.out_dir("figures", "geometry_rows")

    fig, axes = plt.subplots(1, 3, figsize=(7, 3.4), layout="constrained")
    for ax, (m, angle, xbar, vs) in zip(axes, v_s_poses(G)):
        draw_v_s(ax, xbar, vs, COL[m])
        ax.set_title(lb.angle_to(lb.vec_part("v", m, "s"), angle))
    fig.suptitle(f"{lb.vec_part('v', 'k', 's')} (colour) over the mean pose (grey, dashed): angle between them")
    style.save_panel(fig, out / "v_s_on_mean_pose.pdf")

    fig, ax = plt.subplots(figsize=(7, 3.8))
    draw_distance_lines(ax, distance_profiles(G), D["dist_order"])
    ax.set_xticks(range(11), [D["dist_names"][i] for i in D["dist_order"]], rotation=90)
    ax.set_xlim(-0.5, 10.5)
    ax.set_ylabel("weight")
    hs, ls = ax.get_legend_handles_labels()
    hs.append(Line2D([], [], color=pn.BLACK, lw=0.6, ls=(0, (2, 2))))
    ls.append(r"uniform, $1/\sqrt{11}$")
    ax.legend(hs, ls, title="angle to uniform", loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    ax.set_title("weights on the eleven distances (unit vectors)")
    pn.despine(ax)
    style.save_panel(fig, out / "distance_weights.pdf")

    floor = 1 / (G["settings"]["n_shift"] + 1)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
    for ax, (key, m) in zip(axes, OPS):
        lf, tl = D["level_form"][key], T["level_form"][key]
        mesh = draw_level_form(ax, lf, line_colour=COL[m])
        xl, yl = level_form_axis_labels(m, lf, R["rows"][key]["rows"])
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_title(f"{lb.op(m)}: {lb.r(R['level_form'][key]['pooled_r'], kind='pooled')}, {lb.p_label(tl['pooled']['p'], floor)}\n"
                     f"{lb.r(R['level_form'][key]['median_r'], kind='median session')}, {lb.p_label(tl['median']['p'], floor)}")
        fig.colorbar(mesh, ax=ax, label="frames")
        pn.despine(ax)
    fig.suptitle("level form on the active frames, with the least-squares line")
    style.save_panel(fig, out / "level_form.pdf")

    gate = R["gate"]
    bins, edges = gate["strength_bins"], gate["strength_edges"]
    fig, ax = plt.subplots(figsize=(7, 4))
    x = draw_label_shares(ax, bins)
    ax.set_ylim(0, 1.02)
    ax.set_yticks([0, 0.5, 1], ["0", "50", "100"])
    ax.set_ylabel("share of the bin (%)")
    ax.set_xticks(x, strength_tick_labels(edges), rotation=45, ha="right", rotation_mode="anchor")
    ax.set_xlabel("$|c_4|$ (the bin $c_4$ = 0, then equal-count bins)")
    ax.set_xlim(-0.4, len(x) - 0.6)
    rx = ax.twinx()
    draw_separation(rx, bins)
    rx.set_ylim(0, 700)
    rx.set_ylabel("median separation (px)")
    hs, ls = [a + b for a, b in zip(ax.get_legend_handles_labels(), rx.get_legend_handles_labels())]
    ax.legend(hs, ls, loc="center right", frameon=False)
    ax.text(0.98, 0.30, f"social frames with $c_4$ = 0: {gate['social_near']:.1%}\n'other' among $c_4\\neq0$: {gate['other_far']:.1%}",
            transform=ax.transAxes, ha="right", va="center")
    ax.set_title("labels and separation by $|c_4|$")
    pn.despine(ax, ("top",))
    pn.despine(rx, ("top",))
    style.save_panel(fig, out / "labels_and_separation_by_c4.pdf")


if __name__ == "__main__":
    main()
