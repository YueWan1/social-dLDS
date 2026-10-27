"""Supp. Fig. S5, the geometry operators f_4, f_11, f_10, as three pieces at their printed size.  Each panel carries one claim of
result_6 (cited there), lettered in the order the text cites them; the operators keep the colours of Fig 5b (style.OPERATOR_COLOUR).

  S5ab.pdf   130.7 x 40 mm   a: v_{k,s} as a skeleton on the mean pose, with the angle (result_6:21); b: -u_4 and v_{k,d} on the eleven
                             distances against uniform weights, with their angles (result_6:21, 31)
  S5c.pdf    130.7 x 33 mm   c: level form, pooled frames (2-D histogram) with the least-squares line, r and z (result_6:29, 43)
  S5d.pdf    80 x 37 mm      d: the gate, shares of 'other' and of social labels by |c_4| bin with the median separation (result_6:37)

The read-out blocks (rank one, result_6:12) are no longer drawn (user 2026-10-27); their output shares stay in the json.
Reads out/statistics/S5/geometry_readout.json (plots/statistics/S5_geometry_readout.py).  Writes out/figures/S5/.
"""

import json

import numpy as np

from dlds_release import dyadic as dy, paths
from dlds_release.plotting import labels as lb, panels as pn, readout_pieces as rp, skeleton as sk, style

OPS = [("f_4", 4), ("f_11", 11), ("f_10", 10)]
COL = style.OPERATOR_COLOUR
GATE = {"other": "#6b6b6b", "social": "#1f4e79", "separation": COL[4]}


def distance_lines(ax, profiles, names, order, uniform=True):
    """weights of unit vectors on the eleven distances, one line each, in the fixed display order (dyadic.DIST_ORDER), against the
    uniform vector 1 / sqrt(11) (black dashed).  profiles: [(weights, colour, label, dashed), ...]"""
    x = np.arange(11)
    for w, colour, label, dashed in profiles:
        ax.plot(x, np.asarray(w)[list(order)], color=colour, lw=1.0, ls=(0, (3, 1.5)) if dashed else "-", marker="o", ms=2.2,
                mfc="white" if dashed else colour, mec=colour, mew=0.7, label=label)
    if uniform:
        ax.axhline(1 / np.sqrt(11), color=pn.BLACK, lw=0.6, ls=(0, (2, 2)), zorder=0)
    ax.set_xlim(-0.5, 10.5)
    ax.set_xticks(x)
    ax.set_xticklabels([names[i] for i in order], rotation=90)
    ax.tick_params(axis="x", length=0, pad=1.2)
    pn.despine(ax)


def density(ax, H, xedges, yedges, line=None, line_colour=pn.BLACK):
    """a 2-D histogram of frames (grey, log counts) with an optional least-squares line (slope, intercept)"""
    from matplotlib.colors import LogNorm
    H = np.asarray(H, float)
    ax.pcolormesh(xedges, yedges, np.where(H > 0, H, np.nan), cmap="Greys", norm=LogNorm(vmin=1, vmax=H.max()), rasterized=True)
    if line is not None:
        x = np.array([xedges[0], xedges[-1]])
        ax.plot(x, line[0] * x + line[1], color=line_colour, lw=1.0)
    ax.set_xlim(xedges[0], xedges[-1])
    ax.set_ylim(yedges[0], yedges[-1])
    pn.despine(ax)


def piece_ab(st, out):
    W, H = style.TEXTWIDTH_MM, 40.0
    fig = style.figure(W, H)
    # a: v_s on the mean pose
    pn.letter(fig, W, H, 0.5, H - 0.3, "a")
    pn.heading(fig, W, H, 24.5, H - 0.6, f"{lb.vec_part('v', 'k', 's')} against the mean pose")
    K = np.asarray(st["self_px"])
    xbar = K * np.asarray(st["mean_pose"])
    for j, (key, m) in enumerate(OPS):
        e = st["operators"][key]
        vs = K * np.asarray(e["v_s"])
        vs *= np.linalg.norm(xbar) / np.linalg.norm(vs)
        x = 1.0 + j * 15.5
        sx = pn.axes_mm(fig, W, H, x, 7.5, 14.0, 26.0)
        sx.set_aspect("equal", adjustable="datalim")
        sx.set_axis_off()
        sk.draw_pose(sx, sk.to_page(xbar), colour=sk.MEAN_POSE, lw=0.6, dashed=True, dots=False, zorder=0)
        sk.draw_pose(sx, sk.to_page(vs), colour=COL[m], lw=1.1)
        pn.text(fig, W, H, x + 7.0, 6.0, lb.angle_to(lb.vec_part("v", m, "s"), e["angle_vs_mean_pose"]), ha="center", va="top")
    # b: weights on the eleven distances
    pn.letter(fig, W, H, 50.0, H - 0.3, "b")
    e4 = st["operators"]["f_4"]
    profiles = [(-np.asarray(e4["u"]), COL[4], lb.angle_to(r"$-\mathbfit{u}_4$", e4["angle_u_uniform"]), True)]
    for key, m in OPS:
        e = st["operators"][key]
        v = np.asarray(e["v_d"])
        profiles.append((v / np.linalg.norm(v), COL[m], lb.angle_to(lb.vec_part("v", m, "d"), e["angle_vd_uniform"]), False))
    bx = pn.axes_mm(fig, W, H, 60.0, 10.5, 41.0, 23.0)
    pn.heading(fig, W, H, 60.0 + 41.0 / 2, H - 0.6, "distance weights, angle to uniform")
    distance_lines(bx, profiles, st["dist_names"], st["dist_order"])
    bx.set_ylim(0.15, 0.45)
    bx.set_yticks([0.2, 0.3, 0.4])
    bx.set_ylabel("weight", labelpad=1)
    bx.legend(frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5), handlelength=1.6, handletextpad=0.4, borderaxespad=0,
              labelspacing=0.5)
    style.save(fig, out / "S5ab.pdf", W, H)


def piece_c(st, out):
    W, H = style.TEXTWIDTH_MM, 33.0
    fig = style.figure(W, H)
    pn.letter(fig, W, H, 0.5, H - 0.3, "c")
    cols = rp.Columns(x0=8.0, size=37.5, gap=4.5)
    pn.heading(fig, W, H, (cols.x(0) + cols.x(2) + cols.size) / 2, H - 0.6, "level form on all active frames")
    for j, (key, m) in enumerate(OPS):
        e = st["operators"][key]
        lf = e["level_form"]
        ax = pn.axes_mm(fig, W, H, cols.x(j) + 8.5, 8.3, 27.0, 16.0)
        density(ax, lf["hist"], lf["xedges"], lf["yedges"], lf["line"], line_colour=COL[m])
        pn.text(fig, W, H, cols.centre(j), 25.2, f"{lb.op(m)}: {lb.r(lf['pooled_r'])}, {lb.z(lf['z_pooled'])}", ha="center", va="bottom")
        neg = "-" if lf["flip"] < 0 else ""
        ax.set_xlabel(f"${neg}c_{{{m}}}\\,\\sigma_{{{m}}}\\,\\mathbfit{{v}}_{{{m}}}^{{\\top}}\\mathbfit{{x}}_t$", labelpad=1)
        ax.set_ylabel(f"${neg}\\mathbfit{{u}}_{{{m}}}^{{\\top}}\\mathbfit{{x}}^{{\\rm {e['rows']}}}_{{t+1}}$", labelpad=1)
    style.save(fig, out / "S5c.pdf", W, H)


def piece_d(st, out):
    W, H = 80.0, 37.0
    fig = style.figure(W, H)
    g = st["gate"]
    pn.letter(fig, W, H, 0.5, H - 0.3, "d")
    ax = pn.axes_mm(fig, W, H, 11.0, 15.0, 52.0, 14.5)
    pn.heading(fig, W, H, 11.0 + 52.0 / 2, H - 0.6, "labels and separation by $|c_4|$")
    x = np.arange(len(g["bins"]))
    ax.plot(x, [b["label_shares"][dy.OTHER] for b in g["bins"]], "-o", color=GATE["other"], ms=2.4, lw=1.0, label="'other'")
    ax.plot(x, [b["social"] for b in g["bins"]], "-o", color=GATE["social"], ms=2.4, lw=1.0, label="social labels")
    ax.axvline(0.5, color=pn.BLACK, lw=0.5, ls=(0, (1, 1.5)))
    ax.set_ylim(0, 1.02)
    ax.set_yticks([0, 0.5, 1])
    ax.set_yticklabels(["0", "50", "100"])
    ax.set_ylabel("share of bin (%)", labelpad=1)
    e = g["edges"]
    ax.set_xticks(x)
    ax.set_xticklabels(["0"] + [f"{e[i]:.2f}–{e[i + 1]:.2f}" for i in range(len(e) - 1)], rotation=45, ha="right",
                       rotation_mode="anchor")
    ax.tick_params(axis="x", pad=1.5)
    ax.set_xlabel("$|c_4|$", labelpad=1)
    ax.set_xlim(-0.4, len(x) - 0.6)
    pn.despine(ax, ("top",))
    rx = ax.twinx()
    rx.plot(x, [b["median_separation"] for b in g["bins"]], "--s", color=GATE["separation"], ms=2.2, lw=0.9, label="separation")
    rx.set_ylim(0, 700)
    rx.set_yticks([0, 300, 600])
    rx.set_ylabel("separation (px)", labelpad=1)
    pn.despine(rx, ("top",))
    hs = ax.get_legend_handles_labels()[0] + rx.get_legend_handles_labels()[0]
    ls = ax.get_legend_handles_labels()[1] + rx.get_legend_handles_labels()[1]
    ax.legend(hs, ls, frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(-0.02, 1.0), handlelength=1.6, handletextpad=0.4,
              columnspacing=0.9, borderaxespad=0.2)
    style.save(fig, out / "S5d.pdf", W, H)


def main():
    st = json.loads((paths.out_dir("statistics", "S5") / "geometry_readout.json").read_text())
    out = paths.out_dir("figures", "S5")
    piece_ab(st, out)
    piece_c(st, out)
    piece_d(st, out)
    pn.preview(out / "S5_preview.pdf", [(40, [(out / "S5ab.pdf", 0)]), (33, [(out / "S5c.pdf", 0)]), (37, [(out / "S5d.pdf", 0)])],
               gap_mm=2.5)


if __name__ == "__main__":
    main()
