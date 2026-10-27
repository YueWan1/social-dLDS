"""Supp. Fig. S6, as two pieces at their printed size:

  S6ab.pdf   64 x 38 mm      a, b: the negative phases of f_2 and f_6 on their mean pose (resident blue, mean pose grey dashed),
                             measured deviation red and predicted direction green at the same length, arrows x1.25; |cos|
  S6c.pdf    130.7 x 48 mm   c: f_9+ on the near frames in the four relative-heading groups: the resident's (blue) and the intruder's
                             (orange) mean shapes in the resident frame, the intruder centre on each frame (light orange); share,
                             bearing R and mount enrichment above each cell

Reads out/statistics/S6/negative_bends_f9_headings.json (plots/statistics/S6_negative_bends_f9_headings.py).  Writes out/figures/S6/.
"""

import json

import numpy as np

from dlds_release import paths
from dlds_release.plotting import labels as lb, panels as pn, skeleton as sk, style


def piece_ab(st, out):
    W, H = 64.0, 38.0
    fig = style.figure(W, H)
    cells = [st["bends"]["f_2"], st["bends"]["f_6"]]
    mean_xy = pn.readout_cells(cells, np.asarray(st["self_px"]), st["xbar"])
    box = pn.readout_box(cells, mean_xy)
    for j, (letter, c) in enumerate(zip("ab", cells)):
        x = j * 32.0
        pn.letter(fig, W, H, x + 0.5, H - 0.3, letter)
        pn.heading(fig, W, H, x + 16.0, H - 0.6, lb.phase(c["op"], c["sign"]))
        ax = pn.axes_mm(fig, W, H, x + 2.0, 6.5, 28.0, 26.5)
        pn.draw_readout(ax, c, mean_xy, box)
        pn.text(fig, W, H, x + 16.0, 4.8, lb.cos(c["cos"]), ha="center", va="top")
    style.save(fig, out / "S6ab.pdf", W, H)


def piece_c(st, out):
    W, H = style.TEXTWIDTH_MM, 48.0
    fig = style.figure(W, H)
    hd = st["headings"]
    pn.letter(fig, W, H, 0.5, H - 0.3, "c")
    pn.heading(fig, W, H, W / 2, H - 0.6, f"{lb.phase(9, +1)} on the near frames, by the intruder's relative heading")
    groups = hd["groups"]
    pts = np.vstack([np.vstack([sk.to_page(np.asarray(g["resident"])), sk.to_page(np.asarray(g["intruder"]))]) for g in groups])
    pad = 25.0
    xmin, ymin = pts.min(0) - pad
    xmax, ymax = pts.max(0) + pad
    for j, g in enumerate(groups):
        x = 1.0 + j * 32.5
        ax = pn.axes_mm(fig, W, H, x, 1.0, 30.0, 31.5)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.set_axis_off()
        d = sk.points_to_page(np.asarray(g["dots"]))
        ax.scatter(d[:, 0], d[:, 1], s=0.8, color=sk.INTRUDER_DOT, alpha=0.35, linewidths=0, rasterized=True, zorder=0)
        sk.draw_pose(ax, sk.to_page(np.asarray(g["intruder"])), colour=sk.INTRUDER, lw=1.0, zorder=2)
        sk.draw_pose(ax, sk.to_page(np.asarray(g["resident"])), colour=sk.RESIDENT, lw=1.0, zorder=3)
        lines = [lb.share(g["share"], f"of {lb.phase(9, +1)}"), lb.R(g["position_R"], of="bearing"), f"mount {lb.fold(g['mount_fold'])}"]
        pn.text(fig, W, H, x + 15.0, 40.6, g["name"], size=style.BASE_PT, ha="center", va="bottom")
        pn.text(fig, W, H, x + 15.0, 40.2, "\n".join(lines), ha="center", va="top", linespacing=1.15)
    style.save(fig, out / "S6c.pdf", W, H)


def main():
    st = json.loads((paths.out_dir("statistics", "S6") / "negative_bends_f9_headings.json").read_text())
    out = paths.out_dir("figures", "S6")
    piece_ab(st, out)
    piece_c(st, out)
    pn.preview(out / "S6_preview.pdf", [(38, [(out / "S6ab.pdf", 0)]), (48, [(out / "S6c.pdf", 0)])])


if __name__ == "__main__":
    main()
