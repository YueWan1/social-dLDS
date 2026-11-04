"""The checks of the geometry operators f_4, f_11 and f_10 (Supp. Fig. S3): the level form of each output row and the labels by
|c_4|, from out/analyses/geometry.json; one pdf per panel in out/figures/geometry_validation/."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

from dlds_release.data import dyadic as dy, paths
from dlds_release.plotting import labels as lb, panels as pn, style

OPS = [("f_4", 4), ("f_11", 11), ("f_10", 10)]
COL = style.OPERATOR_COLOUR
GATE = {"other": "#6b6b6b", "social": "#1f4e79", "separation": COL[4]}


def draw_level_form(ax, lf, line_colour=pn.BLACK):
    """2-D histogram of the active frames (log counts, empty cells blank) with its least-squares line; returns the mesh"""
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


def main():
    G = paths.read_result("geometry")
    D, R, T = G["display"], G["results"], G["tests"]
    out = paths.out_dir("figures", "geometry_validation")

    floor = 1 / (G["settings"]["n_shift"] + 1)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
    for ax, (key, m) in zip(axes, OPS):
        lf, tl = D["level_form"][key], T["level_form"][key]
        mesh = draw_level_form(ax, lf, line_colour=COL[m])
        xl, yl = level_form_axis_labels(m, lf, R["rows"][key]["rows"])
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_title(f"{lb.op(m)}: {lb.r(R['level_form'][key]['pooled_r'], kind='pooled')}, {lb.p_label(tl['pooled']['p'], floor)}")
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
