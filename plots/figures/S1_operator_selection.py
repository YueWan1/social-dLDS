"""Supp. Fig. S1, operator selection, as four pieces at their printed size (place at 100 %):

  S1a.pdf          50 x 45 mm   activation rate on present transitions (c exactly non-zero); dashed line = largest gap (rank 10 / 11)
  S1b.pdf          78 x 45 mm   block-pair profile pi of the ten engaged operators; boxes = the blocks the text reads, in the family
                                colour (solid: output rows read, dashed: DIRC rows of f_9 / f_15, light dashed: the partner's rows on
                                f_7 / f_8); share of pi in the boxes and its permutation p
Data keep the Fig 4d family colours (bars, boxes, markers); every text item is black (user 2026-10-26).
  S1c_left.pdf     63 x 37 mm   DIST rows of f_4 and f_7 on one colour scale
  S1c_right.pdf    62 x 37 mm   re-fits: r of the best f_15 match with |c_15|, |c_15| + |c_8|, |c_15| + the best other operator

Reads out/statistics/S1/{operator_selection,refit_f8_f15}.json and F_30.  Writes out/figures/S1/.
"""

import json

import numpy as np
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, NullLocator

from dlds_release import dyadic as dy, paths
from dlds_release.plotting import labels as lb, panels as pn, style

GREY = "#8a8a8a"
SOCIAL = style.FAMILY_COLOUR["social"]


def piece_a(st, out):
    W, H = 50.0, 45.0
    fig = style.figure(W, H)
    pn.letter(fig, W, H, 0.5, H - 0.3, "a")
    ax = pn.axes_mm(fig, W, H, 12.5, 8.0, 36.5, 31.0)
    pn.heading(fig, W, H, 12.5 + 36.5 / 2, H - 0.6, "activation of each operator")
    nz = np.array(st["activation_nonzero_pct"])
    order = st["order"]
    ax.bar(range(15), nz[[m - 1 for m in order]], color=[style.family_colour(m) for m in order], width=0.75)
    ax.set_yscale("log")
    ax.set_ylim(0.05, 200)
    ax.set_xlim(-0.7, 14.7)
    ax.yaxis.set_major_locator(FixedLocator([0.1, 1, 10, 100]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels(["0.1", "1", "10", "100"])
    ax.set_xticks(range(15))
    ax.set_xticklabels([lb.op(m) for m in order], rotation=90)
    ax.tick_params(axis="x", length=0, pad=1.5)
    ax.set_ylabel(r"frames with $c_m\neq0$ (%)")
    ax.axvline(9.5, color="black", lw=0.7, ls="--")
    ax.text(9.8, 30, lb.fold(st["gap_rank10_rank11"]), fontsize=style.BASE_PT, ha="left", va="center")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    style.save(fig, out / "S1a.pdf", W, H)


def piece_b(st, out):
    W, H = 78.0, 45.0
    fig = style.figure(W, H)
    pn.letter(fig, W, H, 0.5, H - 0.3, "b")
    pn.heading(fig, W, H, 9.5 + 37.0 / 2, H - 0.6, "block-pair profile $\\pi$")
    rows, pairs = st["profile_rows"], st["block_pairs"]
    prof = np.array([r["profile"] for r in rows])
    ax = pn.axes_mm(fig, W, H, 9.5, 15.5, 37.0, 24.0)
    im = ax.imshow(prof, cmap="Greys", aspect="auto", vmin=0, vmax=prof.max())
    for i, r in enumerate(rows):
        col = style.family_colour(r["op"])
        if r["partner"]:
            boxes = [(k, dict(edgecolor=col, lw=1.2, ls=(0, (2.2, 1.3)))) for k in r["boxes"]]
        else:
            boxes = [(k, dict(edgecolor=col, lw=1.3)) for k in r["solid"]] + \
                    [(k, dict(edgecolor=col, lw=1.1, ls=(0, (2.2, 1.3)))) for k in r["dashed"]]
        for key, kw in boxes:
            ax.add_patch(Rectangle((pairs.index(key) - 0.5, i - 0.5), 1, 1, fill=False, zorder=4, **kw))
    ax.set_xticks(range(9))
    ax.set_xticklabels([k.replace("<-", "$\\leftarrow$") for k in pairs], rotation=45, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([lb.op(r["op"]) for r in rows])
    ax.tick_params(length=0, pad=1.5)
    for b in (2.5, 5.5, 7.5):
        ax.axhline(b, color="black", lw=0.6)
    y_of = lambda i: 15.5 + 24.0 * (len(rows) - 0.5 - i) / len(rows)
    pn.text(fig, W, H, 48.5, 40.1, "share", size=style.BASE_PT, va="bottom")
    pn.text(fig, W, H, 57.0, 40.1, "$p$", size=style.BASE_PT, va="bottom")
    floor = 1 / (st["nperm"] + 1)
    for i, r in enumerate(rows):
        pn.text(fig, W, H, 48.5, y_of(i), f"{r['share']:.0%}", size=style.BASE_PT)  # the column header names both columns
        pn.text(fig, W, H, 57.0, y_of(i), lb.p_text(r["p"], floor=floor), size=style.BASE_PT)
    cax = pn.axes_mm(fig, W, H, 70.5, 15.5, 1.4, 22.0)
    fig.colorbar(im, cax=cax).outline.set_linewidth(0.4)
    cax.set_title(r"$\pi$", fontsize=style.BASE_PT, pad=2)
    style.save(fig, out / "S1b.pdf", W, H)


def piece_c_left(F, out):
    W, H = 63.0, 37.0
    fig = style.figure(W, H)
    pn.letter(fig, W, H, 0.5, H - 0.3, "c")
    pn.heading(fig, W, H, 32.0, H - 0.6, f"DIST rows of {lb.op(4)} and {lb.op(7)}, one colour scale")
    R4, R7 = F[3][dy.DIST, :25], F[6][dy.DIST, :25]
    vmax = max(np.abs(R4).max(), np.abs(R7).max())
    for x, Rm, m in ((1.5, R4, 4), (32.5, R7, 7)):
        ax = pn.axes_mm(fig, W, H, x, 12.0, 29.0, 29.0 * 11 / 25)
        pn.operator_matrix(ax, Rm, vmax=vmax)
        ax.set_xticks([6.5, 19])
        ax.set_xticklabels(["SELF", "DIST"])
        ax.tick_params(length=0, pad=1.5)
        ax.set_title(lb.op(m), fontsize=style.BASE_PT, pad=2)
    style.save(fig, out / "S1c_left.pdf", W, H)


def piece_c_right(refit, out):
    W, H = 62.0, 37.0
    fig = style.figure(W, H)
    ax = pn.axes_mm(fig, W, H, 11.5, 8.5, 49.5, 18.0)
    pn.heading(fig, W, H, 11.5 + 49.5 / 2, H - 0.6, f"{lb.op(15)} time course in the 14 re-fits")
    rows = refit["refits"]
    xs = [0, 1] + [2.3 + i for i in range(len(rows) - 2)]
    for x, r in zip(xs, rows):
        ax.plot([x, x], [r["r15"], r["r15_8"]], color=SOCIAL, lw=0.9, zorder=2)
        ax.plot(x, r["r15_best_other"], marker="_", ms=6, mew=1.3, color=GREY, zorder=3)
        ax.plot(x, r["r15"], "o", ms=3.3, mfc="white", mec=SOCIAL, mew=0.9, zorder=4)
        ax.plot(x, r["r15_8"], "o", ms=3.3, color=SOCIAL, zorder=5)
    ax.set_xticks(xs)
    ax.set_xticklabels([str(r["seed"]) for r in rows])
    ax.tick_params(axis="x", length=0, pad=1.5)
    for xc, lab in ((0.5, "all frames"), (2.3 + (len(rows) - 3) / 2, "350 snippets")):
        ax.text(xc, -0.24, lab, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=style.MIN_PT)
    ax.set_xlim(-0.5, xs[-1] + 0.5)
    ax.set_ylim(0.25, 0.9)
    ax.set_yticks([0.3, 0.5, 0.7, 0.9])
    ax.set_ylabel("$r$ with re-fit operator")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.plot([], [], "o", ms=3.3, mfc="white", mec=SOCIAL, mew=0.9, label="$|c_{15}|$")
    ax.plot([], [], "o", ms=3.3, color=SOCIAL, label="$|c_{15}|+|c_8|$")
    ax.plot([], [], marker="_", ms=6, mew=1.3, ls="", color=GREY, label="$|c_{15}|+|c_k|$, best other $k$")
    ax.legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0.0, 1.02), handletextpad=0.2, columnspacing=0.8,
              borderaxespad=0.0, handlelength=1.2)
    style.save(fig, out / "S1c_right.pdf", W, H)


def main():
    st_dir = paths.out_dir("statistics", "S1")
    st = json.loads((st_dir / "operator_selection.json").read_text())
    refit = json.loads((st_dir / "refit_f8_f15.json").read_text())
    out = paths.out_dir("figures", "S1")
    piece_a(st, out)
    piece_b(st, out)
    piece_c_left(dy.dictionary(), out)
    piece_c_right(refit, out)
    pn.preview(out / "S1_preview.pdf", [(45, [(out / "S1a.pdf", 0), (out / "S1b.pdf", 52.7)]),
                                        (37, [(out / "S1c_left.pdf", 0), (out / "S1c_right.pdf", 68.7)])])


if __name__ == "__main__":
    main()
