"""Operator selection: which of the 15 operators are engaged and where each puts its weight (out/analyses/operators.json), and f_8 as
part of f_15's unit in the re-fits (out/analyses/robustness.json).  One file per panel, in out/figures/operator_selection/:

  activation.pdf      the share of present transitions on which each operator is active, ranked, in the family colours; dashed, the
                      gap after rank 10 and its size
  block_profile.pdf   the block-pair profile pi of the ten engaged operators; boxes, the blocks each is read from; beside each row the
                      share of pi inside its boxes and the p of its shuffle test
  dist_rows.pdf       the DIST rows of f_4 and f_7 on one colour scale
  f8_in_f15.pdf       in each re-fit, r of the operator closest to f_15 with |c_15|, with |c_15| + |c_8| and with |c_15| plus the best
                      other operator

The draw_* functions draw the data of a panel on an axes and are shared with the print layout of the paper's figure (kept by the
authors, not in the release); everything else here is the plain layout of this release.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from dlds_release.data import dyadic as dy, paths
from dlds_release.plotting import labels as lb, panels as pn, style

GREY = "#8a8a8a"
SOCIAL = style.FAMILY_COLOUR["social"]


# ---- the data of each panel ----------------------------------------------------------------------------------------------------
def draw_activation(ax, activation):
    """bars: the share of present transitions with c_m != 0 (log), ranked; dashed line between rank 10 and 11"""
    nz, order = np.array(activation["nonzero_pct"]), activation["order"]
    ax.bar(range(15), nz[[m - 1 for m in order]], color=[style.family_colour(m) for m in order], width=0.75)
    ax.set_yscale("log")
    ax.axvline(9.5, color="black", lw=0.7, ls="--")


def draw_block_profile(ax, rows, pairs):
    """the profile of each engaged operator (rows) over the nine block pairs (grey); boxes in its family colour on the blocks it is
    read from (solid: output rows; dashed: the DIRC rows of f_9 / f_15, and the partner's rows on f_7 / f_8); lines between families.
    Returns the image, for a colour bar."""
    prof = np.array([r["block_profile"] for r in rows])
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
    for b in (2.5, 5.5, 7.5):
        ax.axhline(b, color="black", lw=0.6)
    return im


def dist_rows(matrices):
    """the DIST rows of f_4 and f_7 (inputs SELF and DIST) and their common colour scale"""
    R4, R7 = (np.asarray(matrices[f"f_{m}"])[dy.DIST, :25] for m in (4, 7))
    return R4, R7, max(np.abs(R4).max(), np.abs(R7).max())


def draw_f8_in_f15(ax, rows):
    """per re-fit (the two all-frames fits, then the twelve snippet fits): r with |c_15| (open) and with |c_15| + |c_8| (filled) joined
    by a line, and with |c_15| plus the best other operator (grey bar); returns the x positions"""
    xs = [0, 1] + [2.3 + i for i in range(len(rows) - 2)]
    for x, r in zip(xs, rows):
        ax.plot([x, x], [r["r15"], r["r15_8"]], color=SOCIAL, lw=0.9, zorder=2)
        ax.plot(x, r["r15_best_other"], marker="_", ms=6, mew=1.3, color=GREY, zorder=3)
        ax.plot(x, r["r15"], "o", ms=3.3, mfc="white", mec=SOCIAL, mew=0.9, zorder=4)
        ax.plot(x, r["r15_8"], "o", ms=3.3, color=SOCIAL, zorder=5)
    return xs


def f8_legend(ax):
    """legend entries of draw_f8_in_f15"""
    ax.plot([], [], "o", ms=3.3, mfc="white", mec=SOCIAL, mew=0.9, label="$|c_{15}|$")
    ax.plot([], [], "o", ms=3.3, color=SOCIAL, label="$|c_{15}|+|c_8|$")
    ax.plot([], [], marker="_", ms=6, mew=1.3, ls="", color=GREY, label="$|c_{15}|+|c_k|$, best other $k$")


def engaged_rows(G):
    """one row per engaged operator: its results and the share and p of its block-concentration test"""
    R, T = G["results"]["operators"], G["tests"]["block_concentration"]
    return [dict(R[f"f_{m}"], share=T[f"f_{m}"]["obs"], p=T[f"f_{m}"]["p"]) for m in G["settings"]["engaged"]]


# ---- the release panels --------------------------------------------------------------------------------------------------------
def main():
    G = paths.read_result("operators")
    act, rows, pairs = G["results"]["activation"], engaged_rows(G), G["settings"]["block_pairs"]
    refits = paths.read_result("robustness")["results"]["f8_in_f15"]
    out = paths.out_dir("figures", "operator_selection")

    fig, ax = plt.subplots(figsize=(6, 3.5))
    draw_activation(ax, act)
    ax.set_xticks(range(15), [lb.op(m) for m in act["order"]], rotation=90)
    ax.set_ylabel(r"frames with $c_m\neq0$ (%)")
    ax.text(9.8, 30, f"gap {lb.fold(act['gap_rank10_rank11'])}", ha="left", va="center")
    ax.set_title("activation of each operator")
    style.save_panel(fig, out / "activation.pdf")

    fig, ax = plt.subplots(figsize=(7.5, 4))
    im = draw_block_profile(ax, rows, pairs)
    ax.set_xticks(range(9), [k.replace("<-", "$\\leftarrow$") for k in pairs], rotation=45, ha="right")
    ax.set_yticks(range(len(rows)), [lb.op(r["op"]) for r in rows])
    floor = 1 / (G["settings"]["n_shuffle"] + 1)
    for i, r in enumerate(rows):
        ax.text(8.8, i, f"{r['share']:.0%}   p {lb.p_text(r['p'], floor=floor)}", va="center")
    fig.colorbar(im, ax=ax, label=r"$\pi$", pad=0.42)
    ax.set_title("block-pair profile $\\pi$; share of $\\pi$ in the boxes, shuffle-test $p$")
    style.save_panel(fig, out / "block_profile.pdf")

    R4, R7, vmax = dist_rows(G["display"]["matrices"])
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.2))
    for ax, Rm, m in zip(axes, (R4, R7), (4, 7)):
        pn.operator_matrix(ax, Rm, vmax=vmax)
        ax.set_xticks([6.5, 19], ["SELF", "DIST"])
        ax.set_title(f"DIST row of {lb.op(m)}")
    style.save_panel(fig, out / "dist_rows.pdf")

    fig, ax = plt.subplots(figsize=(6, 3))
    xs = draw_f8_in_f15(ax, refits)
    f8_legend(ax)
    ax.set_xticks(xs, [f"{'all' if r['kind'] == 'all_frames' else 'snip'} {r['seed']}" for r in refits], rotation=90)
    ax.set_xlabel("re-fit (all frames or 350 snippets, seed)")
    ax.set_ylabel("$r$ with the re-fit operator")
    ax.legend(frameon=False)
    ax.set_title(f"{lb.op(15)} time course in the 14 re-fits")
    style.save_panel(fig, out / "f8_in_f15.pdf")


if __name__ == "__main__":
    main()
