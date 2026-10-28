"""Fig 1c and 1d usage plots: keypoint-MoSeq syllables and dLDS operators ranked by usage on the same log axis, with the threshold
(syllables.USAGE_MIN = 0.5%) that keeps 21 of the 72 syllables in c and 3 of the 15 operators in d.

  F1c_usage.pdf   56 x 30 mm   share of all frames per syllable (out/statistics/F1/syllable_usage.json, plots/statistics/
                               F1_syllable_usage.py; needs the keypoint-MoSeq fit, skipped without it)
  F1d_usage.pdf   56 x 30 mm   share of the pooled |c| mass per operator (operator_usage.json), the operators above the threshold named

The two pieces have the same plot box and y axis, so placed at the same height in c and d their bars compare directly.  Bars at or
above the threshold blue, below it grey; the dashed line is the threshold.  Writes out/figures/F1/.
"""

import numpy as np
from matplotlib.ticker import FixedLocator, NullLocator

from dlds_release.data import paths
from dlds_release.plotting import labels as lb, panels as pn, style

W, H = 56.0, 30.0
BOX = (12.0, 7.0, W - 13.5, 18.5)  # plot x, y, width, height (mm)
YLIM = (3e-4, 300.0)  # % (the least-used syllable is 5e-4 %)
YTICKS = (0.001, 0.01, 0.1, 1, 10, 100)
XLABEL_MM = 4.3  # top of the x-axis title below the plot
ABOVE, BELOW = "#1f6fb2", "#c8ccd2"


def piece(path, d, heading, ylabel, xlabel, xticks, xticklabels):
    share, threshold, n = 100 * np.asarray(d["share"]), d["threshold"], d["n"]
    rank = np.arange(1, n + 1)
    fig = style.figure(W, H)
    ax = pn.axes_mm(fig, W, H, *BOX)
    ax.bar(rank, share - YLIM[0], bottom=YLIM[0], width=0.85, linewidth=0,
           color=np.where(share >= 100 * threshold, ABOVE, BELOW))
    ax.axhline(100 * threshold, color=pn.BLACK, lw=0.5, ls=(0, (3, 2)))
    ax.text(n + 0.4, 100 * threshold * 1.25, lb.at_least(d["n_above"], n, threshold), ha="right", va="bottom",
            fontsize=style.MIN_PT, color=pn.BLACK)
    ax.set_yscale("log")
    ax.set_ylim(*YLIM)
    ax.yaxis.set_major_locator(FixedLocator(YTICKS))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels([f"{v:g}" for v in YTICKS])
    ax.set_xlim(0.4, n + 0.6)
    ax.set_xticks(xticks)
    ax.set_xticklabels(xticklabels)
    ax.set_ylabel(ylabel, labelpad=1.5)
    ax.set_xlabel(xlabel)
    ax.xaxis.set_label_coords(0.5, -XLABEL_MM / BOX[3])  # same height in both pieces (operator names have subscripts)
    pn.tidy(ax)
    pn.heading(fig, W, H, BOX[0] + BOX[2] / 2, H - 0.3, heading)
    style.save(fig, path, W, H)


def main():
    out = paths.out_dir("figures", "F1")
    d = paths.read_statistics("F1", "operator_usage")
    k = d["n_above"]
    piece(out / "F1d_usage.pdf", d, "dLDS operator usage", lb.USAGE_OF_MASS, lb.ranked("operators"),
          list(range(1, k + 1)), [lb.op(m) for m in d["operator"][:k]])
    try:
        d = paths.read_statistics("F1", "syllable_usage")
    except FileNotFoundError as e:
        print(f"skipped F1c_usage.pdf: {e}")
        return
    piece(out / "F1c_usage.pdf", d, "keypoint-MoSeq syllable usage", lb.USAGE_OF_FRAMES, lb.ranked("syllables"),
          [1, d["n_above"], d["n"]], ["1", str(d["n_above"]), str(d["n"])])


if __name__ == "__main__":
    main()
