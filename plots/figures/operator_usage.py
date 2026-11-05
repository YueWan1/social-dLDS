"""The share of the coefficient mass each operator carries, ranked (Fig 1d for the single mouse; a release figure for the dyadic
dictionary), from out/analyses/<dataset>/dictionary.json; out/figures/operator_usage/<dataset>/usage.pdf."""

import matplotlib.pyplot as plt
import numpy as np

from dlds_release.data import paths, single
from dlds_release.plotting import labels as lb, panels as pn, style


def draw_usage(ax, activation, threshold=single.USAGE_MIN):
    order = activation["usage_order"]
    share = np.array(activation["usage"])[[sorted(order).index(m) for m in order]]  # usage is in slot order, the ranking in names
    ax.bar(range(len(order)), share, color=[pn.BLACK if s >= threshold else "#b0b0b0" for s in share], width=0.75)
    ax.axhline(threshold, color=pn.BLACK, lw=0.6, ls=(0, (2, 2)))
    ax.set_yscale("log")
    ax.set_xticks(range(len(order)), [lb.op(m) for m in order], rotation=90)
    ax.set_ylabel("share of the coefficient mass")
    pn.despine(ax)


def main():
    for ds in ("dyadic", "single"):
        act = paths.read_result(f"{ds}/dictionary")["results"]["activation"]
        fig, ax = plt.subplots(figsize=(6, 3.4), layout="constrained")
        draw_usage(ax, act)
        ax.set_title(f"{ds}: the share of the pooled |c| of each operator, ranked; dashed, {single.USAGE_MIN:.1%} of the mass")
        style.save_panel(fig, paths.out_dir("figures", "operator_usage", ds) / "usage.pdf")


if __name__ == "__main__":
    main()
