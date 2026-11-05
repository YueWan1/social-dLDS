"""The 15 operators of each dataset's dictionary on one colour scale, from out/analyses/<dataset>/dictionary.json; a release figure,
not in the paper (one pdf in out/figures/operator_dictionary/<dataset>/)."""

import matplotlib.pyplot as plt
import numpy as np

from dlds_release.data import paths
from dlds_release.plotting import labels as lb, panels as pn, style


def view(G):
    return {k: dict(e, matrix=G["display"]["matrices"][k]) for k, e in G["results"]["operators"].items()}


TITLE = {"dyadic": r"the 15 operators of $\bar{\mathbf{F}}_{30}$", "single": "the 15 single-mouse operators"}


def family(e):
    return f"{lb.op(e['partner'])} partner" if e.get("partner") else e["family"]


def colour_limit(st):
    return float(np.percentile(np.abs(np.concatenate([np.ravel(e["matrix"]) for e in st.values()])), 99.5))


def draw_operator(ax, e, vmax, row_labels=False):
    return pn.operator_matrix(ax, e["matrix"], vmax=vmax, row_labels=row_labels)


def draw(ds):
    st = view(paths.read_result(f"{ds}/dictionary"))
    vmax = colour_limit(st)
    fig, axes = plt.subplots(3, 5, figsize=(12, 8.6), layout="constrained")
    for i, (ax, e) in enumerate(zip(axes.flat, st.values())):
        r, c = divmod(i, 5)
        im = draw_operator(ax, e, vmax, row_labels=(c == 0))
        ax.set_title(f"{lb.op(e['op'])}, {family(e)}\nactive on {e['active']:.1%}")
        if r == 2 and ds == "dyadic":
            ax.set_xticks([6.5, 19], ["SELF", "DIST"])  # DIRC, two columns, is the narrow strip at the right
            ax.tick_params(axis="x", length=0)
    fig.supxlabel("columns: the source block at $t$ (DIRC, two columns, is the narrow strip at the right)" if ds == "dyadic" else "columns: $t$")
    fig.supylabel("rows: the target block at $t+1$")
    cb = fig.colorbar(im, ax=axes, ticks=[-vmax, 0, vmax], shrink=0.5, label="matrix entry (ends: 99.5th percentile of |entry|)")
    cb.ax.set_yticklabels([f"{-vmax:.2f}".replace("-", lb.MINUS), "0", f"{vmax:.2f}"])
    fig.suptitle(f"{TITLE[ds]}, one colour scale; above each, its family and the share of the transitions on which it is active")
    style.save_panel(fig, paths.out_dir("figures", "operator_dictionary", ds) / "operators.pdf")


def main():
    for ds in ("dyadic", "single"):
        draw(ds)


if __name__ == "__main__":
    main()
