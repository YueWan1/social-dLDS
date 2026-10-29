"""The 15 dyadic operators of the published dictionary F_30 (out/analyses/operators.json, analyses/operators.py: results "operators",
display "matrices").  A release figure, not in the paper.  One file, in out/figures/operator_dictionary/:

  operators.pdf   one 27 x 27 matrix per operator (rows: the target block at t + 1; columns: the source block at t; SELF, DIST, DIRC
                  separated by thin lines; DIRC, two columns, is the narrow strip at the right) on one symmetric colour scale, the
                  99.5th percentile of |entry| over all 15 operators; above each, the operator, its family (f_7 and f_8 are read with
                  their partners f_4 and f_15) and the share of present transitions on which it is active
"""

import matplotlib.pyplot as plt
import numpy as np

from dlds_release.data import paths
from dlds_release.plotting import labels as lb, panels as pn, style


def view(G):
    """each operator's results with its matrix (display)"""
    return {k: dict(e, matrix=G["display"]["matrices"][k]) for k, e in G["results"]["operators"].items()}


def family(e):
    """an operator's family; f_7 and f_8 named by the partner they are read with"""
    m = e["op"]
    return f"{lb.op({7: 4, 8: 15}[m])} partner" if m in (7, 8) else e["family"]


# ---- the data of each panel ----------------------------------------------------------------------------------------------------
def colour_limit(st):
    """the one colour scale of every matrix: the 99.5th percentile of |entry| over all operators (larger entries saturate)"""
    return float(np.percentile(np.abs(np.concatenate([np.ravel(e["matrix"]) for e in st.values()])), 99.5))


def draw_operator(ax, e, vmax, row_labels=False):
    """one operator's matrix on -vmax..vmax (RdBu_r) with its block edges; SELF / DIST / DIRC named when row_labels; returns the
    image, for a colour bar"""
    return pn.operator_matrix(ax, e["matrix"], vmax=vmax, row_labels=row_labels)


# ---- the release panel ---------------------------------------------------------------------------------------------------------
def main():
    st = view(paths.read_result("operators"))
    vmax = colour_limit(st)
    fig, axes = plt.subplots(3, 5, figsize=(12, 8.6), layout="constrained")
    for i, (ax, e) in enumerate(zip(axes.flat, st.values())):
        r, c = divmod(i, 5)
        im = draw_operator(ax, e, vmax, row_labels=(c == 0))
        ax.set_title(f"{lb.op(e['op'])}, {family(e)}\nactive on {e['active']:.1%}")
        if r == 2:
            ax.set_xticks([6.5, 19], ["SELF", "DIST"])  # DIRC, two columns, is the narrow strip at the right
            ax.tick_params(axis="x", length=0)
    fig.supxlabel("columns: the source block at $t$ (DIRC, two columns, is the narrow strip at the right)")
    fig.supylabel("rows: the target block at $t+1$")
    cb = fig.colorbar(im, ax=axes, ticks=[-vmax, 0, vmax], shrink=0.5, label="matrix entry (ends: 99.5th percentile of |entry|)")
    cb.ax.set_yticklabels([f"{-vmax:.2f}".replace("-", lb.MINUS), "0", f"{vmax:.2f}"])
    fig.suptitle(r"the 15 operators of $\bar{\mathbf{F}}_{30}$, one colour scale; above each, its family and the share of present "
                 "transitions on which it is active")
    style.save_panel(fig, paths.out_dir("figures", "operator_dictionary") / "operators.pdf")


if __name__ == "__main__":
    main()
