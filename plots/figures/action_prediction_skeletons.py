"""The action prediction of both phases of each pose operator, from out/analyses/<dataset>/action_prediction.json: the single-mouse
cells are Fig 2b, the dyadic f_2, f_3 and f_6 cells Fig 4e (one pdf in out/figures/action_prediction_skeletons/<dataset>/)."""

import matplotlib.pyplot as plt
import numpy as np

from dlds_release.data import paths
from dlds_release.plotting import labels as lb, panels as pn, skeleton as sk, style

DATASETS = ("dyadic", "single")

READ_FROM = {"eig2": r"SELF$\leftarrow$SELF, $\mathbfit{v}_1$, $\mathbfit{v}_2$", "eig1": r"SELF$\leftarrow$SELF, $\mathbfit{v}_1$",
             "row": r"SELF row, $\mathbfit{u}_1$"}


def view(G):
    ops, tests = G["results"]["operators"], G["tests"]["circular_shift"]
    return [dict(c, op=e["op"], sign=t, **({"p": tests[k][t]["p"]} if c["tested"] else {})) for k, e in ops.items() for t, c in e["phases"].items()]


def cell_scale(cells, G):
    """puts the cells in page px; returns the mean pose in page px and one square box around the tested cells (one scale)"""
    mean_xy = pn.prediction_cells(cells, np.asarray(G["display"]["self_px"]), G["display"]["xbar"])
    hx, y_bot, y_top = pn.prediction_box([c for c in cells if c["tested"]], mean_xy)
    half = max(hx, -y_bot, y_top)
    return mean_xy, (half, -half, half)


def draw_cell(ax, c, mean_xy, box, body=sk.RESIDENT_BODY):
    pn.draw_prediction(ax, c, mean_xy, box, body)
    for a in ax.get_children():
        a.set_clip_on(True)


def draw(ds):
    G = paths.read_result(f"{ds}/action_prediction")
    cells = view(G)
    mean_xy, box = cell_scale(cells, G)
    by_phase = {(c["op"], c["sign"]): c for c in cells}
    ops = G["results"]["operators"]
    floor = 1 / (G["settings"]["n_shift"] + 1)
    fig, axes = plt.subplots(2, len(ops), figsize=(12, 7.4), layout="constrained")
    for col, e in zip(axes.T, ops.values()):
        for ax, sign in zip(col, ("+", "-")):
            c = by_phase.get((e["op"], sign))
            title = lb.phase(e["op"], sign)
            ax.set_title(f"{lb.op(e['op'])}: {READ_FROM[e['kind']]}\n{title}" if sign == "+" else title)
            if c is None:
                ax.set_axis_off()
                ax.text(0.5, 0.5, lb.not_tested(), transform=ax.transAxes, ha="center", va="center")
                continue
            draw_cell(ax, c, mean_xy, box, sk.BODIES[ds])
            test = lb.p_label(c["p"], floor) if c["tested"] else "not tested"
            ax.text(0.5, -0.03, f"{lb.cos(c['cos'])}\n{test}\n{c['n']:,} frames", transform=ax.transAxes, ha="center", va="top")
    fig.legend(handles=pn.prediction_key(), loc="outside lower center", ncol=3, frameon=False)
    animal = "resident" if ds == "dyadic" else "mouse"
    fig.suptitle(f"action prediction of both phases of each operator that acts on the {animal}'s pose ({animal}'s frame, facing up; one scale)")
    style.save_panel(fig, paths.out_dir("figures", "action_prediction_skeletons", ds) / "phases.pdf")


def main():
    for ds in DATASETS:
        draw(ds)


if __name__ == "__main__":
    main()
