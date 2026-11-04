"""f_9+ and f_15+ on the near frames by the intruder's relative heading (Supp. Fig. S4), from out/analyses/social.json; one pdf per
panel in out/figures/headings/."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from dlds_release.data import paths
from dlds_release.plotting import labels as lb, panels as pn, skeleton as sk, style


def view(S):
    """the positive social phases by heading, each group with its dots and enrichment"""
    R, dots = S["results"], S["display"]["dots"]
    headings = {}
    for k in ("f_9+", "f_15+"):
        h = R["headings"][k]
        b = h["drawn_label"]
        headings[k] = dict(op=h["op"], sign=1, label=S["settings"]["labels"][b], n=h["n"], fold_phase=R["enrichment"][k]["near"]["enrichment"][b],
                           groups=[dict(g, fold=g["folds"][b], label_folds=g["folds"], dots=dots[k][i]) for i, g in enumerate(h["groups"])])
    return dict(headings=headings)


def heading_limits(st, pad=25.0):
    """one page-px box around the mean shapes of every heading group of f_9+ and f_15+"""
    pts = np.vstack([sk.to_page(np.asarray(g[k])) for hd in st["headings"].values() for g in hd["groups"] for k in ("resident", "intruder")])
    (xmin, ymin), (xmax, ymax) = pts.min(0) - pad, pts.max(0) + pad
    return xmin, xmax, ymin, ymax


def draw_heading_group(ax, g, lim):
    """one heading group in the resident's frame: the intruder's centre on each frame and both mean shapes, in the box lim"""
    pn.two_animal_cell(ax, sk.to_page(np.asarray(g["resident"])), [(sk.to_page(np.asarray(g["intruder"])), sk.INTRUDER, False)],
                       lim, dots=sk.points_to_page(np.asarray(g["dots"])))


def heading_key():
    """legend handles of a heading group (draw_heading_group)"""
    return [Line2D([], [], color=sk.RESIDENT, marker="o", ms=3, label="resident, mean shape"),
            Line2D([], [], color=sk.INTRUDER, marker="o", ms=3, label="intruder, mean shape"),
            Line2D([], [], color=sk.INTRUDER_DOT, ls="", marker="o", ms=3, label="intruder centre on each frame")]


def main():
    st = view(paths.read_result("social"))
    out = paths.out_dir("figures", "headings")

    lim = heading_limits(st)
    for key, name in (("f_9+", "f9_plus_by_heading"), ("f_15+", "f15_plus_by_heading")):
        hd = st["headings"][key]
        phase = lb.phase(hd["op"], hd["sign"])
        fig, axes = plt.subplots(1, len(hd["groups"]), figsize=(9.5, 4.2), layout="constrained")
        for ax, g in zip(axes, hd["groups"]):
            draw_heading_group(ax, g, lim)
            ax.set_title(f"{g['name']}\n{lb.share(g['share'], f'of {phase}')}\n{lb.R(g['position_R'], of='bearing')}\n"
                         f"{hd['label']} enrichment {lb.fold(g['fold'])}")
        fig.legend(handles=heading_key(), loc="outside lower center", ncol=3, frameon=False)
        fig.suptitle(f"{phase} on the {hd['n']:,} near frames, by the intruder's relative heading\n(resident's frame, facing up; "
                     f"{hd['label']} enrichment of {phase} {lb.fold(hd['fold_phase'])})")
        style.save_panel(fig, out / f"{name}.pdf")


if __name__ == "__main__":
    main()
