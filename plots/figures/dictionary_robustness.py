"""The attack- and mount-specific phases of F_30 and of four re-fitted dictionaries (Supp. Fig. S2), from
out/analyses/robustness.json; one pdf per panel in out/figures/dictionary_robustness/."""

import matplotlib.pyplot as plt

from dlds_release.data import paths
from dlds_release.plotting import labels as lb, panels as pn, style

F30 = r"$\bar{\mathbf{F}}_{30}$"


def head(c):
    """the name of a dictionary: F_30, or the kind and seed of a re-fit"""
    return F30 if c["kind"] == "published" else f"{'all frames' if c['kind'] == 'all_frames' else 'snippets'}, seed {c['seed']}"


def view(rob):
    """F_30 and the drawn re-fits, each phase's numbers (results) joined with its matrix and action prediction (display)"""
    units = {(u["kind"], u["seed"]): u for u in rob["results"]["units"]}
    return dict(xbar=rob["display"]["xbar"], self_px=rob["display"]["self_px"], n_shift=rob["settings"]["n_shift"], cells=[
        dict(kind=d["kind"], seed=d["seed"], **{b: {**units[(d["kind"], d["seed"])][b], **d[b]} for b in ("attack", "mount")})
        for d in rob["display"]["drawn"]])


def phase_scale(st):
    """the mean pose in page px and one box around every drawn phase (attack and mount), so that both panels share one scale"""
    every = [c[b] for c in st["cells"] for b in ("attack", "mount")]
    mean_xy = pn.prediction_cells(every, st["self_px"], st["xbar"])
    return mean_xy, pn.prediction_box(every, mean_xy)


def draw_phase(ax_matrix, ax_cell, d, mean_xy, box, row_labels=False):
    """one phase: its operator matrix (phase made positive, own symmetric scale) on ax_matrix, its action prediction on ax_cell"""
    pn.operator_matrix(ax_matrix, d["F"], row_labels=row_labels)
    pn.draw_prediction(ax_cell, d, mean_xy, box)


def main():
    st = view(paths.read_result("robustness"))
    out = paths.out_dir("figures", "dictionary_robustness")
    mean_xy, box = phase_scale(st)
    floor = 1 / (st["n_shift"] + 1)
    for b in ("attack", "mount"):
        fig, axes = plt.subplots(2, len(st["cells"]), figsize=(13, 7), height_ratios=(1, 1.15), layout="constrained")
        for j, c in enumerate(st["cells"]):
            d = c[b]
            draw_phase(axes[0, j], axes[1, j], d, mean_xy, box, row_labels=(j == 0))
            axes[0, j].set_title(f"{head(c)}\n{lb.phase(d['op'], d['sign'])}: {b} {lb.fold(d['enrichment'])}\nnull mean "
                                 f"{lb.fold(d['null_mean'])}, {lb.p_label(d['p'], floor)}")
            axes[1, j].text(0.5, -0.11, f"{lb.cos(d['cos'])}\n{lb.share(d['cover'], f'of near {b} frames')}",
                            transform=axes[1, j].transAxes, ha="center", va="top")
        fig.legend(handles=pn.prediction_key(), loc="outside lower center", ncol=3, frameon=False)
        fig.suptitle(f"{b}-specific phase of {F30} and of four re-fitted dictionaries: operator matrix (own colour scale), near-frame {b} "
                     f"enrichment\nagainst its circular-shift null; action prediction on the phase's mean pose (one scale for every cell)")
        style.save_panel(fig, out / f"{b}_phases.pdf")


if __name__ == "__main__":
    main()
