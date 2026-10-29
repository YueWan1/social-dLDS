"""Dictionary robustness: the attack- and mount-specific phases of F_30 and of four re-fitted dictionaries
(out/analyses/robustness.json, analyses/robustness.py: each phase's numbers from results "units", its matrix and action prediction from
display "drawn").  One file per panel, in out/figures/dictionary_robustness/:

  attack_phases.pdf   per dictionary (columns), the operator matrix of its attack-specific phase (phase made positive, each matrix on
                      its own symmetric scale) with the phase's near-frame attack enrichment, the mean of its circular-shift null and
                      p; below, the phase's mean pose with the measured deviation (red) and the SELF-row prediction (green), |cos|
                      between them and the share of the near attack frames on the phase
  mount_phases.pdf    the same for mount

The prediction cells of both panels share one scale.  The recurrence counts over the 14 re-fits (forward hold, bend, gate, compass,
attack, mount) are in results "counts" and go into the caption.

The draw_* functions draw the data of a panel on an axes and are shared with the print layout of the paper's figure (kept by the
authors, not in the release); everything else here is the plain layout of this release.
"""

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


# ---- the data of each panel ----------------------------------------------------------------------------------------------------
def phase_scale(st):
    """the prediction cells of every drawn phase (attack and mount) in page px, and one box that holds them all, so that both
    panels share one scale; returns the mean pose in page px and the box"""
    every = [c[b] for c in st["cells"] for b in ("attack", "mount")]
    mean_xy = pn.prediction_cells(every, st["self_px"], st["xbar"])
    return mean_xy, pn.prediction_box(every, mean_xy)


def draw_phase(ax_matrix, ax_cell, d, mean_xy, box, row_labels=False):
    """one dictionary's phase: its operator matrix (phase made positive, own symmetric scale; SELF / DIST / DIRC named when
    row_labels) on ax_matrix, its action prediction on the phase's mean pose on ax_cell (after phase_scale)"""
    pn.operator_matrix(ax_matrix, d["F"], row_labels=row_labels)
    pn.draw_prediction(ax_cell, d, mean_xy, box)


# ---- the release panels --------------------------------------------------------------------------------------------------------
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
