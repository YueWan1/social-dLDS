"""Supp. Fig. S2, the attack- and mount-specific phases of F_30 and of four re-fitted dictionaries, as two pieces at their printed size:

  S2a.pdf   130.7 x 54 mm   attack: per dictionary, the operator matrix (phase made positive) with the near-frame enrichment and the
                            mean of its circular-shift null; below, the phase's mean pose with the measured deviation (red) and the
                            SELF-row prediction (green), |cos| between them and the share of the near attack frames on the phase
  S2b.pdf   130.7 x 54 mm   the same for mount

The recurrence counts over the 14 re-fits (forward hold, bend, gate, compass, attack, mount) go into the caption; they are in
out/statistics/S2/dictionary_robustness.json ("counts").  Writes out/figures/S2/.
"""

import json

from dlds_release import dyadic as dy, paths
from dlds_release.plotting import labels as lb, panels as pn, style

F30 = r"$\bar{\mathbf{F}}_{30}$"


def head(c):
    return F30 if c["kind"] == "published" else f"{'all frames' if c['kind'] == 'all_frames' else 'snippets'}, seed {c['seed']}"


def piece(st, behaviour, letter, heading, out, name):
    W, H = style.TEXTWIDTH_MM, 54.0
    fig = style.figure(W, H)
    pn.letter(fig, W, H, 0.5, H - 0.3, letter)
    pn.heading(fig, W, H, 8.0 + 5 * 24.6 / 2, H - 0.6, heading)
    every = [c[b] for c in st["cells"] for b in ("attack", "mount")]
    mean_xy = pn.readout_cells(every, dy.self_px(), st["xbar"])
    box = pn.readout_box(every, mean_xy)  # one scale for both pieces
    col_w, x0, m = 24.6, 8.0, 18.5
    for j, c in enumerate(st["cells"]):
        d = c[behaviour]
        xc = x0 + j * col_w
        axm = pn.axes_mm(fig, W, H, xc + (col_w - m) / 2 - 1.0, 23.0, m, m)
        pn.operator_matrix(axm, d["F"], row_labels=(j == 0))
        axm.set_title(f"{head(c)}\n{lb.phase(d['op'], d['sign'])} {lb.fold(d['enrichment'])}, null {lb.fold(d['null_mean'])}",
                      fontsize=style.MIN_PT, pad=1.5, linespacing=1.15)
        axs = pn.axes_mm(fig, W, H, xc, 5.6, col_w - 2.0, 16.5)
        pn.draw_readout(axs, d, mean_xy, box)
        xt = xc + (col_w - 2.0) / 2
        pn.text(fig, W, H, xt, 4.6, lb.cos(d["cos"]), ha="center", va="top")
        pn.text(fig, W, H, xt, 2.1, lb.share(d["cover"], f"of {behaviour}"), ha="center", va="top")
    style.save(fig, out / name, W, H)


def main():
    st = json.loads((paths.out_dir("statistics", "S2") / "dictionary_robustness.json").read_text())
    out = paths.out_dir("figures", "S2")
    piece(st, "attack", "a", f"attack-specific phase of {F30} and of four re-fitted dictionaries", out, "S2a.pdf")
    piece(st, "mount", "b", "mount-specific phase of the same dictionaries", out, "S2b.pdf")
    pn.preview(out / "S2_preview.pdf", [(54, [(out / "S2a.pdf", 0)]), (54, [(out / "S2b.pdf", 0)])])


if __name__ == "__main__":
    main()
