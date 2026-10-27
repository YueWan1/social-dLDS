"""Supp. Fig. S3, the single-mouse read-outs against the measured pose, as two pieces at their printed size, one column per operator
(f_14, f_2, f_6), drawn with the same pieces as Supp. Fig. S4 (readout_pieces.py):

  S3a.pdf   130.7 x 59 mm   the active frames in the leading eigenplane coloured by c, with v_1, v_2, d_pred and d_emp of each phase;
                            below, the in-plane share of each d_emp and r(|c|, |proj|)
  S3b.pdf   130.7 x 50 mm   per phase (top +c, bottom -c), |cos(d_pred, d_emp)| against 1,000 per-session circular shifts

Reads out/statistics/S3/single_readout.json (plots/statistics/S3_single_readout.py).  Writes out/figures/S3/.
"""

import json

from dlds_release import paths
from dlds_release.plotting import panels as pn, readout_pieces as rp

OPS = [("f_14", 14), ("f_2", 2), ("f_6", 6)]
COLS = rp.Columns(x0=11.0, size=31.0, gap=12.5)


def main():
    st = json.loads((paths.out_dir("statistics", "S3") / "single_readout.json").read_text())
    out = paths.out_dir("figures", "S3")
    rp.planes(st["operators"], OPS, COLS, out / "S3a.pdf", "a", "active frames in the leading eigenplane", H=59.0, y=17.5, key_x=40.0)
    rp.nulls(st["operators"], OPS, COLS, out / "S3b.pdf", "b", "read-out against 1,000 per-session circular shifts", st["n_shift"])
    pn.preview(out / "S3_preview.pdf", [(59, [(out / "S3a.pdf", 0)]), (50, [(out / "S3b.pdf", 0)])])


if __name__ == "__main__":
    main()
