"""Supp. Fig. S4, the dyadic pose read-outs against the measured pose, as three pieces at their printed size, one column per operator
(f_2, f_3, f_6, f_9, f_15), drawn with the same pieces as Supp. Fig. S3 (readout_pieces.py):

  S4a.pdf   130.7 x 35 mm   the spectrum of the read-out block: eigenvalues of SELF<-SELF (f_2, f_3, f_6) or singular values of the
                            SELF output row (f_9, f_15), the values the prediction uses in green; for the rows, sigma_1 and the
                            share of the row's output on its active frames along u_1
  S4b.pdf   130.7 x 47 mm   the active frames in the leading plane coloured by c, with v_1, v_2 (f_2, f_6), d_pred and d_emp of each
                            phase; below, the in-plane share of each d_emp and r(|c|, |proj|)
  S4c.pdf   130.7 x 50 mm   per phase (top +c, bottom -c), |cos(d_pred, d_emp)| against 1,000 per-session circular shifts

Reads out/statistics/S4/dyadic_readout.json (plots/statistics/S4_dyadic_readout.py).  Writes out/figures/S4/.
"""

import json

from dlds_release import paths
from dlds_release.plotting import panels as pn, readout_pieces as rp

OPS = [("f_2", 2), ("f_3", 3), ("f_6", 6), ("f_9", 9), ("f_15", 15)]
COLS = rp.Columns(x0=9.5, size=19.5, gap=5.6)


def main():
    st = json.loads((paths.out_dir("statistics", "S4") / "dyadic_readout.json").read_text())
    out = paths.out_dir("figures", "S4")
    rp.spectra(st["operators"], OPS, COLS, out / "S4a.pdf", "a", "spectrum of the read-out block")
    rp.planes(st["operators"], OPS, COLS, out / "S4b.pdf", "b", "active frames in the leading plane", H=47.0, y=17.0, key_x=37.0)
    rp.nulls(st["operators"], OPS, COLS, out / "S4c.pdf", "c", "read-out against 1,000 per-session circular shifts", st["n_shift"])
    pn.preview(out / "S4_preview.pdf", [(35, [(out / "S4a.pdf", 0)]), (47, [(out / "S4b.pdf", 0)]), (50, [(out / "S4c.pdf", 0)])])


if __name__ == "__main__":
    main()
