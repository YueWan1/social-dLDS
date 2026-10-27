"""Supp. Fig. S1d (right): is f_8 part of f_15's unit?  In each of the 14 re-fitted dictionaries (Supp. Fig. S2), take the
operator j whose |c| time course best matches |c_15| and compare its correlation with |c_15| alone, with |c_15| + |c_8|, and
with |c_15| plus the best of the other 13 canonical operators.  Present transitions only, Pearson r over the pooled frames of
the 69 sessions.  No behaviour labels are used.

Ported from the working-tree dLDS/pyscripts/diag_f8_vs_f15_refits.py (merge check), which used seven re-fits.
Writes out/statistics/S1/refit_f8_f15.json.
"""

import json

import numpy as np

from dlds_release import dyadic as dy, paths

I8, I15 = 7, 14  # f_8, f_15


def zscore_rows(X, mask):
    X = X[:, mask] - X[:, mask].mean(1, keepdims=True)
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def main():
    tr = dy.transitions()
    A = np.abs(dy.pooled_coefficients())
    PR = tr.present
    Ac = zscore_rows(A, PR)
    A15 = A[I15][PR]
    rows = []
    for kind, seed, rel in dy.REFITS:
        Br = zscore_rows(np.abs(dy.pooled_coefficients(dy.refit_dir(rel))), PR)
        RF = Ac @ Br.T  # canonical operator x re-fit operator, r(|c|, |c|)
        j = int(RF[I15].argmax())
        y = Br[j]

        def r_with(x):
            x = x - x.mean()
            return float(x @ y / np.linalg.norm(x))

        gain = {k: r_with(A15 + A[k][PR]) for k in range(15) if k != I15}
        others = sorted((k for k in gain if k != I8), key=lambda k: -gain[k])
        rows.append(dict(kind=kind, seed=seed, j15=j + 1, r15=float(RF[I15, j]), r8=float(RF[I8, j]), r15_8=gain[I8],
                         best_other=others[0] + 1, r15_best_other=gain[others[0]],
                         f8_rank=1 + sorted(gain, key=lambda k: -gain[k]).index(I8)))
        print(f"{kind:<10} seed {seed:>2}: j = f_{j + 1:<3} r(|c15|) {RF[I15, j]:.3f}  r(|c15|+|c8|) {gain[I8]:.3f}  "
              f"best other f_{others[0] + 1} {gain[others[0]]:.3f}  f_8 rank {rows[-1]['f8_rank']}/14")
    out = paths.out_dir("statistics", "S1") / "refit_f8_f15.json"
    out.write_text(json.dumps(dict(n_present=int(PR.sum()), n_transitions=int(PR.size), refits=rows), indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
