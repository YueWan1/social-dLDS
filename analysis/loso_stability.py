"""Check that the released dyadic dictionary F_30 is the consensus of LOSO folds 001-030 (Methods, Decomposed linear dynamical
system): each fold's operators sign-aligned to fold 001 (an operator may flip sign with its coefficients), then averaged.

The LOSO directory now holds 69 folds (001-070 without 036); only the first 30 make up F_30, so they are named explicitly (the
August version globbed every fold and stopped reproducing once the other 39 were written).  The old Supp. Fig. S5 table (per-fold
cosines) is no longer written: that figure is gone.  To be replaced by julia/drivers/consensus.jl.
"""

import numpy as np

from dlds_release.paths import ROOT, dyadic_dictionary, require

LOSO_DIR = (ROOT / "dLDS/results/loso_feature27_kp1p0_pose0p5"
            / "M15_l1_0.4_smooth_0.15_Flr_2.0_FlrDecay_0.997_decorr_0.1_D27_iter300_snips350")
FOLDS = range(1, 31)


def sign_align(folds):
    """Align each fold to the first under the operator sign ambiguity."""
    ref = folds[0]
    out = folds.copy()
    for f in range(len(out)):
        for k in range(out.shape[1]):
            if np.sum(out[f, k] * ref[k]) < 0:
                out[f, k] *= -1
    return out


def main():
    paths = [require(LOSO_DIR / f"fold_test{i:03d}" / "Fs.npy", "dyadic_loso_analysis") for i in FOLDS]
    folds = sign_align(np.array([np.load(p) for p in paths]))
    consensus = folds.mean(0)
    released = np.load(dyadic_dictionary())
    max_diff = float(np.abs(released - consensus).max())
    print(f"folds {FOLDS[0]:03d}-{FOLDS[-1]:03d}: released F_30 vs recomputed consensus, max |diff| = {max_diff:.2e} "
          f"({'reproduces' if max_diff < 1e-12 else 'DOES NOT REPRODUCE'})")


if __name__ == "__main__":
    main()
