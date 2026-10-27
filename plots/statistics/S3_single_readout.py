"""Supp. Fig. S3: the read-out of the three single-mouse operators against the measured pose, and its circular-shift test.

For f_14 (one leading real eigenvalue) and f_2, f_6 (two leading real eigenvalues of opposite sign, turns): d_pred from the leading
eigenvector(s) of the 16 x 16 operator, d_emp of each phase (c exactly non-zero; frames.THRESHOLD) on the produced frame minus the
mean input pose, V1 = |cos(d_pred, d_emp)| per phase against 1,000 per-session circular shifts of the coefficient with the whole
read-out recomputed in every replicate (seed 0), and the leading-plane display data: all through readout.summary, as Supp. Fig. S4.
f_14 is positive on 99% of frames (above frames.MAX_FRAC), so its phase mean is the mean pose and it is not tested.

Replaces the working-tree recompute_single_geometry_matched_null.py (contrast statistic, 100,000 replicates, input frame) and
make_supp_single_geometry_dyadic_style.py (user 2026-10-26: per-phase statistic as the dyadic read-outs, produced frame,
1,000 replicates, exact non-zero).  Writes out/statistics/S3/single_readout.json.
"""

import numpy as np

from dlds_release.data import frames, paths, single as sm

from dlds_release.methods import nulls, readout


def main():
    tr = sm.transitions()
    C, F = sm.pooled_coefficients(), sm.dictionary()
    res = {}
    for op in sm.OPERATORS:
        entry, _ = readout.summary(F[op], sm.READOUT_KIND[op], C[op], tr.XI, tr.XO, tr.valid, tr.bounds, frames.THRESHOLD)
        entry["op"] = op
        for tag, t in entry["tests"].items():
            null = np.asarray(t["null"])
            print(f"f_{op}{tag}: |cos| {t['obs']:.4f} (angle {np.degrees(np.arccos(t['obs'])):.1f} deg), null {null.mean():.3f}"
                  f" +/- {null.std(ddof=1):.3f}, p {t['p']:.4f}, z {t['z']:.1f}, n {t['n']:,}")
        pl = entry["plane"]
        print(f"f_{op}: on {entry['frac']['+']:.1%} (+) / {entry['frac']['-']:.1%} (-) of frames; "
              + "; ".join(f"{k} angle {v['angle_deg']:.1f} in plane {v['in_plane']:.2f} |d| {v['norm']:.3f}" for k, v in pl["phases"].items())
              + f"; r(|c|, |proj|) {pl['corr_absc_absproj']:.2f}")
        res[f"f_{op}"] = entry
    paths.write_statistics("S3", "single_readout", dict(threshold=frames.THRESHOLD, frame=frames.POSE_FRAME, n_shift=nulls.N_SHIFT,
                                                     seed=nulls.SEED, min_frames=frames.MIN_FRAMES, max_frac=frames.MAX_FRAC,
                                                     operators=res))


if __name__ == "__main__":
    main()
