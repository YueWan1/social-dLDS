"""Supp. Fig. S4 (and the read-out values of Fig 4e, Results and Supp. Note S3): the pose read-out of the five dyadic operators that
act on the resident's pose, against the measured pose, and its circular-shift test.

Operators and prediction (Eq. core_dpred, readout.py):
  f_2, f_6   two leading real eigenvalues of opposite sign of the 14 x 14 SELF<-SELF block     'eig2'   d = unit(s1 v1 + s2 v2)
  f_3        one leading real eigenvalue of SELF<-SELF                                         'eig1'   d = s1 v1
  f_9, f_15  the SELF output row f[SELF, SELF+DIST] (14 x 25), its leading left singular vector  'row'    d = s1 u1

Frames (dyadic.transitions; frames.THRESHOLD, POSE_FRAME): present transitions; a phase is on when its coefficient is exactly
non-zero with that sign (user 2026-10-26, the same for every read-out in the paper); the pose is read on the produced frame x_{t+1};
d_emp = phase mean minus the mean input pose over present transitions.  V1 = |cos(d_pred, d_emp)| per phase with at least 500
frames, tested against 1,000 per-session circular shifts of c with the read-out (signs included) recomputed in every replicate
(seed 0).  Everything the figure draws comes from readout.summary, as for Supp. Fig. S3.

Spectra (panel a): the eigenvalues of SELF<-SELF for f_2, f_3, f_6; the singular values of the SELF output row for f_9, f_15, with
the share of the row's output on its active frames that lies along u_1 (operators.output_share; replaces sigma_1^2 / sum sigma^2,
user 2026-10-26).  The same share is computed for the DIRC output row f[DIRC, SELF+DIST] (2 x 25), quoted in result_7.
Leading plane (panel b): readout.plane.

For Supp. Note S3 (not drawn): for each phase of f_2 and f_6, the measured deviation in px (dyadic.self_px) on the phase's mean pose,
and how well a rigid rotation about the neck, or about a free pivot, explains it (operators.rigid_rotation); for f_9 and f_15,
cos(d_emp+, d_emp-) in the normalised space.  Ported from dLDS/pyscripts/diag_action_validation_numbers_present.py (which read the
bends with |c| >= 0.05 on x_t).

Replaces the working-tree make_supp_dyadic_readout_v5.py (|c| > 0.05, input frame for the clouds, sigma_1^2 / sum sigma^2, the
DIRC<-DIST level-form panel d, deleted by the user 2026-10-26).  Writes out/statistics/S4/dyadic_readout.json.
"""

import json

import numpy as np

from dlds_release import dyadic as dy, frames, nulls, operators as op, paths, readout
from dlds_release.geometry import to_page, unit
from dlds_release.features import SELF_PARTS

OPERATORS = {2: "eig2", 3: "eig1", 6: "eig2", 9: "row", 15: "row"}


def block(F, m, kind):
    return F[m - 1][dy.SELF, dy.SELF] if kind != "row" else F[m - 1][dy.SELF, dy.INPUT]


def main():
    tr = dy.transitions()
    F, C = dy.dictionary(), dy.pooled_coefficients()
    thr, frame = frames.THRESHOLD, frames.POSE_FRAME
    res = {}
    for m, kind in OPERATORS.items():
        B, c = block(F, m, kind), C[m - 1]
        entry, ro = readout.summary(B, kind, c, tr.XI, tr.XO, tr.present, tr.bounds, thr, frame,
                                    X_in=tr.X27[dy.INPUT] if kind == "row" else None)
        entry["op"] = m
        if kind == "row":
            entry["output_share_dirc"] = op.output_share(F[m - 1][dy.DIRC, dy.INPUT], c, tr.X27[dy.INPUT], tr.present, thr)
            entry["sigma1_sq_share"] = float(entry["singular_values"][0] ** 2 / np.sum(np.square(entry["singular_values"])))
            entry["cos_dpos_dneg"] = float(unit(ro["+"]["d_emp"]) @ unit(ro["-"]["d_emp"]))
        elif m in (2, 6):
            K = dy.self_px()
            entry["rotation"] = {tag: op.rigid_rotation(to_page(K * ro[tag]["mean"]), to_page(K * ro[tag]["d_emp"]))
                                 for tag in ("+", "-")}
        for tag, t in entry["tests"].items():
            null = np.asarray(t["null"])
            print(f"f_{m}{tag}: |cos| {t['obs']:.3f} (angle {np.degrees(np.arccos(t['obs'])):.1f} deg), null {null.mean():.3f} +/- "
                  f"{null.std(ddof=1):.3f} (95th {np.percentile(null, 95):.3f}), p {t['p']:.4f}, z {t['z']:.1f}, n {t['n']:,}")
        pl = entry["plane"]
        print(f"f_{m}: " + "; ".join(f"{k} angle {v['angle_deg']:.1f} in plane {v['in_plane']:.2f} |d| {v['norm']:.3f}"
                                     for k, v in pl["phases"].items()) + f"; r(|c|, |proj|) {pl['corr_absc_absproj']:.2f}"
              + (f"; output share SELF {entry['output_share']:.3f} DIRC {entry['output_share_dirc']:.3f}"
                 f" (sigma1^2 share {entry['sigma1_sq_share']:.3f}); cos(d+, d-) {entry['cos_dpos_dneg']:+.2f}" if kind == "row" else
                 "; leading eigenvalues " + ", ".join(f"{z.real:+.3f}{z.imag:+.3f}i" for z in ro["values"][:3])))
        for tag, r in entry.get("rotation", {}).items():
            print(f"  f_{m}{tag}: neck {r['pivot_px']:.1f} px of largest {r['largest_px']:.1f} px ({SELF_PARTS[r['largest']]}); rotation about the "
                  f"neck R2 {r['r2_pivot']:.2f} ({r['angle_deg']:+.1f} deg, + = toward the left); free pivot R2 {r['r2_free']:.2f}")
        res[f"f_{m}"] = entry
    out = paths.out_dir("statistics", "S4") / "dyadic_readout.json"
    out.write_text(json.dumps(dict(threshold=thr, frame=frame, n_shift=nulls.N_SHIFT, seed=nulls.SEED, min_frames=frames.MIN_FRAMES,
                                   max_frac=frames.MAX_FRAC, operators=res)))
    print("wrote", out)


if __name__ == "__main__":
    main()
