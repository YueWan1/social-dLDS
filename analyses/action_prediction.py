"""Analysis: action prediction.  Does each operator that acts on the resident's pose predict how the pose differs when it is
active?  The five pose operators f_2, f_6 (bends), f_3 (hold), f_9 and f_15 (social), each in its two phases (c > 0 and c < 0).

The prediction (Methods, Pose read-out; methods/action_prediction.py) compares two directions in the 14-D SELF space (normalised units):
  d_pred   the predicted action, from the operator matrix: from the part of f_m that maps onto SELF (dyadic.PREDICTION_KIND): f_2 and f_6 the two
           leading eigenvectors of the SELF<-SELF block, d = unit(s1 v1 + s2 v2); f_3 the leading eigenvector, d = s1 v1; f_9 and
           f_15 the leading left singular vector of the SELF output row f[SELF, SELF+DIST], d = s1 u1.  Each sign s_k is set so that
           the direction points along the positive phase's measured deviation; the negative phase is predicted along -d_pred.
  d_emp    the measured action: the mean SELF pose of the phase's transitions (on the produced frame x_{t+1}) minus the mean input pose of
           all present transitions.
  alignment  |cos(d_pred, d_emp)|, per phase: 1 when the measured deviation lies on the predicted axis, near 0 when it is unrelated.
  TEST     the circular-shift null (nulls.py): per-session circular shift of c_m (N = nulls.N_SHIFT, seed nulls.SEED); the phase
           keeps how often and in which runs it is active but loses its timing; in every replicate d_emp is measured on the shifted
           phase and the signs of d_pred are set again, then the alignment is recomputed; upper-tail p = (b + 1)/(N + 1), reported
           with the null mean (no z).  A phase is tested with at least frames.MIN_FRAMES transitions and at most frames.MAX_FRAC.
  Reading the test: a stretch of time picked at random already deviates from the mean pose mostly along the main axes of pose
  variation, and d_pred of f_2 and f_6 lies on the first principal axis of the pose (|cos| 0.91, 0.92), f_3 on the second (0.98),
  f_9 on the third (0.91).  Their null is therefore high (0.83-0.91 for the frequent phases) and the test asks whether the phase
  beats random stretches on an axis they already favour (p reaches its floor, the margin over the null is small); f_15 lies on
  none of the three (null 0.50, 0.16).
Also: the size of each phase's measured action in px (all keypoints, and body and nose) and the head angle (neck -> nose) of its
mean pose; the spectrum of the block the prediction uses (eigenvalues; singular values, the output share along u_1 of the SELF and of the DIRC row on
the active frames); for f_2 and f_6, how well a rotation about the neck (or about a free pivot) explains each phase's deviation in px
(operators.rigid_rotation); for f_9 and f_15, cos between the two phases' deviations; the leading plane of the block with the active
frames in it (ap.plane, display).

Frames: present transitions; active = coefficient exactly non-zero.  Writes out/analyses/action_prediction.json (settings, results,
tests, claims, display).
"""

import numpy as np

from dlds_release.data import dyadic as dy, frames, paths
from dlds_release.methods import action_prediction as ap, angles as ang, nulls, operators as op
from dlds_release.methods.angles import to_page, unit

BLOCK = {"eig1": "SELF<-SELF, leading eigenvector", "eig2": "SELF<-SELF, two leading eigenvectors", "row": "SELF output row, u_1"}
BODY = [0, 1, 6, 7, 8, 9, 10, 11, 12, 13]  # SELF dimensions of nose, neck, hips and tail base (the ears left out)


def main():
    tr = dy.transitions()
    F, C = dy.dictionary(), dy.pooled_coefficients()
    thr, P, n_valid, K = frames.THRESHOLD, tr.present, int(tr.present.sum()), dy.self_px()
    results, tests, plane, null_display, claims = {}, {}, {}, {}, []
    for m, kind in dy.PREDICTION_KIND.items():
        key, B, c = f"f_{m}", dy.prediction_block(F[m - 1], kind), C[m - 1]
        ph = ap.phases(B, kind, c, tr.XI, tr.XO, P, thr)
        testable = ap.testable(ph, n_valid)
        shift = ap.circular_shift_test(B, kind, c, tr.XI, tr.XO, P, tr.bounds, thr, min_frames=frames.MIN_FRAMES) if testable else {}
        e = dict(op=m, kind=kind, block=BLOCK[kind], d_pred=ph["d_pred"].tolist(), n={t: ph[t]["n"] for t in ("+", "-")},
                 frac={t: ph[t]["n"] / n_valid for t in ("+", "-")}, phases={},
                 **ap.spectrum(B, kind, ph, c, tr.X27[dy.INPUT] if kind == "row" else None, P, thr))
        if kind == "row":
            e["output_share_dirc"] = op.output_share(F[m - 1][dy.DIRC, dy.INPUT], c, tr.X27[dy.INPUT], P, thr)
            e["cos_dpos_dneg"] = float(unit(ph["+"]["d_emp"]) @ unit(ph["-"]["d_emp"]))
        if m in (2, 6):
            e["rotation"] = {t: op.rigid_rotation(to_page(K * ph[t]["mean"]), to_page(K * ph[t]["d_emp"])) for t in ("+", "-")}
        tests[key], null_display[key] = {}, {}
        for tag, sign in (("+", 1), ("-", -1)):
            p = ph[tag]
            if p["n"] == 0:
                continue
            d_px = K * p["d_emp"]
            e["phases"][tag] = dict(n=p["n"], frac=p["n"] / n_valid, pose=p["mean"].tolist(), d_emp=p["d_emp"].tolist(),
                                    u_row=(sign * ph["d_pred"]).tolist(), cos=p["cos"], tested=tag in testable,
                                    head_deg=ang.head_angle(K * p["mean"]), d_px=float(np.linalg.norm(d_px)), d_px_body=float(np.linalg.norm(d_px[BODY])))
            if tag in testable:
                t = shift[tag]
                tests[key][tag] = nulls.report(t["obs"], t["null"], "alignment |cos(d_pred, d_emp)|",
                                               "c_m, per session (d_emp and the signs of d_pred recomputed)", n=t["n"])
                null_display[key][tag] = np.round(t["null"], 5).tolist()
        plane[key] = ap.plane(B, kind, ph, c, tr.XO, P, thr, min_frames=frames.MIN_FRAMES)
        results[key] = e
        cells = []
        for tag in ("+", "-"):
            if tag in tests[key]:
                t = tests[key][tag]
                cells.append(f"{key}{tag} |cos| {t['obs']:.3f} (null {t['null_mean']:.3f}, p {nulls.p_text(t['p'], t['n_shift'])}, n {t['n']:,})")
            elif tag in e["phases"]:
                cells.append(f"{key}{tag} |cos| {e['phases'][tag]['cos']:.3f}, not tested ({e['phases'][tag]['n']:,} transitions)")
        claims.append(dict(id=f"action_prediction.{key}", claim=f"the {BLOCK[kind]} of {key} predicts how the pose differs in each of its phases",
                           value="; ".join(cells), test=f"circular-shift null of c_m, N {nulls.N_SHIFT}"))
        print("; ".join(cells))
    paths.write_result("action_prediction", dict(
        settings=dict(frames="present transitions; the pose on the produced frame x_{t+1}", threshold=thr, n_present=n_valid,
                      n_shift=nulls.N_SHIFT, seed=nulls.SEED, min_frames=frames.MIN_FRAMES, max_frac=frames.MAX_FRAC),
        results=dict(operators=results), tests=dict(circular_shift=tests), claims=claims,
        display=dict(xbar=tr.XI[:, P].mean(1).tolist(), self_px=K.tolist(), head_deg_mean_pose=ang.head_angle(K * tr.XI[:, P].mean(1)),
                     plane=plane, null=null_display)))


if __name__ == "__main__":
    main()
