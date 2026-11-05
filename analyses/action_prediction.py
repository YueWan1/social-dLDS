"""Does the matrix of each pose operator (f_2, f_6, f_3, f_9, f_15) predict how the resident's pose differs in each of its two
phases?"""

import numpy as np

from dlds_release.data import dyadic as dy, frames, paths
from dlds_release.methods import angles as ang, nulls, operators as op

BLOCK = {"eig1": "SELF<-SELF, leading eigenvector", "eig2": "SELF<-SELF, two leading eigenvectors", "row": "SELF output row, u_1"}
BODY = [0, 1, 6, 7, 8, 9, 10, 11, 12, 13]  # SELF dimensions of nose, neck, hips and tail base (the ears left out)


def compute():
    tr = dy.transitions()
    F, C = dy.dictionary(), dy.pooled_coefficients()
    thr, P, n_valid, K = frames.THRESHOLD, tr.present, int(tr.present.sum()), dy.self_px()
    results, tests, null_display, claims = {}, {}, {}, []
    for m, kind in dy.PREDICTION_KIND.items():
        key, c = f"f_{m}", C[m - 1]
        B = F[m - 1][dy.SELF, dy.INPUT] if kind == "row" else F[m - 1][dy.SELF, dy.SELF]  # the SELF output row, or SELF<-SELF
        ph = op.phases(B, kind, c, tr.XI, tr.XO, P, thr)
        testable = op.testable(ph, n_valid)
        shift = op.circular_shift_test(B, kind, c, tr.XI, tr.XO, P, tr.bounds, thr, min_frames=frames.MIN_FRAMES) if testable else {}
        e = dict(op=m, kind=kind, block=BLOCK[kind], d_pred=ph["d_pred"].tolist(), n={t: ph[t]["n"] for t in ("+", "-")},
                 frac={t: ph[t]["n"] / n_valid for t in ("+", "-")}, phases={},
                 **op.spectrum(B, kind, ph, c, tr.X27[dy.INPUT] if kind == "row" else None, P, thr))
        if kind == "row":
            e["output_share_dirc"] = op.output_share(F[m - 1][dy.DIRC, dy.INPUT], c, tr.X27[dy.INPUT], P, thr)
        tests[key], null_display[key] = {}, {}
        for tag, sign in (("+", 1), ("-", -1)):
            p = ph[tag]
            if p["n"] == 0:
                continue
            pose = (K * p["mean"]).reshape(7, 2)  # px, (forward, left) per keypoint
            e["phases"][tag] = dict(n=p["n"], pose=p["mean"].tolist(), d_emp=p["d_emp"].tolist(), u_row=(sign * ph["d_pred"]).tolist(),
                                    cos=p["cos"], tested=tag in testable, head_deg=float(ang.angle_deg(pose[0] - pose[3])),  # neck -> nose
                                    d_px_body=float(np.linalg.norm((K * p["d_emp"])[BODY])))
            if tag in testable:
                t = shift[tag]
                tests[key][tag] = nulls.report(t["obs"], t["null"], "alignment |cos(d_pred, d_emp)|",
                                               "c_m, per session (d_emp and the signs of d_pred recomputed)", n=t["n"])
                null_display[key][tag] = np.round(t["null"], 5).tolist()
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
    return dict(
        settings=dict(frames="present transitions; the pose on the produced frame x_{t+1}", threshold=thr, n_present=n_valid,
                      n_shift=nulls.N_SHIFT, seed=nulls.SEED, min_frames=frames.MIN_FRAMES, max_frac=frames.MAX_FRAC),
        results=dict(operators=results), tests=dict(circular_shift=tests), claims=claims,
        display=dict(xbar=tr.XI[:, P].mean(1).tolist(), self_px=K.tolist(), null=null_display))


def main():
    paths.write_result("action_prediction", compute())


if __name__ == "__main__":
    main()
