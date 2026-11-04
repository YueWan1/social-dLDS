"""Does the matrix of each pose operator (f_2, f_6, f_3, f_9, f_15) predict how the resident's pose differs in each of its two
phases?"""

import numpy as np

from dlds_release.data import dyadic as dy, frames, paths
from dlds_release.methods import action_prediction as ap, angles as ang, nulls, operators as op
from dlds_release.methods.angles import to_page, unit

BLOCK = {"eig1": "SELF<-SELF, leading eigenvector", "eig2": "SELF<-SELF, two leading eigenvectors", "row": "SELF output row, u_1"}
BODY = [0, 1, 6, 7, 8, 9, 10, 11, 12, 13]  # SELF dimensions of nose, neck, hips and tail base (the ears left out)


def compute():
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
    return dict(
        settings=dict(frames="present transitions; the pose on the produced frame x_{t+1}", threshold=thr, n_present=n_valid,
                      n_shift=nulls.N_SHIFT, seed=nulls.SEED, min_frames=frames.MIN_FRAMES, max_frac=frames.MAX_FRAC),
        results=dict(operators=results), tests=dict(circular_shift=tests), claims=claims,
        display=dict(xbar=tr.XI[:, P].mean(1).tolist(), self_px=K.tolist(), head_deg_mean_pose=ang.head_angle(K * tr.XI[:, P].mean(1)),
                     plane=plane, null=null_display))


def main():
    paths.write_result("action_prediction", compute())


if __name__ == "__main__":
    main()
