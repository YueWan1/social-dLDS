"""Does the matrix of each pose operator predict how the pose differs in each of its two phases (the dyadic f_2, f_3, f_6, f_9, f_15;
the single-mouse f_14, f_2, f_6)?  For the single mouse also the mean angular velocity of each phase."""

import numpy as np

from dlds_release.data import dyadic, frames, paths, single
from dlds_release.methods import angles as ang, nulls, operators as op

BLOCK = {"eig1": "SELF<-SELF, leading eigenvector", "eig2": "SELF<-SELF, two leading eigenvectors", "row": "SELF output row, u_1"}


def angular_velocities(ds, tr):
    """deg/s, one per transition, of the body axis ds.HEADING"""
    a, b = ds.HEADING
    out = []
    for sid, n in zip(tr.sids, tr.n):
        d = ds.keypoints(sid)[:n + 1, b] - ds.keypoints(sid)[:n + 1, a]
        out.append(ang.angular_velocity(np.arctan2(d[:, 1], d[:, 0])))
    return np.concatenate(out)


def compute(ds):
    tr = ds.transitions()
    F, C = ds.dictionary(), ds.pooled_coefficients()
    P, n_valid, K = tr.mask, int(tr.mask.sum()), ds.self_px()
    X, X_next = tr.X[ds.SELF], tr.X_next[ds.SELF]
    W = angular_velocities(ds, tr) if hasattr(ds, "HEADING") else None
    results, tests, null_display, claims = {}, {}, {}, []
    for m, kind in ds.PREDICTION_KIND.items():
        key, f, c = f"f_{m}", F[ds.index(m)], C[ds.index(m)]
        B = f[ds.SELF, ds.INPUT] if kind == "row" else f[ds.SELF, ds.SELF]  # the SELF output row, or SELF<-SELF
        ph = op.phases(B, kind, c, X, X_next, P)
        testable = op.testable(ph, n_valid)
        shift = op.prediction_test(B, kind, c, X, X_next, P, tr.bounds, min_frames=op.MIN_FRAMES) if testable else {}
        e = dict(op=m, kind=kind, block=BLOCK[kind], d_pred=ph["d_pred"].tolist(), n={t: ph[t]["n"] for t in ("+", "-")},
                 frac={t: ph[t]["n"] / n_valid for t in ("+", "-")}, phases={},
                 **op.spectrum(B, kind, ph, c, tr.X[ds.INPUT] if kind == "row" else None, P))
        if kind == "row" and "DIRC" in ds.BLOCKS:
            e["output_share_dirc"] = op.output_share(f[ds.BLOCKS["DIRC"], ds.INPUT], c, tr.X[ds.INPUT], P)
        tests[key], null_display[key] = {}, {}
        for tag, sign in (("+", 1), ("-", -1)):
            p = ph[tag]
            if p["n"] == 0:
                continue
            e["phases"][tag] = dict(n=p["n"], pose=p["mean"].tolist(), d_emp=p["d_emp"].tolist(), u_row=(sign * ph["d_pred"]).tolist(),
                                    cos=p["cos"], tested=tag in testable)
            if hasattr(ds, "HEAD"):
                pose = (K * p["mean"]).reshape(-1, 2)  # px, (forward, left) per keypoint
                e["phases"][tag].update(head_deg=float(ang.angle_deg(pose[ds.HEAD[1]] - pose[ds.HEAD[0]])),
                                        d_px_body=float(np.linalg.norm((K * p["d_emp"])[ds.BODY])))
            if W is not None:
                # a phase on almost every frame: its angular velocity where the other pose operators are silent
                others = [ds.index(o) for o in ds.PREDICTION_KIND if o != m]
                on = P & (np.all(C[others] == 0, 0) if p["n"] / n_valid > op.MAX_FRAC else sign * c > 0)
                e["phases"][tag].update(share=p["n"] / (ph["+"]["n"] + ph["-"]["n"]), omega=float(W[on].mean()), omega_n=int(on.sum()),
                                        omega_sessions=[float(W[on & (tr.session == i)].mean()) for i in range(len(tr.sids))])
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
        print(f"{ds.NAME}: " + "; ".join(cells))
    if W is not None:
        ph_omega = {f"{k}{t}": v for k, e in results.items() for t, v in e["phases"].items()}
        claims.append(dict(id="action_prediction.omega", claim="the mean angular velocity of each phase (deg/s, > 0 a left turn)",
                           value="; ".join(f"{k} {v['omega']:+.0f} (sessions {np.mean(v['omega_sessions']):+.0f} ± "
                                           f"{np.std(v['omega_sessions'], ddof=1):.0f})" for k, v in ph_omega.items()), test="descriptive"))
    return dict(
        settings=dict(frames=f"{ds.FRAMES}; the pose on the produced frame x_{{t+1}}", threshold=frames.THRESHOLD, n_present=n_valid,
                      n_shift=nulls.N_SHIFT, seed=nulls.SEED, min_frames=op.MIN_FRAMES, max_frac=op.MAX_FRAC),
        results=dict(operators=results), tests=dict(circular_shift=tests), claims=claims,
        display=dict(xbar=X[:, P].mean(1).tolist(), self_px=K.tolist(), null=null_display))


def main():
    for ds in (dyadic, single):
        paths.write_result(f"{ds.NAME}/action_prediction", compute(ds))


if __name__ == "__main__":
    main()
