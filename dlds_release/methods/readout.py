"""Pose read-out of an operator phase and its test (Methods, Pose read-out and its test, V1), for both datasets.

Prediction (Eq. core_dpred), from a matrix B that maps onto the pose:
  'eig1'  one leading real eigenvalue of a square block (single-mouse operator, dyadic SELF<-SELF):  d = s1 v1
  'eig2'  two leading real eigenvalues of opposite sign, a turn:                                        d = unit(s1 v1 + s2 v2)
  'row'   a rectangular output row (dyadic f[SELF, SELF+DIST], 14 x 25): leading left singular vector  d = s1 u1
v_k are the real parts of the leading eigenvectors (by |lambda|), each sign s_k = sign(v_k . d_emp+) set by the positive phase;
the negative phase is predicted to move the body the opposite way (|cos| is the same for +d and -d).

Measurement: d_emp(+/-) = mean pose over the phase frames (c > thr, c < -thr; valid transitions only) minus the mean input pose over
all valid transitions.  The pose is read on the produced frame x_{t+1} (frame='next') or the input frame x_t (frame='input').

Statistic: V1 = |cos(d_pred, d_emp)|, one per phase.  Null: the coefficient is circularly shifted within each session
(nulls.session_lags) and the whole read-out, signs included, is recomputed for every replicate.
"""

from __future__ import annotations

import numpy as np

from . import nulls
from ..data.frames import MAX_FRAC, MIN_FRAMES
from .geometry import unit
from .operators import leading_directions, output_share


def predict(vectors, d_pos):
    """d_pred from the leading direction(s), each signed along the positive phase's measured deviation"""
    signed = [v * (1.0 if v @ d_pos >= 0 else -1.0) for v in vectors]
    return unit(sum(signed)), signed


def _cos(d, e):
    return float(abs(d @ e) / (np.linalg.norm(d) * np.linalg.norm(e) + 1e-12))


def readout(B, kind, c, XI, XO, valid, thr, frame="next"):
    """the read-out of both phases of one operator (c pooled over sessions, aligned with XI / XO / valid)"""
    X = XO if frame == "next" else XI
    mean_in = XI[:, valid].mean(1)
    out = dict(mean_input=mean_in)
    for tag, m in (("+", valid & (c > thr)), ("-", valid & (c < -thr))):
        out[tag] = dict(n=int(m.sum()), mean=X[:, m].mean(1) if m.any() else None)
        out[tag]["d_emp"] = out[tag]["mean"] - mean_in if m.any() else None
    vectors, values = leading_directions(B, kind)
    out["values"] = values
    out["d_pred"], out["vectors"] = predict(vectors, out["+"]["d_emp"])
    for tag in ("+", "-"):
        out[tag]["cos"] = _cos(out["d_pred"], out[tag]["d_emp"]) if out[tag]["d_emp"] is not None else None
    return out


def test(B, kind, c, XI, XO, valid, bounds, thr, frame="next", n_shift=nulls.N_SHIFT, seed=nulls.SEED, min_frames=1):
    """V1 for each phase with its circular-shift null.  Returns {'+': {obs, null, p, z, n}, '-': {...}} (phases with fewer than
    min_frames frames are left out)."""
    X = XO if frame == "next" else XI
    lags = nulls.session_lags(bounds, n_shift, seed)
    mean_in = XI[:, valid].mean(1)
    Xv, v = X * valid, valid[None, :].astype(float)
    obs = readout(B, kind, c, XI, XO, valid, thr, frame)
    vectors, _ = leading_directions(B, kind)
    sums = {}
    for tag, m in (("+", c > thr), ("-", c < -thr)):
        s_obs, s_null = nulls.shifted_sums(Xv, m, bounds, lags)
        n_obs, n_null = nulls.shifted_sums(v, m, bounds, lags)
        sums[tag] = (s_null / np.maximum(n_null, 1) - mean_in, n_null[:, 0])
    d_pos_null = sums["+"][0]
    res = {}
    for tag in ("+", "-"):
        if obs[tag]["n"] < min_frames:
            continue
        null = np.empty(n_shift)
        for i in range(n_shift):
            d_pred, _ = predict(vectors, d_pos_null[i])
            null[i] = _cos(d_pred, sums[tag][0][i])
        res[tag] = dict(obs=obs[tag]["cos"], null=null, p=nulls.p_upper(obs[tag]["cos"], null), z=nulls.z_score(obs[tag]["cos"], null),
                        n=obs[tag]["n"])
    return res


def plane(B, kind, ro, c, XO, valid, thr, n_show=2200, seed=0, min_frames=1000):
    """Display data for one operator in its leading plane (Supp. Figs S3b, S4b).  The plane is spanned by the two leading
    eigen-directions of a square block ('eig1' / 'eig2') or the two leading left singular vectors of a row ('row'); its first axis is
    signed along the positive phase and the second is orthogonalised.  Returns the active frames' pose (produced frame) minus the
    mean input pose projected on the plane (at most n_show of them, drawn at random; display only) with their c; the projected
    d_pred and leading direction(s) as signed by the read-out ('vectors'); for each phase with at least min_frames frames, n, |cos|,
    the angle (deg), the in-plane share and norm of d_emp and its projected unit vector; and r(|c|, |projection on d_pred|) over
    the active frames.  ro: the output of readout() for the same operator."""
    if kind == "row":
        U = np.linalg.svd(B)[0]
        v1, v2 = U[:, 0], U[:, 1]
    else:
        (v1, v2), _ = leading_directions(B, "eig2")
    e1 = v1 * (1.0 if v1 @ ro["+"]["d_emp"] >= 0 else -1.0)
    e2 = unit(v2 - (v2 @ e1) * e1)
    proj = lambda v: [float(v @ e1), float(v @ e2)]
    active = np.where(valid & (np.abs(c) > thr))[0]
    show = np.sort(np.random.default_rng(seed).choice(active, min(n_show, active.size), replace=False))
    dev = XO[:, show] - ro["mean_input"][:, None]
    proj_dpred = (XO[:, active] - ro["mean_input"][:, None]).T @ ro["d_pred"]
    out = dict(points=np.column_stack([dev.T @ e1, dev.T @ e2]).round(4).tolist(), c=c[show].round(4).tolist(),
               d_pred=proj(ro["d_pred"]), vectors=[proj(v) for v in ro["vectors"]],
               corr_absc_absproj=float(np.corrcoef(np.abs(c[active]), np.abs(proj_dpred))[0, 1]), phases={})
    for tag in ("+", "-"):
        d = ro[tag]["d_emp"]
        if d is None or ro[tag]["n"] < min_frames:
            continue
        u = unit(d)
        out["phases"][tag] = dict(n=ro[tag]["n"], cos=ro[tag]["cos"], angle_deg=float(np.degrees(np.arccos(min(ro[tag]["cos"], 1.0)))),
                                  in_plane=float(np.hypot(u @ e1, u @ e2)), norm=float(np.linalg.norm(d)), unit=proj(u))
    return out


def summary(B, kind, c, XI, XO, valid, bounds, thr, frame="next", X_in=None, n_shift=nulls.N_SHIFT, seed=nulls.SEED):
    """Everything the read-out figures show for one operator (Supp. Figs S3, S4), json-ready: kind; the spectrum of B (every
    eigenvalue as [re, im] by |lambda| for a square block, the singular values for a row); per phase the frame count and the share
    of valid frames; the plane display data (plane); the per-phase test with its null (test) for every phase with at least
    MIN_FRAMES frames that covers at most MAX_FRAC of the valid frames; for a row with its input frames X_in, the output share
    along u_1 (output_share).  The figures (readout_pieces.py) need nothing else."""
    ro = readout(B, kind, c, XI, XO, valid, thr, frame)
    n_valid = int(valid.sum())
    out = dict(kind=kind, n={t: ro[t]["n"] for t in ("+", "-")}, frac={t: ro[t]["n"] / n_valid for t in ("+", "-")},
               plane=plane(B, kind, ro, c, XO, valid, thr, min_frames=MIN_FRAMES), tests={})
    if kind == "row":
        out["singular_values"] = np.linalg.svd(B, compute_uv=False).tolist()
        if X_in is not None:
            out["output_share"] = output_share(B, c, X_in, valid, thr)
    else:
        out["eigenvalues"] = [[float(z.real), float(z.imag)] for z in ro["values"]]
    testable = [t for t in ("+", "-") if out["n"][t] >= MIN_FRAMES and out["frac"][t] <= MAX_FRAC]
    if testable:
        for tag, t in test(B, kind, c, XI, XO, valid, bounds, thr, frame, n_shift, seed, min_frames=MIN_FRAMES).items():
            if tag in testable:
                out["tests"][tag] = dict(obs=t["obs"], p=t["p"], z=t["z"], n=t["n"], null=t["null"].round(5).tolist())
    return out, ro
