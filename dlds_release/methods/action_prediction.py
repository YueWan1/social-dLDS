"""How an operator predicts the pose change of each phase ('eig1', 'eig2' or 'row'), and the prediction's circular-shift test.
d_emp = a phase's mean pose minus the mean input pose; each leading direction is signed along d_emp of the positive phase."""

from __future__ import annotations

import numpy as np

from . import nulls
from ..data.frames import MAX_FRAC, MIN_FRAMES
from .angles import unit
from .operators import leading_directions, output_share


def predict(vectors, d_pos):
    """d_pred from the leading direction(s), each signed along the positive phase's measured deviation"""
    signed = [v * (1.0 if v @ d_pos >= 0 else -1.0) for v in vectors]
    return unit(sum(signed)), signed


def _cos(d, e):
    return float(abs(d @ e) / (np.linalg.norm(d) * np.linalg.norm(e) + 1e-12))


def phases(B, kind, c, XI, XO, valid, thr, frame="next"):
    """d_pred and, per phase (c > thr, c < -thr), n, mean pose and d_emp, read on t + 1 ('next') or t ('input'); c is aligned
    with XI / XO / valid"""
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


def circular_shift_test(B, kind, c, XI, XO, valid, bounds, thr, frame="next", n_shift=nulls.N_SHIFT, seed=nulls.SEED, min_frames=1):
    """{'+': dict(obs, null, p, n), '-': ...}: |cos(d_pred, d_emp)| against shifts of c, signs recomputed in every
    replicate; phases with fewer than min_frames frames left out"""
    X = XO if frame == "next" else XI
    lags = nulls.session_lags(bounds, n_shift, seed)
    mean_in = XI[:, valid].mean(1)
    Xv, v = X * valid, valid[None, :].astype(float)
    obs = phases(B, kind, c, XI, XO, valid, thr, frame)
    vectors, _ = leading_directions(B, kind)
    sums = {}
    for tag, m in (("+", c > thr), ("-", c < -thr)):
        s_obs, s_null = nulls.circular_shift_sums(Xv, m, bounds, lags)
        n_obs, n_null = nulls.circular_shift_sums(v, m, bounds, lags)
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
        res[tag] = dict(obs=obs[tag]["cos"], null=null, p=nulls.p_upper(obs[tag]["cos"], null), n=obs[tag]["n"])
    return res


def testable(ph, n_valid):
    """the tested phases: >= MIN_FRAMES transitions and <= MAX_FRAC of the valid ones (a phase on almost every frame has the mean
    pose as its mean)"""
    return [t for t in ("+", "-") if ph[t]["n"] >= MIN_FRAMES and ph[t]["n"] / n_valid <= MAX_FRAC]


def spectrum(B, kind, ph, c=None, X_in=None, valid=None, thr=0.0):
    """square block: every eigenvalue as [re, im] by |lambda|; row: singular values and, given X_in, output_share"""
    if kind != "row":
        return dict(eigenvalues=[[float(z.real), float(z.imag)] for z in ph["values"]])
    sv = np.linalg.svd(B, compute_uv=False)
    out = dict(singular_values=sv.tolist())
    if X_in is not None:
        out["output_share"] = output_share(B, c, X_in, valid, thr)
    return out
