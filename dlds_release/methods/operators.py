"""Reading an operator f_m (27 x 27, |f_m|_2 = 1) block by block (a square block by its eigenvectors, an output row by its SVD), and
how it predicts the pose change of each phase with the prediction's circular-shift test.  d_emp = a phase's mean pose minus the
mean input pose; each leading direction is signed along d_emp of the positive phase."""

from __future__ import annotations

import numpy as np

from . import nulls
from ..data.features import BLOCK_PAIRS, BLOCKS
from ..data.frames import MAX_FRAC, MIN_FRAMES
from .angles import unit

MIN_SESSION = 50  # level form: sessions with at least this many active frames


def block_profile(Fm: np.ndarray) -> np.ndarray:
    """the block-pair profile: mean |entry| of each of the nine blocks, normalised to sum 1"""
    raw = np.array([np.abs(Fm[BLOCKS[r], BLOCKS[s]]).mean() for r, s in BLOCK_PAIRS])
    return raw / raw.sum()


def leading_directions(B, kind):
    """(unit vectors, values): real parts of the 1 ('eig1') or 2 ('eig2') leading eigenvectors by |lambda|, or u_1 of a 'row'"""
    if kind == "row":
        U, S, _ = np.linalg.svd(B)
        return [U[:, 0]], S
    w, V = np.linalg.eig(B)
    order = np.argsort(-np.abs(w))
    k = 2 if kind == "eig2" else 1
    return [unit(np.real(V[:, order[i]])) for i in range(k)], w[order]


def row_svd(M, m_hat):
    """(u_1, singular values, v_1) of an output row M (rows x SELF u DIST), signed so that v_1's SELF part points along m_hat"""
    U, S_, Vt = np.linalg.svd(M)
    u, v = U[:, 0], Vt[0]
    if v[:14] @ m_hat < 0:
        u, v = -u, -v
    return u, S_, v


def output_axis(B, c, X_in, valid):
    """u_1 of B, signed so that the mean output c_t B x_t over the positive phase's valid frames projects positive on it"""
    u = np.linalg.svd(B)[0][:, 0]
    m = valid & (c > 0)
    return u if (c[m] * (B @ X_in[:, m])).mean(1) @ u >= 0 else -u


def scalar_inputs(v, X_in):
    """z = v_s . x^SELF and s = v_d . x^DIST for every frame (X_in: SELF u DIST rows)"""
    return v[:14] @ X_in[:14], v[14:] @ X_in[14:25]


def scalar_signs(v, c, X_in, valid):
    z, s = scalar_inputs(v, X_in)
    act = valid & (c != 0)
    return dict(n_active=int(act.sum()), z_pos=float(np.mean(z[act] > 0)), zs_pos=float(np.mean((z + s)[act] > 0)),
                zs_nonpos=int((act & (z + s <= 0)).sum()))


def output_share(B, c, X_in, valid, thr=0.0):
    """eta_1, the share of the output c_t B x_t on the active frames along u_1 of B (X_in: the input frames of B's columns)"""
    u1 = np.linalg.svd(B)[0][:, 0]
    m = valid & (np.abs(c) > thr)
    W = (B @ X_in[:, m]) * c[m]
    return float(np.sum((u1 @ W) ** 2) / np.sum(W ** 2))


def level_form(c, sg, y, present, bounds, min_frames=MIN_SESSION):
    """(pooled Pearson r, w, y) of w_t = c(t) sigma_1 v_1 . x_t and y_t = u_1 . x_{t+1} on the present transitions with c != 0 (c may
    be shifted), pooled over the sessions with at least min_frames of them"""
    W, Y = [], []
    for a, b in zip(bounds[:-1], bounds[1:]):
        m = present[a:b] & (c[a:b] != 0)
        if m.sum() >= min_frames:
            W.append(c[a:b][m] * sg[a:b][m])
            Y.append(y[a:b][m])
    W, Y = np.concatenate(W), np.concatenate(Y)
    return float(np.corrcoef(W, Y)[0, 1]), W, Y


def predict(vectors, d_pos):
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
    """a phase is tested with >= MIN_FRAMES transitions and on <= MAX_FRAC of them (a phase on almost every frame has the mean pose as its mean)"""
    return [t for t in ("+", "-") if ph[t]["n"] >= MIN_FRAMES and ph[t]["n"] / n_valid <= MAX_FRAC]


def spectrum(B, kind, ph, c=None, X_in=None, valid=None, thr=0.0):
    if kind != "row":
        return dict(eigenvalues=[[float(z.real), float(z.imag)] for z in ph["values"]])
    sv = np.linalg.svd(B, compute_uv=False)
    out = dict(singular_values=sv.tolist())
    if X_in is not None:
        out["output_share"] = output_share(B, c, X_in, valid, thr)
    return out
