"""Reading an operator f (|f|_2 = 1) block by block (Methods, "Block-wise interpretation of operators"): the block profile and its
shuffle test, the leading modes of a block, the scalars an output row reads, and the prediction of each phase's pose change and of
the partner's bearing, each with its test.  A block B of f maps the columns X (state at t) to its rows at t + 1."""

from __future__ import annotations

import numpy as np

from . import nulls
from .angles import resultant, unit, wrap

MIN_SESSION = 50  # level form: sessions with at least this many active frames
MIN_FRAMES, MAX_FRAC = 500, 0.95  # a phase is tested on at least MIN_FRAMES transitions and at most MAX_FRAC of them


def usage(C):
    """the share of the pooled coefficient mass sum_t |c_m,t| / sum_j,t |c_j,t| of each operator; C (M, N)"""
    mass = np.abs(np.asarray(C, float)).sum(1)
    return mass / mass.sum()


def block_profile(f, blocks):
    """mean |entry| of every (target, source) pair of blocks, normalised to sum 1; blocks {name: slice}"""
    raw = np.array([np.abs(f[blocks[r], blocks[s]]).mean() for r in blocks for s in blocks])
    return raw / raw.sum()


def concentration_test(f, blocks, pairs, rng, n=nulls.N_SHUFFLE):
    """(share of the block profile on the given pairs, its null over n permutations of f's entries); pairs [(target, source)]"""
    names = [(r, s) for r in blocks for s in blocks]
    idx = [names.index(p) for p in pairs]
    return nulls.shuffle(lambda M: block_profile(M, blocks)[idx].sum(), f, rng, n)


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
    """(u_1, singular values, v_1) of an output row, signed so that the part of v_1 on the first len(m_hat) columns points along m_hat"""
    U, S, Vt = np.linalg.svd(M)
    u, v = U[:, 0], Vt[0]
    if v[:len(m_hat)] @ m_hat < 0:
        u, v = -u, -v
    return u, S, v


def scalars(v, X, n):
    """z = v_s . x_s and s = v_d . x_d of every frame, the first n columns being the pose (s) and the rest the distances (d)"""
    return v[:n] @ X[:n], v[n:] @ X[n:]


def scalar_signs(v, c, X, mask, n):
    z, s = scalars(v, X, n)
    act = mask & (c != 0)
    return dict(n_active=int(act.sum()), z_pos=float(np.mean(z[act] > 0)), zs_pos=float(np.mean((z + s)[act] > 0)),
                zs_nonpos=int((act & (z + s <= 0)).sum()))


def output_axis(B, c, X, mask):
    """u_1 of B, signed so that the mean output c_t B x_t over the positive phase projects positive on it"""
    u = np.linalg.svd(B)[0][:, 0]
    m = mask & (c > 0)
    return u if (c[m] * (B @ X[:, m])).mean(1) @ u >= 0 else -u


def output_share(B, c, X, mask):
    """eta_1, the share of the output c_t B x_t on the active frames along u_1 of B"""
    u1 = np.linalg.svd(B)[0][:, 0]
    m = mask & (c != 0)
    W = (B @ X[:, m]) * c[m]
    return float(np.sum((u1 @ W) ** 2) / np.sum(W ** 2))


def level_form(c, drive, response, mask, bounds, min_frames=MIN_SESSION):
    """(pooled Pearson r, w, y) of w_t = c_t drive_t (drive = sigma_1 v_1 . x_t) and y_t = response_t (u_1 . x_{t+1}) on the frames of
    mask with c != 0 (c may be shifted), over the sessions with at least min_frames of them"""
    W, Y = [], []
    for a, b in zip(bounds[:-1], bounds[1:]):
        m = mask[a:b] & (c[a:b] != 0)
        if m.sum() >= min_frames:
            W.append(c[a:b][m] * drive[a:b][m])
            Y.append(response[a:b][m])
    W, Y = np.concatenate(W), np.concatenate(Y)
    return float(np.corrcoef(W, Y)[0, 1]), W, Y


def unit_rows(A, mask):
    """the rows of A on the mask, centred and scaled to norm 1, so that the dot product of two rows is their Pearson r"""
    A = A[:, mask] - A[:, mask].mean(1, keepdims=True)
    return A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-12)


# --- the action prediction: d_pred from the matrix against d_emp, the mean pose change of each phase (c > 0, c < 0)

def predict(vectors, d_pos):
    signed = [v * (1.0 if v @ d_pos >= 0 else -1.0) for v in vectors]
    return unit(sum(signed)), signed


def _cos(d, e):
    return float(abs(d @ e) / (np.linalg.norm(d) * np.linalg.norm(e) + 1e-12))


def phases(B, kind, c, X, X_next, mask):
    """d_pred and per phase its n, mean pose (read on t + 1), d_emp (minus the mean pose of t) and |cos(d_pred, d_emp)|"""
    mean_in = X[:, mask].mean(1)
    out = dict(mean_input=mean_in)
    for tag, m in (("+", mask & (c > 0)), ("-", mask & (c < 0))):
        out[tag] = dict(n=int(m.sum()), mean=X_next[:, m].mean(1) if m.any() else None)
        out[tag]["d_emp"] = out[tag]["mean"] - mean_in if m.any() else None
    vectors, values = leading_directions(B, kind)
    out["values"] = values
    out["d_pred"], out["vectors"] = predict(vectors, out["+"]["d_emp"])
    for tag in ("+", "-"):
        out[tag]["cos"] = _cos(out["d_pred"], out[tag]["d_emp"]) if out[tag]["d_emp"] is not None else None
    return out


def prediction_test(B, kind, c, X, X_next, mask, bounds, min_frames=1, n_shift=nulls.N_SHIFT, seed=nulls.SEED):
    """{'+': dict(obs, null, p, n), '-': ...}: |cos(d_pred, d_emp)| against per-session circular shifts of c, the signs of d_pred
    recomputed in every replicate; phases with fewer than min_frames frames left out"""
    lags = nulls.session_lags(bounds, n_shift, seed)
    mean_in = X[:, mask].mean(1)
    Xm, v = X_next * mask, mask[None, :].astype(float)
    obs = phases(B, kind, c, X, X_next, mask)
    vectors, _ = leading_directions(B, kind)
    sums = {}
    for tag, m in (("+", c > 0), ("-", c < 0)):
        s_obs, s_null = nulls.circular_shift_sums(Xm, m, bounds, lags)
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


def testable(ph, n):
    """the phases with at least MIN_FRAMES transitions and on at most MAX_FRAC of the n (a phase on almost every frame has the mean
    pose as its mean)"""
    return [t for t in ("+", "-") if ph[t]["n"] >= MIN_FRAMES and ph[t]["n"] / n <= MAX_FRAC]


def spectrum(B, kind, ph, c=None, X=None, mask=None):
    if kind != "row":
        return dict(eigenvalues=[[float(z.real), float(z.imag)] for z in ph["values"]])
    out = dict(singular_values=np.linalg.svd(B, compute_uv=False).tolist())
    if X is not None:
        out["output_share"] = output_share(B, c, X, mask)
    return out


# --- the partner-geometry prediction: the bearing a DIRC output row predicts for each phase against the measured one

def bearing_prediction(B, c, X, mask, bearing, dirc_next):
    """per phase: the bearing u_1 of the DIRC row B predicts (deg; the negative phase its opposite), the measured circular mean of
    bearing (rad, + = left) on the phase's frames, their difference, and the share of frames on the predicted side (dirc_next: the
    intruder's position at t + 1, 2 x N); plus the axis"""
    u = output_axis(B, c, X, mask)
    a_u = float(np.arctan2(u[1], u[0]))
    out = dict(axis=u.tolist())
    for sg, tag in ((1, "+"), (-1, "-")):
        sel = mask & (sg * c > 0)
        a_pred = a_u if sg > 0 else float(wrap(a_u + np.pi))
        a_emp = resultant(bearing[sel])[1]
        out[tag] = dict(dirc_pred_deg=float(np.degrees(a_pred)), dirc_emp_deg=float(np.degrees(a_emp)),
                        dirc_delta_deg=float(np.degrees(abs(wrap(a_emp - a_pred)))), dirc_side=float(np.mean(sg * (u @ dirc_next[:, sel]) > 0)))
    return out
