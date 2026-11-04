"""Reading an operator f_m (27 x 27, |f_m|_2 = 1) block by block: a square block by its eigenvectors, an output row by its SVD."""

from __future__ import annotations

import numpy as np

from ..data.features import BLOCK_PAIRS, BLOCKS
from .angles import unit

S, D, C = "SELF", "DIST", "DIRC"
# the output rows the text reads, as (target, source) block pairs; READ_DIRC: the DIRC rows of f_9 / f_15, dashed in the
# block-profile figure; f_7 and f_8 are read through the rows of their partners f_4 and f_15
READ_ROWS = {2: [(S, S)], 3: [(S, S)], 6: [(S, S)], 4: [(D, S), (D, D)], 11: [(C, S), (C, D)], 10: [(C, S), (C, D)],
             9: [(S, S), (S, D)], 15: [(S, S), (S, D)]}
READ_DIRC = {9: [(C, S), (C, D)], 15: [(C, S), (C, D)]}
READ_PARTNER = {7: READ_ROWS[4], 8: READ_ROWS[15] + READ_DIRC[15]}
MIN_SESSION = 50  # level form: sessions with at least this many active frames


def read_blocks(m):
    """every block pair the text reads for f_m (its partner's for f_7 / f_8)"""
    return READ_PARTNER[m] if m in READ_PARTNER else READ_ROWS.get(m, []) + READ_DIRC.get(m, [])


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


def scalar_signs(v, c, X_in, valid, tracked):
    """signs of z and s on the active frames (c != 0): shares > 0, frames with z + s <= 0 (and how many fully tracked), min of v_d
    (s > 0 by construction when it is positive); v from row_svd, X_in the SELF u DIST rows of the input frames"""
    z, s = scalar_inputs(v, X_in)
    act = valid & (c != 0)
    bad = act & (z + s <= 0)
    return dict(n_active=int(act.sum()), z_pos=float(np.mean(z[act] > 0)), s_pos=float(np.mean(s[act] > 0)), zs_pos=float(np.mean((z + s)[act] > 0)),
                zs_nonpos=int(bad.sum()), zs_nonpos_tracked=int((bad & tracked).sum()), v_d_min=float(v[14:].min()))


def output_share(B, c, X_in, valid, thr=0.0):
    """eta_1, the share of the output c_t B x_t on the active frames along u_1 of B (X_in: the input frames of B's columns)"""
    u1 = np.linalg.svd(B)[0][:, 0]
    m = valid & (np.abs(c) > thr)
    W = (B @ X_in[:, m]) * c[m]
    return float(np.sum((u1 @ W) ** 2) / np.sum(W ** 2))


def level_form(c, sg, y, present, bounds, min_frames=MIN_SESSION):
    """(per-session r, median, pooled r, pooled w, pooled y): Pearson r of w_t = c(t) sigma_1 v_1 . x_t and y_t = u_1 . x_{t+1} on
    present transitions with c != 0 (c may be shifted); sessions with < min_frames left out"""
    rs, W, Y = [], [], []
    for a, b in zip(bounds[:-1], bounds[1:]):
        m = present[a:b] & (c[a:b] != 0)
        if m.sum() < min_frames:
            continue
        w = c[a:b][m] * sg[a:b][m]
        rs.append(np.corrcoef(w, y[a:b][m])[0, 1])
        W.append(w)
        Y.append(y[a:b][m])
    W, Y = np.concatenate(W), np.concatenate(Y)
    return np.array(rs), float(np.median(rs)), float(np.corrcoef(W, Y)[0, 1]), W, Y


def rigid_rotation(pose, disp, pivot=3):
    """Rigid-rotation fit of (k, 2) page displacements disp at pose (px): pivot and largest displacement, angle (deg, ccw = the
    resident's left) and R^2 about the pivot (neck = 3), R^2 about a free pivot; SS_tot about zero"""
    pose, disp = np.asarray(pose, float), np.asarray(disp, float)
    rot = lambda q: np.column_stack([-q[:, 1], q[:, 0]])  # displacement of a unit counter-clockwise rotation about the origin
    y = disp.ravel()
    g = rot(pose - pose[pivot]).ravel()
    theta = float(g @ y / (g @ g))
    r2_pivot = 1 - float(np.sum((y - theta * g) ** 2) / np.sum(y ** 2))
    k = len(pose)
    A = np.column_stack([rot(pose).ravel(), np.tile([1.0, 0.0], k), np.tile([0.0, 1.0], k)])
    r2_free = 1 - float(np.sum((y - A @ np.linalg.lstsq(A, y, rcond=None)[0]) ** 2) / np.sum(y ** 2))
    mag = np.linalg.norm(disp, axis=1)
    return dict(pivot_px=float(mag[pivot]), largest_px=float(mag.max()), largest=int(mag.argmax()), angle_deg=float(np.degrees(theta)),
                r2_pivot=r2_pivot, r2_free=r2_free)
