"""Methods, Reading the operators block by block: the parts of an operator the paper reads and how.

Each operator f_m (27 x 27, |f_m|_2 = 1) is read through blocks of its rows: a square block (SELF<-SELF) through its eigenvectors,
a rectangular output row (rows R, input columns SELF u DIST) through its singular value decomposition sum_i sigma_i u_i v_i^T.
The rank-one reading of a row is accurate when eta_1, the share of the row's output on the operator's active frames that lies
along u_1, is close to one (output_share).  The level form compares c_m(t) sigma_1 v_1 . x_t with u_1 . x_{t+1} (Methods, Geometry
tests).  READ_* record which blocks each operator is read from (analyses/operators.py tests the concentration on them).
"""

from __future__ import annotations

import numpy as np

from ..data.features import BLOCK_PAIRS, BLOCKS
from .angles import unit

S, D, C = "SELF", "DIST", "DIRC"
# the output rows read in the main text, as (target, source) block pairs; the DIRC rows of f_9 / f_15 are read as well (dashed in
# dashed in the block-profile figure); f_7 and f_8 are read through the rows of their partners f_4 and f_15
READ_ROWS = {2: [(S, S)], 3: [(S, S)], 6: [(S, S)], 4: [(D, S), (D, D)], 11: [(C, S), (C, D)], 10: [(C, S), (C, D)],
             9: [(S, S), (S, D)], 15: [(S, S), (S, D)]}
READ_DIRC = {9: [(C, S), (C, D)], 15: [(C, S), (C, D)]}
READ_PARTNER = {7: READ_ROWS[4], 8: READ_ROWS[15] + READ_DIRC[15]}
MIN_SESSION = 50  # level form: sessions with at least this many active frames


def read_blocks(m):
    """every block pair the text reads for f_m (its partner's for f_7 / f_8)"""
    return READ_PARTNER[m] if m in READ_PARTNER else READ_ROWS.get(m, []) + READ_DIRC.get(m, [])


def block_profile(Fm: np.ndarray) -> np.ndarray:
    """Block-pair profile pi (Methods, Eq. supp_block_profile): mean |entry| of each of the nine blocks, normalised to sum 1."""
    raw = np.array([np.abs(Fm[BLOCKS[r], BLOCKS[s]]).mean() for r, s in BLOCK_PAIRS])
    return raw / raw.sum()


def leading_directions(B, kind):
    """(unit vectors, leading values): eigen-directions of a square block, or the leading left singular vector of a row"""
    if kind == "row":
        U, S, _ = np.linalg.svd(B)
        return [U[:, 0]], S
    w, V = np.linalg.eig(B)
    order = np.argsort(-np.abs(w))
    k = 2 if kind == "eig2" else 1
    return [unit(np.real(V[:, order[i]])) for i in range(k)], w[order]


def row_svd(M, m_hat):
    """leading singular triple (u_1, singular values, v_1) of an output row M (rows x SELF u DIST), with v_1 signed so that its
    SELF part points along the unit mean pose m_hat; u_1 carries the sign"""
    U, S_, Vt = np.linalg.svd(M)
    u, v = U[:, 0], Vt[0]
    if v[:14] @ m_hat < 0:
        u, v = -u, -v
    return u, S_, v


def output_axis(B, c, X_in, valid):
    """the leading left singular vector u_1 of B signed by what the operator does: the mean output c_t B x_t over the positive phase's
    valid frames projects positive on it (the predicted bearing of a DIRC row; the bearing axes of f_11 and f_10)"""
    u = np.linalg.svd(B)[0][:, 0]
    m = valid & (c > 0)
    return u if (c[m] * (B @ X_in[:, m])).mean(1) @ u >= 0 else -u


def scalar_inputs(v, X_in):
    """z = v_s . x^SELF and s = v_d . x^DIST for every frame (X_in: SELF u DIST rows), the two scalars a geometry row reads"""
    return v[:14] @ X_in[:14], v[14:] @ X_in[14:25]


def scalar_signs(v, c, X_in, valid, tracked):
    """the signs of the two scalars of an output row on the operator's active frames (c != 0): shares with z > 0, s > 0 and z + s > 0,
    the frames with z + s <= 0 (and how many of them have every resident keypoint tracked), and the smallest distance weight of v_d
    (s > 0 by construction when it is positive); v from row_svd, X_in the SELF u DIST rows of the input frames"""
    z, s = scalar_inputs(v, X_in)
    act = valid & (c != 0)
    bad = act & (z + s <= 0)
    return dict(n_active=int(act.sum()), z_pos=float(np.mean(z[act] > 0)), s_pos=float(np.mean(s[act] > 0)), zs_pos=float(np.mean((z + s)[act] > 0)),
                zs_nonpos=int(bad.sum()), zs_nonpos_tracked=int((bad & tracked).sum()), v_d_min=float(v[14:].min()))


def output_share(B, c, X_in, valid, thr=0.0):
    """Share of the operator's output on its active frames that lies along the leading left singular vector u1 of B:
    sum_t (u1 . W_t)^2 / sum_t |W_t|^2 with W_t = c_t B x_t (X_in: the input frames of B's columns).  The rank-one reading of an
    output row is accurate when this is close to one."""
    u1 = np.linalg.svd(B)[0][:, 0]
    m = valid & (np.abs(c) > thr)
    W = (B @ X_in[:, m]) * c[m]
    return float(np.sum((u1 @ W) ** 2) / np.sum(W ** 2))


def level_form(c, sg, y, present, bounds, min_frames=MIN_SESSION):
    """The level form of an output row: Pearson r between w_t = c(t) sg_t and y_t on the present transitions with c(t) != 0, per
    session (sessions with >= min_frames such transitions) and pooled.  sg_t = sigma_1 v_1 . x_t, y_t = u_1 . x_{t+1} (rows of the
    block); c may be a circularly shifted series (the active set follows it).  Returns (per-session r, their median, pooled r,
    pooled w, pooled y)."""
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
    """How well a rigid rotation explains a keypoint displacement field (the bends turn the head about the neck).
    pose, disp: (k, 2) keypoints and their displacements in the page plane (px; skeleton.to_page).  Returns the pivot keypoint's
    displacement and the largest one (px), the angle (deg, counter-clockwise = toward the resident's left) and R^2 of a rotation
    about the pivot keypoint (SELF order: neck = 3), and R^2 of a rotation about a free pivot (rotation + translation);
    R^2 = 1 - SS_res / SS_tot over all coordinates, SS_tot about zero."""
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
