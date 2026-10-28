"""Geometry: vector and angle helpers used everywhere, and the two-animal geometry in each animal's own frame (Fig 6a, b, Supp. Fig.
S6) from the CalMS21 keypoints.

Helpers: unit vectors, the acute angle between two lines, angles wrapped to (-180, 180], line distance of two axes, the mean
resultant length of a set of angles, rotations.

Keypoints: the raw CalMS21 keypoints cleaned as for the model input but smoothed with sigma 1 frame (keypoints.qc_confidence,
keypoints.smooth_keypoints_simple).  Order as SELF: nose, left ear, right ear, neck, left hip, right hip, tail base.
Resident frame: origin at the mean of nose, neck, both hips and tail base; x axis from tail base to neck (forward), y to the resident's
left (the features' convention).  Intruder frame: origin at the centroid of its seven keypoints, x axis from that centroid to its neck.
Every quantity is read on the produced frame t + 1 of each transition and is aligned with dyadic.transitions().
Relative heading h = intruder axis angle - resident axis angle, wrapped to (-180, 180] deg.  Heading groups (90 deg sectors): same
heading |h| < 45, faces left 45 <= h < 135, opposite |h| > 135, faces right -135 <= h < -45.
The two-animal part is ported from figure 5/panels_v2/make_fig5_skeletons_unified.py (which took the present mask on the
input frame only).
Kinematics (Fig 7b, c; result_8): the body centre of each animal is the mean of its neck, both hips and tail base (no nose, no ears);
velocities are central differences of the keypoints in image pixels x FPS (px/s).  Along the line from the resident's to the
intruder's body centre, the resident's chase speed is its velocity toward the intruder and the intruder's flee speed its velocity away
from the resident; their difference (flee - chase) is the rate of change of the distance.  The resident's own body axis runs from its
tail base to its neck; neck and tail base are measured along it from the hip midpoint.  Ported from figure 5/panels_v2/
make_fig6_f15_pulse_present.py (sigma 1) and make_f9_cycle_trough_present.py / make_f9_pulse_shape_present.py (which used the sigma 2
keypoints).
"""

from __future__ import annotations

from functools import lru_cache
from types import SimpleNamespace

import numpy as np

from ..data import dyadic as dy
from ..data.keypoints import qc_confidence, smooth_keypoints_simple

SIGMA = 1.0
FPS = 30.0
BODY_CENTRE = (3, 4, 5, 6)  # neck, both hips, tail base
HIPS = (4, 5)
GROUPS = ("same heading", "faces left", "opposite", "faces right")
RESIDENT_CENTRE = (0, 3, 4, 5, 6)  # nose, neck, hips, tail base
NECK, TAIL = 3, 6


def unit(v):
    return v / (np.linalg.norm(v) + 1e-12)


def line_angle(a, b):
    """acute angle between the lines along two vectors, deg"""
    return float(np.degrees(np.arccos(min(abs(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b)), 1.0))))


def angle_deg(v):
    """the direction of (..., 2) vectors in an animal's frame (x forward, y left), deg, + = toward the left"""
    v = np.asarray(v)
    return np.degrees(np.arctan2(v[..., 1], v[..., 0]))


def wrap(a):
    """angle wrapped to (-pi, pi]"""
    return (a + np.pi) % (2 * np.pi) - np.pi


def wrap_deg(a):
    """angle wrapped to (-180, 180] deg"""
    return (a + 180) % 360 - 180


def line_distance_deg(a, b):
    """angle between two axes given as angles in deg, ignoring direction (0..90)"""
    return abs((a - b + 90) % 180 - 90)


def to_frame(v, angle):
    """rotate (..., 2) vectors into a frame whose x axis has the given angle"""
    c, s = np.cos(angle), np.sin(angle)
    return np.stack([c * v[..., 0] + s * v[..., 1], -s * v[..., 0] + c * v[..., 1]], -1)


def rotation(h):
    return np.array([[np.cos(h), -np.sin(h)], [np.sin(h), np.cos(h)]])


def to_page(v14: np.ndarray) -> np.ndarray:
    """(forward, left) x 7 -> page (x, y): x = -left, y = forward (the resident faces up, its left on the left)."""
    v = np.asarray(v14).reshape(7, 2)
    return np.column_stack([-v[:, 1], v[:, 0]])


def points_to_page(xy: np.ndarray) -> np.ndarray:
    """(n, 2) points (forward, left) -> page (x, y), as to_page"""
    xy = np.asarray(xy)
    return np.column_stack([-xy[:, 1], xy[:, 0]])


def keypoints(sid: int) -> np.ndarray:
    """(2 mice, 2 xy, 7 keypoints, T) cleaned keypoints of one session"""
    kp, sc = dy.mars_keypoints(sid)
    return smooth_keypoints_simple(qc_confidence(kp.transpose(1, 2, 3, 0), sc.transpose(1, 2, 0))[0], sigma=SIGMA)


def heading_group(h):
    """0 same heading, 1 faces left, 2 opposite, 3 faces right"""
    return np.select([np.abs(h) < np.pi / 4, (h >= np.pi / 4) & (h < 3 * np.pi / 4), np.abs(h) > 3 * np.pi / 4], [0, 1, 2], 3)


@lru_cache(maxsize=None)
def geometry():
    """Per transition, pooled as dyadic.transitions(), on the produced frame: resident (7, 2) and intruder (7, 2) shapes in their own
    frames (px), the intruder centre in the resident frame and the resident centre in the intruder frame (px), the relative heading
    (rad) and its heading group."""
    tr = dy.transitions()
    RS, IS, IR, RI, H = [], [], [], [], []
    for sid, n in zip(tr.sids, tr.n):
        kin = keypoints(sid)
        assert kin.shape[-1] >= n + 1, sid
        Rk = kin[0][..., 1:n + 1].transpose(2, 1, 0)  # (n, 7, 2), frames t + 1
        Ik = kin[1][..., 1:n + 1].transpose(2, 1, 0)
        cR = Rk[:, list(RESIDENT_CENTRE)].mean(1)
        aR = np.arctan2(*(Rk[:, NECK] - Rk[:, TAIL])[:, ::-1].T)
        cI = Ik.mean(1)
        aI = np.arctan2(*(Ik[:, NECK] - cI)[:, ::-1].T)
        RS.append(to_frame(Rk - cR[:, None], aR[:, None]))
        IS.append(to_frame(Ik - cI[:, None], aI[:, None]))
        IR.append(to_frame(cI - cR, aR))
        RI.append(to_frame(cR - cI, aI))
        H.append(wrap(aI - aR))
    H = np.concatenate(H)
    return SimpleNamespace(resident=np.concatenate(RS), intruder=np.concatenate(IS), intruder_in_resident=np.concatenate(IR),
                           resident_in_intruder=np.concatenate(RI), heading=H, group=heading_group(H))


def resultant(a):
    """mean resultant length R and circular mean of angles a"""
    z = np.mean(np.exp(1j * np.asarray(a)))
    return float(abs(z)), float(np.angle(z))


def resident_centred(geo, idx):
    """one group of frames in the resident's frame: the resident's mean shape, the intruder's mean shape at the group's mean position
    and circular-mean heading, the intruder centre on every frame (px, x forward, y left), the R of the intruder's bearing (position
    R) and of the relative heading"""
    pos = geo.intruder_in_resident[idx]
    R_head, h = resultant(geo.heading[idx])
    R_pos, _ = resultant(np.arctan2(pos[:, 1], pos[:, 0]))
    return dict(resident=geo.resident[idx].mean(0), intruder=geo.intruder[idx].mean(0) @ rotation(h).T + pos.mean(0), dots=pos,
                position_R=R_pos, heading_R=R_head)


def _cdiff(a):
    """central difference along the first axis x FPS, NaN at both ends"""
    v = np.full_like(a, np.nan)
    v[1:-1] = (a[2:] - a[:-2]) / 2 * FPS
    return v


@lru_cache(maxsize=None)
def kinematics(sid: int):
    """Per transition of one session, on its produced frame t + 1 (aligned with that session's part of dyadic.transitions()):
    distance between the body centres (px); the resident's chase speed and the intruder's flee speed along the line joining them,
    the resident's forward speed along its own axis and its speed (px/s); the resident's neck and tail base along its own axis from
    the hip midpoint (px, + forward); the resident's hip midpoint relative to the intruder's centroid along the intruder's own axis
    (centroid -> neck, px)."""
    n = dy.coefficients(sid).shape[1]
    kin = keypoints(sid)
    assert kin.shape[-1] >= n + 1, sid
    R, I = kin[0].transpose(2, 1, 0), kin[1].transpose(2, 1, 0)  # (T, 7, 2)
    cR, cI = R[:, list(BODY_CENTRE)].mean(1), I[:, list(BODY_CENTRE)].mean(1)
    vR, vI = _cdiff(cR), _cdiff(cI)
    gap = cI - cR
    dist = np.linalg.norm(gap, axis=1)
    toward = gap / (dist[:, None] + 1e-9)
    axis = R[:, NECK] - R[:, TAIL]
    axis /= np.linalg.norm(axis, axis=1, keepdims=True) + 1e-9
    hips = R[:, list(HIPS)].mean(1)
    cI7 = I.mean(1)
    iaxis = I[:, NECK] - cI7
    iaxis /= np.linalg.norm(iaxis, axis=1, keepdims=True) + 1e-9
    q = dict(distance=dist, chase=np.sum(vR * toward, 1), flee=np.sum(vI * toward, 1), forward=np.sum(vR * axis, 1),
             speed=np.linalg.norm(vR, axis=1), neck=np.sum((R[:, NECK] - hips) * axis, 1), tail=np.sum((R[:, TAIL] - hips) * axis, 1),
             hips_on_intruder=np.sum((hips - cI7) * iaxis, 1))
    return SimpleNamespace(**{k: v[1:n + 1] for k, v in q.items()})
