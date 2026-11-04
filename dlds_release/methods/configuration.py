"""Where the two animals are relative to each other and how they move, from the CalMS21 keypoints (smoothed, sigma 1 frame).
Each animal's frame: origin at the centroid of its 7 keypoints, x to its neck, y to its left; everything is read on t + 1."""

from __future__ import annotations

from functools import lru_cache
from types import SimpleNamespace

import numpy as np

from ..data import dyadic as dy
from ..data.keypoints import qc_confidence, smooth_keypoints_simple
from .angles import FPS, resultant, rotation, to_frame, wrap

SIGMA = 1.0
HIPS = (4, 5)
GROUPS = ("same heading", "faces left", "opposite", "faces right")
NECK, TAIL = 3, 6


def keypoints(sid: int) -> np.ndarray:
    """(2 mice, 2 xy, 7 keypoints, T) cleaned keypoints of one session"""
    kp, sc = dy.mars_keypoints(sid)
    return smooth_keypoints_simple(qc_confidence(kp.transpose(1, 2, 3, 0), sc.transpose(1, 2, 0))[0], sigma=SIGMA)


def heading_group(h):
    """0 same heading, 1 faces left, 2 opposite, 3 faces right"""
    return np.select([np.abs(h) < np.pi / 4, (h >= np.pi / 4) & (h < 3 * np.pi / 4), np.abs(h) > 3 * np.pi / 4], [0, 1, 2], 3)


@lru_cache(maxsize=None)
def two_animals():
    """Per transition on t + 1, pooled as dyadic.transitions(): both shapes (n, 7, 2) in their own frames, each centre in the
    other's frame (px), the relative heading h = intruder - resident angle (rad) and its heading group"""
    tr = dy.transitions()
    RS, IS, IR, RI, H = [], [], [], [], []
    for sid, n in zip(tr.sids, tr.n):
        kin = keypoints(sid)
        assert kin.shape[-1] >= n + 1, sid
        Rk = kin[0][..., 1:n + 1].transpose(2, 1, 0)  # (n, 7, 2), frames t + 1
        Ik = kin[1][..., 1:n + 1].transpose(2, 1, 0)
        cR = Rk.mean(1)
        aR = np.arctan2(*(Rk[:, NECK] - cR)[:, ::-1].T)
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


def resident_centred(geo, idx):
    """One group of frames in the resident's frame (px, x forward, y left): mean shapes (the intruder's at its mean position and
    heading), intruder centres, R and mean of the intruder's bearing (rad, + = the resident's left) and R of the heading"""
    pos = geo.intruder_in_resident[idx]
    R_head, h = resultant(geo.heading[idx])
    R_pos, b = resultant(np.arctan2(pos[:, 1], pos[:, 0]))
    return dict(resident=geo.resident[idx].mean(0), intruder=geo.intruder[idx].mean(0) @ rotation(h).T + pos.mean(0), dots=pos,
                position_R=R_pos, position_mean=b, heading_R=R_head)


def _cdiff(a):
    """central difference along the first axis x FPS, NaN at both ends"""
    v = np.full_like(a, np.nan)
    v[1:-1] = (a[2:] - a[:-2]) / 2 * FPS
    return v


@lru_cache(maxsize=None)
def kinematics(sid: int):
    """Per transition of one session on t + 1 (px, px/s): centroid distance, chase / flee speed along the line joining them,
    forward speed, speed; neck and tail from the hip midpoint on the resident's x axis, hips_on_intruder on the intruder's"""
    n = dy.coefficients(sid).shape[1]
    kin = keypoints(sid)
    assert kin.shape[-1] >= n + 1, sid
    R, I = kin[0].transpose(2, 1, 0), kin[1].transpose(2, 1, 0)  # (T, 7, 2)
    cR, cI = R.mean(1), I.mean(1)
    vR, vI = _cdiff(cR), _cdiff(cI)
    gap = cI - cR
    dist = np.linalg.norm(gap, axis=1)
    toward = gap / (dist[:, None] + 1e-9)
    axis = R[:, NECK] - cR
    axis /= np.linalg.norm(axis, axis=1, keepdims=True) + 1e-9
    hips = R[:, list(HIPS)].mean(1)
    iaxis = I[:, NECK] - cI
    iaxis /= np.linalg.norm(iaxis, axis=1, keepdims=True) + 1e-9
    q = dict(distance=dist, chase=np.sum(vR * toward, 1), flee=np.sum(vI * toward, 1), forward=np.sum(vR * axis, 1),
             speed=np.linalg.norm(vR, axis=1), neck=np.sum((R[:, NECK] - hips) * axis, 1), tail=np.sum((R[:, TAIL] - hips) * axis, 1),
             hips_on_intruder=np.sum((hips - cI) * iaxis, 1))
    return SimpleNamespace(**{k: v[1:n + 1] for k, v in q.items()})
