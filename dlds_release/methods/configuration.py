"""Where two animals are relative to each other and how they move (Methods, "Partner geometry and kinematics"), from their keypoints
(n, 7, 2) px in the MARS order.  Each animal's frame: origin at the centroid of its 7 keypoints, x towards its neck, y to its left."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from .angles import FPS, resultant, to_frame, wrap

NECK, TAIL, HIPS = 3, 6, (4, 5)
GROUPS = ("same heading", "faces left", "opposite", "faces right")


def heading_group(h):
    """0 same heading, 1 faces left, 2 opposite, 3 faces right"""
    return np.select([np.abs(h) < np.pi / 4, (h >= np.pi / 4) & (h < 3 * np.pi / 4), np.abs(h) > 3 * np.pi / 4], [0, 1, 2], 3)


def two_animals(resident, intruder):
    """per frame: both shapes in their own frames, each centre in the other's frame (px), the relative heading h = intruder -
    resident angle (rad) and its heading group"""
    cR, cI = resident.mean(1), intruder.mean(1)
    aR = np.arctan2(*(resident[:, NECK] - cR)[:, ::-1].T)
    aI = np.arctan2(*(intruder[:, NECK] - cI)[:, ::-1].T)
    h = wrap(aI - aR)
    return SimpleNamespace(resident=to_frame(resident - cR[:, None], aR[:, None]), intruder=to_frame(intruder - cI[:, None], aI[:, None]),
                           intruder_in_resident=to_frame(cI - cR, aR), resident_in_intruder=to_frame(cR - cI, aI), heading=h,
                           group=heading_group(h))


def group_summary(geo, idx):
    """frames idx of two_animals() in the resident's frame: the mean shapes (the intruder's at its mean position and heading), the
    intruder centres and the R of the intruder's bearing"""
    pos = geo.intruder_in_resident[idx]
    h = resultant(geo.heading[idx])[1]
    turn = np.array([[np.cos(h), -np.sin(h)], [np.sin(h), np.cos(h)]])
    return dict(resident=geo.resident[idx].mean(0), intruder=geo.intruder[idx].mean(0) @ turn.T + pos.mean(0), dots=pos,
                position_R=resultant(np.arctan2(pos[:, 1], pos[:, 0]))[0])


def kinematics(resident, intruder, fps=FPS):
    """per frame of a session (px, px/s): the centroid distance, the chase and flee speeds along the line joining the centroids,
    the resident's speed, and its neck and tail base from the hip midpoint along its body axis (NaN speeds at both ends)"""
    def cdiff(a):
        v = np.full_like(a, np.nan)
        v[1:-1] = (a[2:] - a[:-2]) / 2 * fps
        return v

    cR, cI = resident.mean(1), intruder.mean(1)
    vR, vI = cdiff(cR), cdiff(cI)
    gap = cI - cR
    dist = np.linalg.norm(gap, axis=1)
    toward = gap / (dist[:, None] + 1e-9)
    axis = resident[:, NECK] - cR
    axis /= np.linalg.norm(axis, axis=1, keepdims=True) + 1e-9
    hips = resident[:, list(HIPS)].mean(1)
    return dict(distance=dist, chase=np.sum(vR * toward, 1), flee=np.sum(vI * toward, 1), speed=np.linalg.norm(vR, axis=1),
                neck=np.sum((resident[:, NECK] - hips) * axis, 1), tail=np.sum((resident[:, TAIL] - hips) * axis, 1))
