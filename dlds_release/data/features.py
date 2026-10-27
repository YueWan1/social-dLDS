"""Methods, Egocentric interaction feature encoding: the layout of the model state and the observation map D (Supp. Note S1).

Dyadic state (27-D, built by features/build_feature27_dyadic.py): SELF 0:14 the resident's pose (nose, left ear, right ear, neck,
left hip, right hip, tail base, each (forward, left) in its egocentric frame), DIST 14:25 the eleven inter-animal distances, DIRC
25:27 the intruder's direction in the resident's frame.  The read-out rows of the paper take SELF and DIST as input (INPUT).
Single-mouse state (16-D, features/build_feature16_single_mouse.py): eight keypoints, each (forward, left).

x = D^-1 y: each dimension divided by its temporal s.d. (floor 1e-3), then the whole session by the 99th percentile of |x| (floor
1e-6); one D per session, the same as the fits (julia/drivers/profiles.jl).  pixels_per_unit gives the diagonal of D.
"""

from __future__ import annotations

import numpy as np

SELF, DIST, DIRC = slice(0, 14), slice(14, 25), slice(25, 27)
INPUT = slice(0, 25)  # SELF and DIST: the input columns of every read-out row (result_6, Eq. general)
BLOCKS = {"SELF": SELF, "DIST": DIST, "DIRC": DIRC}
BLOCK_PAIRS = [(r, s) for r in BLOCKS for s in BLOCKS]  # (target, source), row-major: SELF<-SELF, SELF<-DIST, ...
# the eleven distances in feature order: the same keypoint on both mice (centroid, nose, ears, neck, hips, tail base), then the
# resident's nose to the intruder's head centroid, body centroid and tail base; every distance plot uses DIST_ORDER (centroid
# first, then from tail to nose, then nose to intruder; user 2026-09-23)
DIST_NAMES = ("cent", "nose", "l ear", "r ear", "neck", "l hip", "r hip", "tail", "n–I head", "n–I body", "n–I tail")
DIST_ORDER = (0, 7, 5, 6, 4, 2, 3, 1, 8, 9, 10)
SELF_PARTS = ("nose", "l_ear", "r_ear", "neck", "l_hip", "r_hip", "tail")  # the seven SELF keypoints, each (forward, left)
SINGLE_PARTS = ("spine4", "spine3", "spine2", "spine1", "head", "nose", "r_ear", "l_ear")


def normalise(y: np.ndarray) -> np.ndarray:
    """x = D^-1 y for one session; y is (dimensions, frames) in px"""
    x = y.astype(float) / np.maximum(np.std(y, axis=1, ddof=1, keepdims=True), 1e-3)
    return x / max(np.quantile(np.abs(x), 0.99), 1e-6)


def pixels_per_unit(y: np.ndarray) -> np.ndarray:
    """the diagonal of D for one session: px per normalised unit, per dimension"""
    sd = np.maximum(np.std(y.astype(float), axis=1, ddof=1), 1e-3)
    return sd * max(np.quantile(np.abs(y / sd[:, None]), 0.99), 1e-6)
