"""Methods, Egocentric interaction feature encoding: the layout of the model state and the observation map D.

Dyadic state (27-D, built by features/build_feature27_dyadic.py): SELF 0:14 the resident's pose (nose, left ear, right ear, neck,
left hip, right hip, tail base, each (forward, left) in its egocentric frame), DIST 14:25 the eleven inter-animal distances, DIRC
25:27 the intruder's direction in the resident's frame.  The output rows of the paper take SELF and DIST as input (INPUT).

encode_dyadic builds the 27-D raw feature y of one session from its cleaned, smoothed keypoints (keypoints.clean_calms21,
smooth_calms21): the resident's frame has its origin at the centroid of its seven keypoints and its forward axis from the centroid to
the neck; SELF is the resident's keypoints in that frame, DIST the eleven distances in px, DIRC the intruder's centroid in that frame;
SELF is then smoothed in time with a Gaussian of POSE_SIGMA frames (Methods, Post-encoding smoothing).

x = D^-1 y: each dimension divided by its temporal s.d. (floor 1e-3), then the whole session by the 99th percentile of |x| (floor
1e-6); one D per session, the same as the fits (julia/drivers/profiles.jl).  pixels_per_unit gives the diagonal of D.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

SELF, DIST, DIRC = slice(0, 14), slice(14, 25), slice(25, 27)
INPUT = slice(0, 25)  # SELF and DIST: the input columns of every output row
BLOCKS = {"SELF": SELF, "DIST": DIST, "DIRC": DIRC}
BLOCK_PAIRS = [(r, s) for r in BLOCKS for s in BLOCKS]  # (target, source), row-major: SELF<-SELF, SELF<-DIST, ...
# the eleven distances in feature order: the same keypoint on both mice (centroid, nose, ears, neck, hips, tail base), then the
# resident's nose to the intruder's head centroid, body centroid and tail base; every distance plot uses DIST_ORDER (centroid
# first, then from tail to nose, then nose to intruder)
DIST_NAMES = ("cent", "nose", "l ear", "r ear", "neck", "l hip", "r hip", "tail", "n–I head", "n–I body", "n–I tail")
DIST_ORDER = (0, 7, 5, 6, 4, 2, 3, 1, 8, 9, 10)
SELF_PARTS = ("nose", "l_ear", "r_ear", "neck", "l_hip", "r_hip", "tail")  # the seven SELF keypoints, each (forward, left)
FEATURE_NAMES = tuple(f"{p} {a}" for p in SELF_PARTS for a in ("fwd", "left")) + DIST_NAMES + ("intruder fwd", "intruder left")
POSE_SIGMA = 0.5  # frames; the post-encoding smoothing of SELF
NECK, NOSE, TAIL = 3, 0, 6
# the intruder's head (ears, nose, neck) and body (neck, hips, tail base) centroids, averaged in this order (that of the published
# inputs; the order changes the last bit of a mean)
INTRUDER_HEAD, INTRUDER_BODY = (1, 0, 2, 3), (3, 4, 6, 5)


def encode_dyadic(keypoints: np.ndarray, pose_sigma: float | None = POSE_SIGMA, eps: float = 1e-8) -> np.ndarray:
    """(27, T) raw feature y of one session from (T, mouse, xy, keypoint) keypoints in px (mouse 0 the resident)."""
    resident = keypoints[:, 0].transpose(0, 2, 1).astype(float)  # (T, keypoint, xy)
    intruder = keypoints[:, 1].transpose(0, 2, 1).astype(float)
    T = len(resident)
    centre_r, centre_i = np.nanmean(resident, axis=1), np.nanmean(intruder, axis=1)

    def distance(a, b):
        return np.sqrt(np.sum((a - b) ** 2, axis=-1) + eps)

    heading = resident[:, NECK] - centre_r
    heading /= np.linalg.norm(heading, axis=1, keepdims=True) + eps
    cos, sin = heading.T

    def to_ego(v):  # rotate (T, ..., 2) arena vectors by -phi_t: (forward, left)
        shape = (T,) + (1,) * (v.ndim - 2)
        c, s_ = cos.reshape(shape), sin.reshape(shape)
        return np.stack((c * v[..., 0] + s_ * v[..., 1], -s_ * v[..., 0] + c * v[..., 1]), axis=-1)

    nose = resident[:, NOSE]
    y = np.vstack((
        to_ego(resident - centre_r[:, None]).reshape(T, 14).T,                       # SELF
        distance(centre_r, centre_i)[None],                                            # DIST: centroids,
        distance(resident, intruder).T,                                                #   the same keypoint on both mice,
        distance(nose, np.nanmean(intruder[:, INTRUDER_HEAD], axis=1))[None],          #   resident nose to intruder head,
        distance(nose, np.nanmean(intruder[:, INTRUDER_BODY], axis=1))[None],          #   body
        distance(nose, intruder[:, TAIL])[None],                                       #   and tail base
        to_ego(centre_i - centre_r).T,                                                 # DIRC
    ))
    if pose_sigma is not None and pose_sigma > 0:
        y[SELF] = gaussian_filter1d(y[SELF], sigma=pose_sigma, axis=1, mode="nearest")
    return y


def normalise(y: np.ndarray) -> np.ndarray:
    """x = D^-1 y for one session; y is (dimensions, frames) in px"""
    x = y.astype(float) / np.maximum(np.std(y, axis=1, ddof=1, keepdims=True), 1e-3)
    return x / max(np.quantile(np.abs(x), 0.99), 1e-6)


def pixels_per_unit(y: np.ndarray) -> np.ndarray:
    """the diagonal of D for one session: px per normalised unit, per dimension"""
    sd = np.maximum(np.std(y.astype(float), axis=1, ddof=1), 1e-3)
    return sd * max(np.quantile(np.abs(y / sd[:, None]), 0.99), 1e-6)
