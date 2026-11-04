"""The 27-D state of one session (FEATURE27): the resident's pose in its own frame (SELF), eleven distances to the intruder
(DIST) and the intruder's position in the resident's frame (DIRC); and its normalisation."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

SELF, DIST, DIRC = slice(0, 14), slice(14, 25), slice(25, 27)
INPUT = slice(0, 25)
BLOCKS = {"SELF": SELF, "DIST": DIST, "DIRC": DIRC}
BLOCK_PAIRS = [(r, s) for r in BLOCKS for s in BLOCKS]
DIST_NAMES = ("cent", "nose", "l ear", "r ear", "neck", "l hip", "r hip", "tail", "n–I head", "n–I body", "n–I tail")
DIST_ORDER = (0, 7, 5, 6, 4, 2, 3, 1, 8, 9, 10)
SELF_PARTS = ("nose", "l_ear", "r_ear", "neck", "l_hip", "r_hip", "tail")
FEATURE_NAMES = tuple(f"{p} {a}" for p in SELF_PARTS for a in ("fwd", "left")) + DIST_NAMES + ("intruder fwd", "intruder left")
POSE_SIGMA = 0.5
NECK, NOSE, TAIL = 3, 0, 6
INTRUDER_HEAD, INTRUDER_BODY = (1, 0, 2, 3), (3, 4, 6, 5)


def encode_dyadic(keypoints: np.ndarray, pose_sigma: float | None = POSE_SIGMA, eps: float = 1e-8) -> np.ndarray:
    """(27, T) state y in px from cleaned, smoothed (T, mouse, xy, keypoint) keypoints (mouse 0 the resident)"""
    resident = keypoints[:, 0].transpose(0, 2, 1).astype(float)
    intruder = keypoints[:, 1].transpose(0, 2, 1).astype(float)
    T = len(resident)
    centre_r, centre_i = np.nanmean(resident, axis=1), np.nanmean(intruder, axis=1)

    def distance(a, b):
        return np.sqrt(np.sum((a - b) ** 2, axis=-1) + eps)

    heading = resident[:, NECK] - centre_r
    heading /= np.linalg.norm(heading, axis=1, keepdims=True) + eps
    cos, sin = heading.T

    def to_ego(v):
        shape = (T,) + (1,) * (v.ndim - 2)
        c, s_ = cos.reshape(shape), sin.reshape(shape)
        return np.stack((c * v[..., 0] + s_ * v[..., 1], -s_ * v[..., 0] + c * v[..., 1]), axis=-1)

    nose = resident[:, NOSE]
    y = np.vstack((
        to_ego(resident - centre_r[:, None]).reshape(T, 14).T,
        distance(centre_r, centre_i)[None],
        distance(resident, intruder).T,
        distance(nose, np.nanmean(intruder[:, INTRUDER_HEAD], axis=1))[None],
        distance(nose, np.nanmean(intruder[:, INTRUDER_BODY], axis=1))[None],
        distance(nose, intruder[:, TAIL])[None],
        to_ego(centre_i - centre_r).T,
    ))
    if pose_sigma is not None and pose_sigma > 0:
        y[SELF] = gaussian_filter1d(y[SELF], sigma=pose_sigma, axis=1, mode="nearest")
    return y


def normalise(y: np.ndarray) -> np.ndarray:
    """the dLDS input x = y / std / q99 of one session"""
    x = y.astype(float) / np.maximum(np.std(y, axis=1, ddof=1, keepdims=True), 1e-3)
    return x / max(np.quantile(np.abs(x), 0.99), 1e-6)


def pixels_per_unit(y: np.ndarray) -> np.ndarray:
    """px per unit of x for each of the 27 dimensions (std x q99), one session"""
    sd = np.maximum(np.std(y.astype(float), axis=1, ddof=1), 1e-3)
    return sd * max(np.quantile(np.abs(y / sd[:, None]), 0.99), 1e-6)
