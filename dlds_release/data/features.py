"""The model input (Methods, "Egocentric interaction feature encoding"): the focal animal's keypoints in its own frame (SELF) and,
with a partner, the distances to it (DIST) and its direction (DIRC); and the per-session normalisation of the state."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d


def encode(keypoints, origin="mean", axis=(None, -1), partner=None, pose_sigma=None, eps=1e-8):
    """(D, T) state in px from cleaned keypoints (T, animal, keypoint, xy).  SELF: animal 0's keypoints, (forward, left) each, about
    its origin (the mean or median of its keypoints) with x towards keypoint axis[1] from keypoint axis[0] (None: the origin),
    smoothed in time with pose_sigma.  With partner (keypoints nose, tail and the head and body groups): the centroid, matched,
    nose-head, nose-body and nose-tail distances to animal 1 (DIST) and animal 1's centroid in the frame (DIRC)."""
    focal = keypoints[:, 0].astype(float)
    T, K = focal.shape[:2]
    centre = np.nanmean(focal, axis=1) if origin == "mean" else np.median(focal, axis=1)
    heading = focal[:, axis[1]] - (centre if axis[0] is None else focal[:, axis[0]])
    heading /= np.linalg.norm(heading, axis=1, keepdims=True) + eps
    cos, sin = heading.T

    def to_ego(v):
        shape = (T,) + (1,) * (v.ndim - 2)
        c, s = cos.reshape(shape), sin.reshape(shape)
        return np.stack((c * v[..., 0] + s * v[..., 1], -s * v[..., 0] + c * v[..., 1]), axis=-1)

    def distance(a, b):
        return np.sqrt(np.sum((a - b) ** 2, axis=-1) + eps)

    y = [to_ego(focal - centre[:, None]).reshape(T, 2 * K).T]
    if partner:
        other = keypoints[:, 1].astype(float)
        centre_o, nose = np.nanmean(other, axis=1), focal[:, partner["nose"]]
        y += [distance(centre, centre_o)[None], distance(focal, other).T,
              distance(nose, np.nanmean(other[:, partner["head"]], axis=1))[None],
              distance(nose, np.nanmean(other[:, partner["body"]], axis=1))[None], distance(nose, other[:, partner["tail"]])[None],
              to_ego(centre_o - centre).T]
    y = np.vstack(y)
    if pose_sigma:
        y[:2 * K] = gaussian_filter1d(y[:2 * K], sigma=pose_sigma, axis=1, mode="nearest")
    return y


def normalise(y: np.ndarray) -> np.ndarray:
    """the dLDS input x = y / std / q99 of one session"""
    x = y.astype(float) / np.maximum(np.std(y, axis=1, ddof=1, keepdims=True), 1e-3)
    return x / max(np.quantile(np.abs(x), 0.99), 1e-6)


def pixels_per_unit(y: np.ndarray) -> np.ndarray:
    sd = np.maximum(np.std(y.astype(float), axis=1, ddof=1), 1e-3)
    return sd * max(np.quantile(np.abs(y / sd[:, None]), 0.99), 1e-6)
