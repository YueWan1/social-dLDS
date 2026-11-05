"""Cleaning of the CalMS21 keypoints (T, mouse, xy, keypoint): low-confidence samples interpolated in time, then Gaussian smoothing."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

CONF_THRESHOLD, BAD_FRAME_FRACTION = 0.5, 0.6
KP_SIGMA = 1.0


def clean(keypoints: np.ndarray, scores: np.ndarray, conf_thresh: float = CONF_THRESHOLD, bad_frac: float = BAD_FRAME_FRACTION):
    """(keypoints with the samples below conf_thresh interpolated in time, the frames where more than bad_frac of them are below)"""
    kp = keypoints.astype(float)
    low = scores < conf_thresh  # (T, mouse, keypoint)
    time = np.arange(len(kp))
    for m in range(kp.shape[1]):
        for k in range(kp.shape[3]):
            bad = low[:, m, k]
            if bad.any() and (~bad).sum() >= 2:
                for xy in range(2):
                    kp[bad, m, xy, k] = np.interp(time[bad], time[~bad], kp[~bad, m, xy, k])
    return kp, low.mean(axis=(1, 2)) > bad_frac


def smooth(keypoints: np.ndarray, sigma: float | None = KP_SIGMA) -> np.ndarray:
    return gaussian_filter1d(keypoints, sigma=sigma, axis=0, mode="nearest") if sigma else keypoints.copy()
