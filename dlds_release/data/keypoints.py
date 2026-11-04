"""Cleaning of the CalMS21 keypoints: low-confidence samples interpolated in time, then Gaussian smoothing."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

CONF_THRESHOLD, BAD_FRAME_FRACTION = 0.5, 0.6
KP_SIGMA = 1.0


def qc_confidence(
    keypoints: np.ndarray,
    scores: np.ndarray,
    conf_thresh: float = CONF_THRESHOLD,
    bad_frac: float = BAD_FRAME_FRACTION,
) -> tuple[np.ndarray, np.ndarray]:
    """(mouse, xy, keypoint, T) keypoints with the samples below conf_thresh interpolated, and the (T,) mask of frames where more
    than bad_frac of the samples are below it; scores (mouse, keypoint, T)"""
    clean = keypoints.astype(float).copy()
    failure = (scores < conf_thresh).mean(axis=(0, 1)) > bad_frac
    time = np.arange(keypoints.shape[-1])
    for mouse in range(2):
        for part in range(7):
            bad = scores[mouse, part] < conf_thresh
            good = ~bad
            if bad.any() and good.sum() >= 2:
                for xy in range(2):
                    clean[mouse, xy, part, bad] = np.interp(time[bad], time[good], clean[mouse, xy, part, good])
    return clean, failure


def smooth_keypoints_simple(keypoints: np.ndarray, sigma: float | None = KP_SIGMA) -> np.ndarray:
    if keypoints.shape[:3] != (2, 2, 7):
        raise ValueError(f"Expected (2, 2, 7, T), got {keypoints.shape}")
    if sigma is None or sigma <= 0:
        return keypoints.copy()
    return gaussian_filter1d(keypoints, sigma=sigma, axis=-1, mode="nearest")


def clean_calms21(keypoints: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    clean, failure = qc_confidence(keypoints.transpose(1, 2, 3, 0), scores.transpose(1, 2, 0))
    return clean.transpose(3, 0, 1, 2), failure


def smooth_calms21(keypoints: np.ndarray, sigma: float | None = KP_SIGMA) -> np.ndarray:
    return smooth_keypoints_simple(keypoints.transpose(1, 2, 3, 0), sigma).transpose(3, 0, 1, 2)
