"""Cleaning of the CalMS21 keypoints, shared by the dyadic model input (features/build_feature27_dyadic.py) and the two-animal geometry
of the figures (geometry.py).  Moved here unchanged from features/build_feature27_dyadic.py (2026-10-27).

Low-confidence samples (score < 0.5) of each keypoint are interpolated linearly in time (held at the ends); frames on which more than
60% of the samples are low-confidence are flagged.  Keypoints are then smoothed in time with a Gaussian (sigma in frames).
Arrays are (mouse 2, xy 2, keypoint 7, T); scores (mouse 2, keypoint 7, T).
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

CONF_THRESHOLD, BAD_FRAME_FRACTION = 0.5, 0.6


def qc_confidence(
    keypoints: np.ndarray,
    scores: np.ndarray,
    label: np.ndarray | None = None,
    conf_thresh: float = CONF_THRESHOLD,
    bad_frac: float = BAD_FRAME_FRACTION,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Interpolate low-confidence samples and return the majority-bad frame mask."""
    clean = keypoints.astype(float).copy()
    bad_mask = (scores < conf_thresh).mean(axis=(0, 1)) > bad_frac
    time = np.arange(keypoints.shape[-1])

    for mouse in range(2):
        for part in range(7):
            bad = scores[mouse, part] < conf_thresh
            good = ~bad
            if bad.any() and good.sum() >= 2:
                for xy in range(2):
                    clean[mouse, xy, part, bad] = np.interp(
                        time[bad], time[good], clean[mouse, xy, part, good]
                    )

    if label is None:
        return clean, None, bad_mask
    label_clean = np.asarray(label).copy()
    good = ~bad_mask
    if bad_mask.any() and good.sum() >= 2:
        label_clean[bad_mask] = np.rint(
            np.interp(time[bad_mask], time[good], label_clean[good].astype(float))
        ).astype(label_clean.dtype)
    return clean, label_clean, bad_mask


def smooth_keypoints_simple(
    keypoints: np.ndarray, sigma: float | None = 2.0
) -> np.ndarray:
    """Gaussian-smooth ``(2, 2, 7, T)`` keypoints along time."""
    if keypoints.shape[:3] != (2, 2, 7):
        raise ValueError(f"Expected (2, 2, 7, T), got {keypoints.shape}")
    if sigma is None or sigma <= 0:
        return keypoints.copy()
    return gaussian_filter1d(keypoints, sigma=sigma, axis=-1, mode="nearest")
