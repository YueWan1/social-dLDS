"""Cleaning of the CalMS21 keypoints, shared by the model input (features/build_feature27_dyadic.py), the two-animal geometry
(geometry.py) and the figures.

CalMS21 (Methods, Preprocessing; the model input and the two-animal geometry of geometry.py): every sample of a keypoint whose
confidence is below CONF_THRESHOLD is replaced, in both coordinates, by linear interpolation in time between the nearest reliable
samples of that keypoint, held constant before the first and after the last one.  A frame on which more than BAD_FRAME_FRACTION of the
14 samples of the two animals are low-confidence is a full-pose failure; it is flagged and interpolated like every other frame.  The
keypoints are then smoothed in time with a Gaussian of KP_SIGMA frames.  clean_calms21 / smooth_calms21 take the arrays of
calms21.load, (T, mouse, xy, keypoint) and (T, mouse, keypoint); qc_confidence / smooth_keypoints_simple do the same on the
time-last layout (mouse, xy, keypoint, T) that configuration.keypoints returns.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

CONF_THRESHOLD, BAD_FRAME_FRACTION = 0.5, 0.6
KP_SIGMA = 1.0  # frames; the CalMS21 keypoint smoothing of the model input


def qc_confidence(
    keypoints: np.ndarray,
    scores: np.ndarray,
    conf_thresh: float = CONF_THRESHOLD,
    bad_frac: float = BAD_FRAME_FRACTION,
) -> tuple[np.ndarray, np.ndarray]:
    """(mouse, xy, keypoint, T) keypoints with their low-confidence samples interpolated, and the (T,) full-pose failure mask;
    scores (mouse, keypoint, T)."""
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
    """Gaussian smoothing in time of (2, 2, 7, T) keypoints (mode 'nearest' at the ends)."""
    if keypoints.shape[:3] != (2, 2, 7):
        raise ValueError(f"Expected (2, 2, 7, T), got {keypoints.shape}")
    if sigma is None or sigma <= 0:
        return keypoints.copy()
    return gaussian_filter1d(keypoints, sigma=sigma, axis=-1, mode="nearest")


def clean_calms21(keypoints: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """qc_confidence on the arrays of calms21.load: (T, mouse, xy, keypoint) keypoints with their low-confidence samples
    interpolated, and the (T,) full-pose failure mask."""
    clean, failure = qc_confidence(keypoints.transpose(1, 2, 3, 0), scores.transpose(1, 2, 0))
    return clean.transpose(3, 0, 1, 2), failure


def smooth_calms21(keypoints: np.ndarray, sigma: float | None = KP_SIGMA) -> np.ndarray:
    """smooth_keypoints_simple on (T, mouse, xy, keypoint) keypoints."""
    return smooth_keypoints_simple(keypoints.transpose(1, 2, 3, 0), sigma).transpose(3, 0, 1, 2)
