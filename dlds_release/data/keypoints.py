"""Cleaning of tracked keypoints (Methods, "Preprocessing"), arrays (T, animal, keypoint, xy) px with confidences (T, animal,
keypoint): outlying keypoints lose their confidence, low-confidence samples are interpolated in time, then Gaussian smoothing."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

CONF_THRESHOLD, BAD_FRAME_FRACTION = 0.5, 0.6
OUTLIER_MAD = 6.0
LONG_GAP = 30  # frames (1 s): a run of low-confidence samples longer than this is a long gap


def mark_outliers(keypoints, confidence, scale=OUTLIER_MAD):
    """the confidences with 0 where a keypoint lies farther from the frame's median keypoint than its session median distance plus
    scale median absolute deviations"""
    d = np.linalg.norm(keypoints - np.median(keypoints, axis=2, keepdims=True), axis=-1)
    median = np.median(d, axis=0)
    confidence = confidence.copy()
    confidence[d > median + scale * np.median(np.abs(d - median), axis=0)] = 0.0
    return confidence


def clean(keypoints, confidence, conf_thresh=CONF_THRESHOLD, bad_frac=BAD_FRAME_FRACTION):
    """(the keypoints with every sample below conf_thresh or not finite interpolated in time, the frames where more than bad_frac
    of the samples are)"""
    kp = keypoints.astype(float)
    low = (confidence < conf_thresh) | ~np.isfinite(kp).all(-1)
    time = np.arange(len(kp))
    for a in range(kp.shape[1]):
        for k in range(kp.shape[2]):
            bad = low[:, a, k]
            if bad.any() and (~bad).sum() >= 2:
                for xy in range(2):
                    kp[bad, a, k, xy] = np.interp(time[bad], time[~bad], kp[~bad, a, k, xy])
    return kp, low.mean(axis=(1, 2)) > bad_frac


def smooth(keypoints, sigma):
    return gaussian_filter1d(keypoints, sigma=sigma, axis=0, mode="nearest") if sigma else keypoints


def long_gap_fraction(bad, min_gap=LONG_GAP):
    edges = np.diff(np.r_[False, bad, False].astype(int))
    lengths = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
    return float(lengths[lengths > min_gap].sum() / len(bad))
