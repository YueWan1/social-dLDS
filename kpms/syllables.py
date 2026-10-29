"""keypoint-MoSeq syllables (Methods, keypoint-MoSeq baseline): the dyadic fit (kappa = 3e4; Fig 4b, Fig 7e and f; its results.h5 is
in the companion archive, or made by kpms/fit.py) on the transition table of dyadic.py.

Input of the fit: the resident's seven MARS keypoints with their low-confidence samples interpolated (keypoints.clean_calms21, the
same cleaning as the dLDS input) and not smoothed, with unit confidences.

Syllables: the published fit's results.h5, one syllable per video frame; a transition t -> t + 1 carries the syllable of the frame it
produces, like its label (frames.py), so a syllable and a coefficient are compared on the same frames.  Substantive syllables: usage of
at least USAGE_MIN of all frames of the fit (the 28 of Fig 4b).
Angular velocity (Methods, Arena heading and angular velocity): the resident heading keypoint-MoSeq infers is the body-axis angle
atan2(dy, dx) in image pixels (it agrees with the tail base -> neck axis of the cleaned keypoints to a median of 3 deg per session), so
omega = wrap(h_{t+1} - h_t) x 30 x 180 / pi (deg/s) has the sign of Eq. core_heading: omega > 0 is a turn to the resident's left (the
+y side of the egocentric frame).  The mean omega of a syllable is taken over the present transitions that produce it.
Enrichment of a syllable for a behaviour: nulls.circular_shift_enrichment with the syllable as the active set and all present transitions as the
reference; z = (enrichment - null mean) / null s.d.; a syllable is enriched in a behaviour when z > Z_ENRICHED.
"""

from __future__ import annotations

from functools import lru_cache

import h5py
import numpy as np

from dlds_release.data import dyadic as dy, keypoints, paths
from dlds_release.methods import angles as ang, nulls

USAGE_MIN = 0.005  # a syllable is substantive at >= 0.5% of all frames
Z_ENRICHED = 2.0
FPS = 30.0


def resident_keypoints(sid: int) -> np.ndarray:
    """(T, 7, 2) the resident's keypoints of one session as the fit was given them: interpolated, not smoothed, MARS order"""
    clean, _ = keypoints.clean_calms21(*dy.mars_keypoints(sid))
    return clean[:, 0].transpose(0, 2, 1)


@lru_cache(maxsize=None)
def _read(sid: int):
    with h5py.File(paths.moseq_results(), "r") as f:
        g = f[f"mouse{sid:03d}"]
        return g["syllable"][:].astype(int), g["heading"][:].astype(float)


def usage(z) -> np.ndarray:
    """Share of all frames labelled with each syllable index (pooled labels z of a fit, -1 = unlabelled); Methods: a syllable is
    substantive at usage >= USAGE_MIN."""
    z = np.asarray(z, int)
    return np.bincount(z[z >= 0]) / z.size


def fit_summary(results_h5) -> dict:
    """The granularity of one keypoint-MoSeq fit: the median run of one syllable over all sessions (ms), the number of syllables
    observed, the number of substantive syllables (usage >= USAGE_MIN) and the frames."""
    runs, Z = [], []
    with h5py.File(results_h5, "r") as f:
        for k in sorted(f.keys()):
            z = f[k]["syllable"][:].astype(int)
            Z.append(z)
            runs.append(np.diff(np.r_[0, np.flatnonzero(z[1:] != z[:-1]) + 1, z.size]))
    z = np.concatenate(Z)
    u = usage(z)
    return dict(median_ms=float(np.median(np.concatenate(runs)) * 1000 / FPS), observed=int(np.count_nonzero(u)),
                substantive=int(np.sum(u >= USAGE_MIN)), frames=int(z.size), sessions=len(Z))


@lru_cache(maxsize=None)
def substantive() -> tuple[int, ...]:
    """Syllables used on at least USAGE_MIN of all frames of the fit, in increasing index order."""
    with h5py.File(paths.moseq_results(), "r") as f:
        z = np.concatenate([f[k]["syllable"][:] for k in f.keys()]).astype(int)
    return tuple(int(s) for s in np.flatnonzero(usage(z) >= USAGE_MIN))


@lru_cache(maxsize=None)
def on_transitions():
    """Per transition of dyadic.transitions(): the syllable of the produced frame and the resident's angular velocity across the
    transition (deg/s)."""
    tr = dy.transitions()
    Z, W = [], []
    for sid, n in zip(tr.sids, tr.n):
        z, h = _read(sid)
        assert z.size >= n + 1, sid
        Z.append(z[1:n + 1])
        W.append(ang.angular_velocity(h[:n + 1], FPS))
    return np.concatenate(Z), np.concatenate(W)


@lru_cache(maxsize=None)
def mean_omega() -> dict[int, float]:
    """Mean angular velocity (deg/s) of each substantive syllable over the present transitions that produce it."""
    tr = dy.transitions()
    Z, W = on_transitions()
    return {s: float(W[tr.present & (Z == s)].mean()) for s in substantive()}


def enrichment(behaviour: int, n_shift=nulls.N_SHIFT, seed=nulls.SEED) -> dict[int, dict]:
    """Enrichment of every substantive syllable for one behaviour on the present transitions, with its z against the circular-shift
    null of nulls.circular_shift_enrichment."""
    tr = dy.transitions()
    Z, _ = on_transitions()
    out = {}
    for s in substantive():
        r = nulls.circular_shift_enrichment(tr.present & (Z == s), tr.present, tr.labels, tr.bounds, n_shift=n_shift, seed=seed)
        out[s] = dict(enrichment=float(r["enrichment"][behaviour]), z=float((r["enrichment"][behaviour] - r["null_mean"][behaviour])
                                                                            / r["null_sd"][behaviour]),
                      p=float(r["p_upper"][behaviour]), n=int(np.sum(tr.present & (Z == s))))
    return out
