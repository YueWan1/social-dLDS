"""The syllables of the dyadic keypoint-MoSeq fit (kappa = 3e4) on the transitions of dyadic.py: usage, angular velocity and
enrichment, and the resident keypoints the fit was given."""

from __future__ import annotations

from functools import lru_cache

import h5py
import numpy as np

from dlds_release.data import dyadic as dy, keypoints, paths
from dlds_release.methods import angles as ang, nulls

USAGE_MIN = 0.005  # a syllable is substantive at >= 0.5% of all frames
P_ENRICHED = 0.05  # a syllable is enriched in a behaviour at a circular-shift p (upper tail) below this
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
    """the share of all frames in each syllable index (z: the pooled labels of a fit, -1 = unlabelled)"""
    z = np.asarray(z, int)
    return np.bincount(z[z >= 0]) / z.size


def fit_summary(results_h5) -> dict:
    """the granularity of a fit: median syllable run (ms), syllables observed, substantive syllables, frames and sessions"""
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
    """the syllables used on at least USAGE_MIN of all frames of the fit, in index order"""
    with h5py.File(paths.moseq_results(), "r") as f:
        z = np.concatenate([f[k]["syllable"][:] for k in f.keys()]).astype(int)
    return tuple(int(s) for s in np.flatnonzero(usage(z) >= USAGE_MIN))


@lru_cache(maxsize=None)
def on_transitions():
    """per transition t -> t + 1: the syllable of the produced frame (as for the labels) and the resident's angular velocity
    (deg/s, > 0 a turn to the resident's left)"""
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
    """the mean angular velocity (deg/s) of each substantive syllable over the present transitions that produce it"""
    tr = dy.transitions()
    Z, W = on_transitions()
    return {s: float(W[tr.present & (Z == s)].mean()) for s in substantive()}


def enrichment(behaviour: int, n_shift=nulls.N_SHIFT, seed=nulls.SEED) -> dict[int, dict]:
    """{syllable: its enrichment for the behaviour on the present transitions, circular-shift p (upper tail) and n}"""
    tr = dy.transitions()
    Z, _ = on_transitions()
    out = {}
    for s in substantive():
        r = nulls.circular_shift_enrichment(tr.present & (Z == s), tr.present, tr.labels, tr.bounds, n_shift=n_shift, seed=seed)
        out[s] = dict(enrichment=float(r["enrichment"][behaviour]), p=float(r["p_upper"][behaviour]), n=int(np.sum(tr.present & (Z == s))))
    return out
