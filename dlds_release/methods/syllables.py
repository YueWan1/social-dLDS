"""keypoint-MoSeq syllables of the dyadic fit (kappa = 3e4; Fig 4b, Fig 7e and f), on the transition table of dyadic.py.

Syllables: the published fit's results.h5, one syllable per video frame; a transition t -> t + 1 carries the syllable of the frame it
produces, like its label (frames.py), so a syllable and a coefficient are compared on the same frames.  Substantive syllables: usage of
at least USAGE_MIN of all frames of the fit (the 28 of Fig 4b).
Angular velocity (Methods, Arena heading and angular velocity): the resident heading keypoint-MoSeq infers is the body-axis angle
atan2(dy, dx) in image pixels (it agrees with the tail base -> neck axis of the cleaned keypoints to a median of 3 deg per session), so
omega = wrap(h_{t+1} - h_t) x 30 x 180 / pi (deg/s) has the sign of Eq. core_heading: omega > 0 is a turn to the resident's left (the
+y side of the egocentric frame).  The mean omega of a syllable is taken over the present transitions that produce it.
Enrichment of a syllable for a behaviour: nulls.label_enrichment with the syllable as the active set and all present transitions as the
reference; z = (enrichment - null mean) / null s.d.; a syllable is enriched in a behaviour when z > Z_ENRICHED.
"""

from __future__ import annotations

from functools import lru_cache

import h5py
import numpy as np

from ..data import dyadic as dy, paths

from . import geometry as gm, nulls

USAGE_MIN = 0.005
Z_ENRICHED = 2.0
FPS = 30.0


@lru_cache(maxsize=None)
def _read(sid: int):
    with h5py.File(paths.moseq_results("dyadic"), "r") as f:
        g = f[f"mouse{sid:03d}"]
        return g["syllable"][:].astype(int), g["heading"][:].astype(float)


def usage(z) -> np.ndarray:
    """Share of all frames labelled with each syllable index (pooled labels z of a fit, -1 = unlabelled); Methods: a syllable is
    substantive at usage >= USAGE_MIN.  Also the single-mouse fit (single.syllables, Fig 1c)."""
    z = np.asarray(z, int)
    return np.bincount(z[z >= 0]) / z.size


@lru_cache(maxsize=None)
def substantive() -> tuple[int, ...]:
    """Syllables used on at least USAGE_MIN of all frames of the fit, in increasing index order."""
    with h5py.File(paths.moseq_results("dyadic"), "r") as f:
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
        W.append(np.degrees(gm.wrap(np.diff(h[:n + 1]))) * FPS)
    return np.concatenate(Z), np.concatenate(W)


@lru_cache(maxsize=None)
def mean_omega() -> dict[int, float]:
    """Mean angular velocity (deg/s) of each substantive syllable over the present transitions that produce it."""
    tr = dy.transitions()
    Z, W = on_transitions()
    return {s: float(W[tr.present & (Z == s)].mean()) for s in substantive()}


def enrichment(behaviour: int, n_shift=nulls.N_SHIFT, seed=nulls.SEED) -> dict[int, dict]:
    """Enrichment of every substantive syllable for one behaviour on the present transitions, with its z against the circular-shift
    null of nulls.label_enrichment."""
    tr = dy.transitions()
    Z, _ = on_transitions()
    out = {}
    for s in substantive():
        r = nulls.label_enrichment(tr.present & (Z == s), tr.present, tr.labels, tr.bounds, n_shift=n_shift, seed=seed)
        out[s] = dict(enrichment=float(r["enrichment"][behaviour]), z=float((r["enrichment"][behaviour] - r["null_mean"][behaviour])
                                                                            / r["null_sd"][behaviour]),
                      p=float(r["p_upper"][behaviour]), n=int(np.sum(tr.present & (Z == s))))
    return out
