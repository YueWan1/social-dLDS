"""The single-mouse dataset (open-field recordings released with keypoint-MoSeq, the five sessions that pass tracking QC, fitted
jointly): what is on disk and how to read it, written once.

Operators are named by their array slot: f_14 = Fs[14] (forward hold), f_2 = Fs[2] (strong turn), f_6 = Fs[6] (weaker turn); the
dyadic dictionary instead names f_k = F[k - 1]; the two fits are independent.  State: 16-D egocentric pose (features.SINGLE_PARTS,
each (forward, left)), normalised per session (features.normalise).  Frames: frames.py; every transition is valid.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from . import frames, paths
from .features import normalise

FORWARD_HOLD, STRONG_TURN, WEAK_TURN = 14, 2, 6
OPERATORS = (FORWARD_HOLD, STRONG_TURN, WEAK_TURN)
READOUT_KIND = {FORWARD_HOLD: "eig1", STRONG_TURN: "eig2", WEAK_TURN: "eig2"}  # Eq. core_dpred: one / two leading real eigenvalues


@lru_cache(maxsize=None)
def dictionary() -> np.ndarray:
    """(15, 16, 16) single-mouse operators."""
    return np.load(paths.single_dictionary())


@lru_cache(maxsize=None)
def sessions() -> tuple[str, ...]:
    """the five sessions that pass tracking QC (Methods), fitted jointly"""
    return tuple(sorted(p.stem[3:] for p in paths.single_fit_dir().glob("cs_*.npy")))


def coefficients(sid: str) -> np.ndarray:
    """(15, T - 1) coefficients of one session; column t is the step x_t -> x_{t+1}."""
    return np.load(paths.single_fit_dir() / f"cs_{sid}.npy")


@lru_cache(maxsize=None)
def features_raw(sid: str) -> np.ndarray:
    """(16, T) egocentric pose in px before normalisation."""
    return np.load(paths.feature16_dir() / f"FEATURE16_kpmoseq_{sid}.npy")


@lru_cache(maxsize=None)
def transitions():
    """The transition table of the five sessions (frames.table): sids, n, bounds, session, valid (all True), XI / XO (normalised
    pose on the input / produced frame)."""
    sids = sessions()
    n = [coefficients(s).shape[1] for s in sids]
    XI, XO = [], []
    for s, k in zip(sids, n):
        x = normalise(features_raw(s))
        assert x.shape[1] == k + 1, f"{s}: {x.shape[1]} frames for {k} transitions"
        XI.append(x[:, :k])
        XO.append(x[:, 1:k + 1])
    return frames.table(sids, n, [np.ones(k, bool) for k in n], XI=XI, XO=XO)


def pooled_coefficients() -> np.ndarray:
    return np.concatenate([coefficients(s) for s in sessions()], 1)


def syllables(sid: str) -> np.ndarray:
    """(T,) keypoint-MoSeq syllable of each frame of one session (the kappa = 5000 single-mouse fit, paths.moseq_results('single');
    not distributed)."""
    import h5py

    with h5py.File(paths.require(paths.moseq_results("single"), "moseq_single"), "r") as f:
        return f[sid]["syllable"][:].astype(int)

