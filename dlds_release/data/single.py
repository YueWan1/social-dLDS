"""The single-mouse dataset as the analyses read it: the five open-field sessions that pass the tracking QC, the dictionary fitted
jointly to them, the coefficients and the transition table (every transition used).  Operator f_m is F[index(m)]: the paper names
the single-mouse operators by their slot."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from . import frames, open_field, paths
from .features import normalise, pixels_per_unit
from .open_field import BLOCKS, FEATURE_NAMES, SELF  # noqa: F401  (re-exported)

INPUT = SELF

NAME = "single"
NAMES = tuple(range(15))  # the operators as the paper names them
FRAMES = "every transition"
FORWARD_HOLD, STRONG_TURN, WEAK_TURN = 14, 2, 6
PREDICTION_KIND = {FORWARD_HOLD: "eig1", STRONG_TURN: "eig2", WEAK_TURN: "eig2"}
ENGAGED = (FORWARD_HOLD, STRONG_TURN, WEAK_TURN)
FAMILY = {FORWARD_HOLD: "forward hold", STRONG_TURN: "strong turn", WEAK_TURN: "weaker turn"}  # the operators with at least USAGE_MIN of the coefficient mass
READ_ROWS, READ_DIRC, READ_PARTNER = {}, {}, {}  # one block: nothing to read block by block
USAGE_MIN = 0.005  # an operator is substantive with at least this share of the coefficient mass (the syllable threshold)
HEADING = (open_field.SPINE4, open_field.NOSE)  # the body axis of the angular velocity (Methods, "Arena heading and angular velocity")


def index(m: int) -> int:
    return m


@lru_cache(maxsize=None)
def dictionary() -> np.ndarray:
    return np.load(paths.DERIVED / "single" / "F.npy")


@lru_cache(maxsize=None)
def sessions() -> tuple[str, ...]:
    return tuple(sorted(p.stem[3:] for p in paths.need("single_cs").glob("cs_*.npy")))


def coefficients(sid: str) -> np.ndarray:
    return np.load(paths.need("single_cs") / f"cs_{sid}.npy")


def pooled_coefficients() -> np.ndarray:
    return np.concatenate([coefficients(s) for s in sessions()], 1)


@lru_cache(maxsize=None)
def features_raw(sid: str) -> np.ndarray:
    """(16, T) the model input in px"""
    return np.load(paths.need("features_open_field") / f"{sid}.npy")


@lru_cache(maxsize=None)
def keypoints(sid: str) -> np.ndarray:
    """(T, 8, 2) image px of one session, cleaned as the model input (open_field.PARTS)"""
    path = next(p for p in open_field.files() if open_field.session_id(p) == sid)
    return open_field.prepared(path)[0][:, 0]


@lru_cache(maxsize=None)
def median_px() -> np.ndarray:
    return np.median([pixels_per_unit(features_raw(s)) for s in sessions()], 0)


self_px = median_px  # one animal: the pose scale is the session scale


@lru_cache(maxsize=None)
def transitions():
    """The transition table of the five sessions: mask (every transition), X / X_next (the normalised state of t / t + 1)."""
    sids = sessions()
    n = [coefficients(s).shape[1] for s in sids]
    X, X_next = [], []
    for s, k in zip(sids, n):
        x = normalise(features_raw(s))
        X.append(x[:, :k])
        X_next.append(x[:, 1:k + 1])
    return frames.table(sids, n, [np.ones(k, bool) for k in n], X=X, X_next=X_next)
