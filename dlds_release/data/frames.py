"""Methods, Analysis Frames: which frames a statistic uses, written once.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

THRESHOLD = 0.0
POSE_FRAME = "next"  # x_{t+1}
MIN_FRAMES = 500
MAX_FRAC = 0.95


def table(sids, n, valid, **per_session):
    """Pool per-session arrays (one entry per transition, the last axis) into one transition table aligned with the pooled
    coefficients"""
    pooled = {k: np.concatenate(v, axis=-1) for k, v in per_session.items()}
    return SimpleNamespace(sids=tuple(sids), n=list(n), bounds=np.r_[0, np.cumsum(n)], session=np.repeat(np.arange(len(sids)), n),
                           valid=np.concatenate(valid), **pooled)

