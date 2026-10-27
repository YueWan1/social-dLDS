"""Methods, Analysis Frames: which frames a statistic uses, written once for both datasets.

Alignment: column t of a session's coefficients cs is the step that maps x_t to x_{t+1}; a statistic pairs it with the input frame
x_t and the frame it produces, x_{t+1} (poses and labels are read on x_{t+1}).  A transition is valid when it can be used: in the
dyadic data, when the resident is in view on both of its frames (present); every single-mouse transition is valid.
Active frames and phases: an operator is active when its coefficient is exactly non-zero (THRESHOLD = 0); its phases are the frames
with c > 0 and c < 0.  A phase is read and tested only with at least MIN_FRAMES frames and when it covers at most MAX_FRAC of the
valid frames (otherwise its mean pose is the mean pose: the single-mouse forward hold f_14+, 99.3% of frames).
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

THRESHOLD = 0.0  # active = coefficient exactly non-zero (user 2026-10-26; both datasets)
POSE_FRAME = "next"  # poses read on the produced frame x_{t+1}
MIN_FRAMES = 500
MAX_FRAC = 0.95


def table(sids, n, valid, **per_session):
    """Pool per-session arrays (one entry per transition, the last axis) into one transition table aligned with the pooled
    coefficients: sids, n (transitions per session), bounds (session boundaries), session (index per transition), valid, and every
    keyword array concatenated along its last axis."""
    pooled = {k: np.concatenate(v, axis=-1) for k, v in per_session.items()}
    return SimpleNamespace(sids=tuple(sids), n=list(n), bounds=np.r_[0, np.cumsum(n)], session=np.repeat(np.arange(len(sids)), n),
                           valid=np.concatenate(valid), **pooled)

