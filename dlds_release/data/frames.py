"""The transition table (per-session arrays pooled in the order of the coefficients) and the frame-set constants."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

THRESHOLD = 0.0  


def table(sids, n, mask, **per_session):
    pooled = {k: np.concatenate(v, axis=-1) for k, v in per_session.items()}
    return SimpleNamespace(sids=tuple(sids), n=list(n), bounds=np.r_[0, np.cumsum(n)], session=np.repeat(np.arange(len(sids)), n),
                           mask=np.concatenate(mask), **pooled)


def sessions(tr):
    """(session index, session id, slice of the pooled transitions)"""
    return [(i, sid, slice(a, b)) for i, (sid, a, b) in enumerate(zip(tr.sids, tr.bounds[:-1], tr.bounds[1:]))]
