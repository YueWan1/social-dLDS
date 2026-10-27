"""Coefficients in time around labelled bouts, c_9 pulses and c_15 events (Fig 6a-e).

Every series here is one session's, indexed by transition (dyadic.transitions(): transition i maps x_i to x_{i+1} and carries the label
of frame i + 1); times are in transitions at FPS.

Bouts: maximal runs of one label lasting at least MIN_BOUT transitions whose window of MARGIN transitions before the onset and after
the offset lies in the session and holds only present transitions.  The onset is the bout's first transition, the offset the first
transition after it; an aligned window holds the HALF transitions before and after one of them.
Gate (f_4 silent, c_4 = 0) around a bout: it closes at the transition after the last c_4 != 0 in the LOOKBACK before the onset (or was
closed throughout), and reopens at the first c_4 != 0 at or after the offset within LOOKBACK.
c_9 pulses: peaks of c_9 with prominence >= PROMINENCE, at least PEAK_DISTANCE apart and c_9 > 0; between two consecutive peaks the
trough is the transition of minimum c_9 (the middle of the run when the minimum is held, f_9 silent); a pulse runs from one trough to the
next around one peak and is kept when it lasts PULSE_S, its peak reaches MIN_PEAK, and every transition is in the given frame set.
c_15 events: maximal runs of c_15 > 0 whose transitions all lie in the given frame set, aligned on the transition of the run's largest
c_15, kept when that peak reaches MIN_PEAK and the EVENT_HALF transitions on either side are present.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

FPS = 30.0
MIN_BOUT = 15
MARGIN = 60  # +/- 2 s
LOOKBACK = 90  # 3 s
PROMINENCE, PEAK_DISTANCE, PULSE_S = 0.02, 5, (0.3, 1.2)
MIN_PEAK = 0.05
EVENT_HALF = 15  # +/- 0.5 s


def sessions(tr):
    """(session index, session id, slice of the pooled transitions) for every session of a transition table"""
    return [(i, sid, slice(a, b)) for i, (sid, a, b) in enumerate(zip(tr.sids, tr.bounds[:-1], tr.bounds[1:]))]


def runs(mask):
    """(start, end) of every run of True, end exclusive"""
    d = np.diff(np.r_[0, np.asarray(mask, int), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def bouts(labels, present, behaviour, margin=MARGIN, min_len=MIN_BOUT):
    """bouts (onset, offset) of one behaviour in one session with a clean +/- margin window"""
    n = labels.size
    return [(a, e) for a, e in runs(labels == behaviour)
            if e - a >= min_len and a - margin >= 0 and e + margin <= n and present[a - margin:e + margin].all()]


def window(x, t0, half):
    """x[t0 - half : t0 + half] along the last axis (time from -half to half - 1 transitions)"""
    return x[..., t0 - half:t0 + half]


def lags_s(half):
    return np.arange(-half, half) / FPS


def average(A, decimals=6):
    """mean and s.e.m. over the rows of aligned windows A (rows = bouts, pulses or events; NaN ignored), json-ready"""
    A = np.asarray(A, float)
    sem = np.nanstd(A, 0, ddof=1) / np.sqrt(np.sum(~np.isnan(A), 0))
    return dict(mean=np.nanmean(A, 0).round(decimals).tolist(), sem=sem.round(decimals).tolist())


def majority_side(bearing, a, e):
    """+1 or -1: the side (sign of the bearing) the other animal occupies on most transitions of a bout"""
    return int(np.sign(np.mean(np.sign(bearing[a:e]))))


def gate(c4, a, e, look=LOOKBACK):
    """the gate around one bout: closing time relative to onset (s; None when closed over the whole look-back), reopening time
    relative to offset (s; None when still closed after it), the share of bout transitions with c_4 = 0, whether it stayed closed
    on every one, and its reopenings per second of bout"""
    lo = max(0, a - look)
    opened = np.flatnonzero(c4[lo:a] != 0)
    close = (lo + opened[-1] + 1 - a) / FPS if opened.size else None
    after = np.flatnonzero(c4[e:min(c4.size, e + look)] != 0)
    reopen = after[0] / FPS if after.size else None
    shut = c4[a:e] == 0
    return dict(close=close, reopen=reopen, closed_share=float(shut.mean()), closed_all=bool(shut.all()),
                reopenings_per_s=float(np.sum(shut[:-1] & ~shut[1:]) / ((e - a) / FPS)))


def first_on_after_close(c, c4, a, e, look=LOOKBACK):
    """time (s, relative to onset) of the first c > 0 from the gate's closing (or the start of the look-back) to the offset"""
    lo = max(0, a - look)
    opened = np.flatnonzero(c4[lo:a] != 0)
    start = lo + opened[-1] + 1 if opened.size else lo
    on = np.flatnonzero(c[start:e] > 0)
    return (start + on[0] - a) / FPS if on.size else None


def _trough(c, a, b):
    seg = c[a + 1:b]
    idx = np.flatnonzero(seg == seg.min())
    run = max(np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1), key=len)
    return a + 1 + int(run[len(run) // 2])


def pulses(c, keep, min_peak=MIN_PEAK):
    """c_9 pulses of one session: (start trough, peak, end trough), every transition from start to end trough in ``keep``"""
    pk, _ = find_peaks(c, prominence=PROMINENCE, distance=PEAK_DISTANCE)
    pk = pk[c[pk] > 0]
    tr = [_trough(c, a, b) for a, b in zip(pk[:-1], pk[1:])]
    out = []
    for i in range(len(tr) - 1):
        a, b, p = tr[i], tr[i + 1], pk[i + 1]
        if c[p] >= min_peak and PULSE_S[0] <= (b - a) / FPS <= PULSE_S[1] and keep[a:b + 1].all():
            out.append((a, p, b))
    return out


def landmark_phase(a, p, b):
    """the pulse's transitions on a 0-1 axis, trough -> peak stretched onto 0-0.5 and peak -> next trough onto 0.5-1"""
    return np.r_[np.linspace(0, 0.5, p - a + 1), np.linspace(0.5, 1, b - p + 1)[1:]]


def events(c, inside, present, min_peak=MIN_PEAK, half=EVENT_HALF):
    """c_15 events of one session: (run start, run end, peak); every transition of the run in ``inside``, +/- half around the peak
    present"""
    out = []
    for a, b in runs(c > 0):
        if not inside[a:b].all():
            continue
        p = a + int(np.argmax(c[a:b]))
        if c[p] >= min_peak and p - half >= 0 and p + half < c.size and present[p - half:p + half + 1].all():
            out.append((a, b, p))
    return out
