"""Coefficients in time around labelled bouts, c_9 pulses and c_15 events.  Series are one session's, indexed by transition
(transition i maps x_i to x_{i+1} and carries the label of frame i + 1)."""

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
    """(onset, offset) of the runs of one behaviour of >= min_len with a present +/- margin window; offset is end-exclusive"""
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
    """the gate (c_4 = 0) around one bout: closing after the last c_4 != 0 in the look-back (s from onset; None: closed
    throughout), reopening (s from offset; None: not within look), closed share, closed on every transition, reopenings per s"""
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
    """the transition of minimum c between peaks a and b (the middle of the longest run when the minimum is held, f_9 silent)"""
    seg = c[a + 1:b]
    idx = np.flatnonzero(seg == seg.min())
    run = max(np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1), key=len)
    return a + 1 + int(run[len(run) // 2])


def pulses(c, keep, min_peak=MIN_PEAK):
    """c_9 pulses (start trough, peak, end trough): c > 0 peaks of prominence >= PROMINENCE, lasting PULSE_S (s), all in keep"""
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
    """c_15 events (run start, run end, peak): runs of c > 0 within inside, peak >= min_peak, +/- half around the peak present"""
    out = []
    for a, b in runs(c > 0):
        if not inside[a:b].all():
            continue
        p = a + int(np.argmax(c[a:b]))
        if c[p] >= min_peak and p - half >= 0 and p + half < c.size and present[p - half:p + half + 1].all():
            out.append((a, b, p))
    return out
