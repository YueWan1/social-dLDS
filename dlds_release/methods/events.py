"""Events in time (Methods, "Temporal dynamics"): labelled bouts and the gate around them, c_9 pulses and c_15 events, and their
averages.  Series are one session's, indexed by transition (transition t maps x_t to x_{t+1} and carries the label of frame t + 1);
a bout or event is (onset, offset) with offset end-exclusive."""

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


def runs(mask):
    """(start, end) of every run of True, end exclusive"""
    d = np.diff(np.r_[0, np.asarray(mask, int), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def bouts(labels, behaviour, mask, margin=MARGIN, min_len=MIN_BOUT):
    """the runs of one behaviour of at least min_len transitions whose +/- margin window lies in mask"""
    n = labels.size
    return [(a, e) for a, e in runs(labels == behaviour)
            if e - a >= min_len and a - margin >= 0 and e + margin <= n and mask[a - margin:e + margin].all()]


def window(x, t0, half):
    return x[..., t0 - half:t0 + half]


def average(A, decimals=6):
    A = np.asarray(A, float)
    sem = np.nanstd(A, 0, ddof=1) / np.sqrt(np.sum(~np.isnan(A), 0))
    return dict(mean=np.nanmean(A, 0).round(decimals).tolist(), sem=sem.round(decimals).tolist())


def median_iqr(values):
    v = np.asarray([x for x in values if x is not None])
    return dict(n=int(v.size), median=float(np.median(v)), q1=float(np.percentile(v, 25)), q3=float(np.percentile(v, 75)))


def majority_side(x, onset, offset):
    return int(np.sign(np.mean(np.sign(x[onset:offset]))))


def gate(c_gate, onset, offset, look=LOOKBACK):
    """the gate (c_gate = 0) around one bout: closing after the last c_gate != 0 in the look-back (s from onset; None: closed
    throughout), reopening (s from offset; None: not within look), closed on every transition"""
    lo = max(0, onset - look)
    opened = np.flatnonzero(c_gate[lo:onset] != 0)
    close = (lo + opened[-1] + 1 - onset) / FPS if opened.size else None
    after = np.flatnonzero(c_gate[offset:min(c_gate.size, offset + look)] != 0)
    reopen = after[0] / FPS if after.size else None
    return dict(close=close, reopen=reopen, closed_all=bool((c_gate[onset:offset] == 0).all()))


def first_on(c, c_gate, onset, offset, look=LOOKBACK):
    """time (s, from onset) of the first c > 0 from the gate's closing (or the start of the look-back) to the offset"""
    lo = max(0, onset - look)
    opened = np.flatnonzero(c_gate[lo:onset] != 0)
    start = lo + opened[-1] + 1 if opened.size else lo
    on = np.flatnonzero(c[start:offset] > 0)
    return (start + on[0] - onset) / FPS if on.size else None


def _trough(c, a, b):
    """the transition of minimum c between peaks a and b (the middle of the longest run when the minimum is held)"""
    seg = c[a + 1:b]
    idx = np.flatnonzero(seg == seg.min())
    run = max(np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1), key=len)
    return a + 1 + int(run[len(run) // 2])


def pulses(c, mask, min_peak=MIN_PEAK):
    """the pulses (start trough, peak, end trough) of c: c > 0 peaks of prominence >= PROMINENCE, lasting PULSE_S (s), all in mask"""
    pk, _ = find_peaks(c, prominence=PROMINENCE, distance=PEAK_DISTANCE)
    pk = pk[c[pk] > 0]
    tr = [_trough(c, a, b) for a, b in zip(pk[:-1], pk[1:])]
    out = []
    for i in range(len(tr) - 1):
        a, b, p = tr[i], tr[i + 1], pk[i + 1]
        if c[p] >= min_peak and PULSE_S[0] <= (b - a) / FPS <= PULSE_S[1] and mask[a:b + 1].all():
            out.append((a, p, b))
    return out


def landmark_phase(start, peak, end):
    """a pulse's transitions on a 0-1 axis: trough -> peak stretched onto 0-0.5, peak -> next trough onto 0.5-1"""
    return np.r_[np.linspace(0, 0.5, peak - start + 1), np.linspace(0.5, 1, end - peak + 1)[1:]]


def on_landmarks(x, pulse, axis):
    """x through one pulse (start, peak, end), interpolated onto the points of axis (0-1, landmark_phase)"""
    start, peak, end = pulse
    return np.interp(axis, landmark_phase(start, peak, end), x[start:end + 1])


def events(c, inside, mask, min_peak=MIN_PEAK, half=EVENT_HALF):
    """the events (start, end, peak) of c: runs of c > 0 lying in inside, peak >= min_peak, the +/- half window around the peak in mask"""
    out = []
    for a, b in runs(c > 0):
        if not inside[a:b].all():
            continue
        p = a + int(np.argmax(c[a:b]))
        if c[p] >= min_peak and p - half >= 0 and p + half < c.size and mask[p - half:p + half + 1].all():
            out.append((a, b, p))
    return out
