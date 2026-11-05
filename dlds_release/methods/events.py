from __future__ import annotations
import numpy as np
from scipy.signal import find_peaks
from .angles import FPS

MIN_BOUT_TRANSITIONS = 15
BOUT_MARGIN = 60  # +/- 2 s
GATE_LOOKBACK = 90  # 3 s
PEAK_PROMINENCE, MIN_PEAK_SEPARATION, PULSE_DURATION_SECONDS = 0.02, 5, (0.3, 1.2)
MIN_PEAK_HEIGHT = 0.05
EVENT_HALF_WINDOW = 15  # +/- 0.5 s


def runs(condition):
    changes = np.diff(np.r_[0, np.asarray(condition, int), 0])
    return list(zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)))


def bouts(labels, behaviour, mask, margin=BOUT_MARGIN, min_length=MIN_BOUT_TRANSITIONS):
    n_transitions = labels.size
    return [(onset, offset) for onset, offset in runs(labels == behaviour)
            if offset - onset >= min_length and onset - margin >= 0 and offset + margin <= n_transitions
            and mask[onset - margin:offset + margin].all()]


def window(series, centre, half_width):
    return series[..., centre - half_width:centre + half_width]


def average(traces, decimals=6):
    traces = np.asarray(traces, float)
    standard_error = np.nanstd(traces, 0, ddof=1) / np.sqrt(np.sum(~np.isnan(traces), 0))
    return dict(mean=np.nanmean(traces, 0).round(decimals).tolist(), sem=standard_error.round(decimals).tolist())


def median_iqr(values):
    present_values = np.asarray([value for value in values if value is not None])
    return dict(n=int(present_values.size), median=float(np.median(present_values)), q1=float(np.percentile(present_values, 25)),
                q3=float(np.percentile(present_values, 75)))


def majority_side(series, onset, offset):
    return int(np.sign(np.mean(np.sign(series[onset:offset]))))


def gate(gate_coefficients, onset, offset, lookback=GATE_LOOKBACK):
    lookback_start = max(0, onset - lookback)
    open_before = np.flatnonzero(gate_coefficients[lookback_start:onset] != 0)
    closing_time = (lookback_start + open_before[-1] + 1 - onset) / FPS if open_before.size else None
    open_after = np.flatnonzero(gate_coefficients[offset:min(gate_coefficients.size, offset + lookback)] != 0)
    reopening_time = open_after[0] / FPS if open_after.size else None
    return dict(close=closing_time, reopen=reopening_time, closed_all=bool((gate_coefficients[onset:offset] == 0).all()))


def first_on(coefficients, gate_coefficients, onset, offset, lookback=GATE_LOOKBACK):
    """time (s, from onset) of the first c > 0 from the gate's closing (or the start of the look-back) to the offset"""
    lookback_start = max(0, onset - lookback)
    open_before = np.flatnonzero(gate_coefficients[lookback_start:onset] != 0)
    search_start = lookback_start + open_before[-1] + 1 if open_before.size else lookback_start
    positive = np.flatnonzero(coefficients[search_start:offset] > 0)
    return (search_start + positive[0] - onset) / FPS if positive.size else None


def _trough(coefficients, left_peak, right_peak):
    """the transition of minimum c between two peaks"""
    between = coefficients[left_peak + 1:right_peak]
    minimum_positions = np.flatnonzero(between == between.min())
    longest_run = max(np.split(minimum_positions, np.flatnonzero(np.diff(minimum_positions) > 1) + 1), key=len)
    return left_peak + 1 + int(longest_run[len(longest_run) // 2])


def pulses(coefficients, mask, min_peak=MIN_PEAK_HEIGHT):
    """the pulses (start trough, peak, end trough) of c"""
    peaks, _ = find_peaks(coefficients, prominence=PEAK_PROMINENCE, distance=MIN_PEAK_SEPARATION)
    peaks = peaks[coefficients[peaks] > 0]
    troughs = [_trough(coefficients, left_peak, right_peak) for left_peak, right_peak in zip(peaks[:-1], peaks[1:])]
    found = []
    for i in range(len(troughs) - 1):
        start, end, peak = troughs[i], troughs[i + 1], peaks[i + 1]
        if (coefficients[peak] >= min_peak and PULSE_DURATION_SECONDS[0] <= (end - start) / FPS <= PULSE_DURATION_SECONDS[1]
                and mask[start:end + 1].all()):
            found.append((start, peak, end))
    return found


def landmark_phase(start, peak, end):
    """a pulse's transitions on a 0-1 axis: trough -> peak stretched onto 0-0.5, peak -> next trough onto 0.5-1"""
    return np.r_[np.linspace(0, 0.5, peak - start + 1), np.linspace(0.5, 1, end - peak + 1)[1:]]


def on_landmarks(series, pulse, phase_points):
    start, peak, end = pulse
    return np.interp(phase_points, landmark_phase(start, peak, end), series[start:end + 1])


def events(coefficients, allowed, mask, min_peak=MIN_PEAK_HEIGHT, half_window=EVENT_HALF_WINDOW):
    found = []
    for start, end in runs(coefficients > 0):
        if not allowed[start:end].all():
            continue
        peak = start + int(np.argmax(coefficients[start:end]))
        if (coefficients[peak] >= min_peak and peak - half_window >= 0 and peak + half_window < coefficients.size
                and mask[peak - half_window:peak + half_window + 1].all()):
            found.append((start, end, peak))
    return found
