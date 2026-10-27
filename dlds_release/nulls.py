"""Null models and the statistics built on them (Methods, Null methodology), written once.

Per-session circular shift.  In each of N replicates a series (an operator's coefficients, its activity indicator, or the behaviour
labels) is rotated within each session by a lag drawn uniformly from the non-zero lags 1..T-1.  ``session_lags`` draws one lag per
session per replicate, for every session in a fixed order, so every statistic computed with the same seed sees the same lags.
p values are upper-tail Monte Carlo values (b + 1) / (N + 1) unless a lower tail is asked for; z = (obs - null mean) / null sd
(sd with ddof = 1).

Enrichment.  For a frame set S (the frames on which a phase is on) and a reference set B (all present transitions, or the near ones),
E_b(S) = P(label = b | S and B) / P(label = b | B).  Its null shifts the phase indicator against the unshifted reference set and
labels.
"""

from __future__ import annotations

import numpy as np

N_SHIFT, SEED = 1000, 0


def session_lags(bounds, n_shift=N_SHIFT, seed=SEED):
    """(n_sessions, n_shift) lags, uniform on 1..T-1 per session, drawn for every session in order."""
    rng = np.random.default_rng(seed)
    return [rng.integers(1, hi - lo, size=n_shift) for lo, hi in zip(bounds[:-1], bounds[1:])]


def p_upper(obs, null):
    null = np.asarray(null)
    return float((1 + np.sum(null >= obs)) / (1 + null.size))


def p_lower(obs, null):
    null = np.asarray(null)
    return float((1 + np.sum(null <= obs)) / (1 + null.size))


def z_score(obs, null):
    null = np.asarray(null)
    return float((obs - null.mean()) / null.std(ddof=1))


def shift_series(x, bounds, lags_i):
    """``x`` (..., N) pooled over sessions, each session rotated by its lag for one replicate."""
    out = np.empty_like(x)
    for (lo, hi), lag in zip(zip(bounds[:-1], bounds[1:]), lags_i):
        out[..., lo:hi] = np.roll(x[..., lo:hi], lag, axis=-1)
    return out


def statistic_null(stat, x, bounds, n_shift=N_SHIFT, seed=SEED):
    """Null distribution of ``stat(x_shifted)`` under per-session circular shifts of ``x`` (any series pooled over sessions)."""
    lags = session_lags(bounds, n_shift, seed)
    return np.array([stat(shift_series(x, bounds, [l[i] for l in lags])) for i in range(n_shift)])


def _lagged_products(a, g):
    """r[l] = sum_t g[t] * a[t - l] = g @ np.roll(a, l) for every lag l (one FFT); a: (T,), g: (..., T)"""
    T = a.shape[-1]
    return np.fft.irfft(np.conj(np.fft.rfft(a.astype(float))) * np.fft.rfft(np.asarray(g, float), axis=-1), n=T, axis=-1)


def shifted_sums(X, mask, bounds, lags):
    """Sums of the columns of X over a per-session circularly shifted mask: observed (lag 0) and one per replicate.

    X (d, N) and mask (N,) pooled over sessions; lags from ``session_lags``.  Returns (observed (d,), null (n_shift, d)), the
    shift being np.roll(mask_session, lag) as in ``shift_series``."""
    obs = np.zeros(X.shape[0])
    null = np.zeros((len(lags[0]), X.shape[0]))
    for (lo, hi), lag in zip(zip(bounds[:-1], bounds[1:]), lags):
        m = mask[lo:hi]
        if not m.any():
            continue
        r = _lagged_products(m, X[:, lo:hi])  # (d, T)
        obs += r[:, 0]
        null += r[:, lag].T
    return obs, null


def enrichment(labels, active, reference, n_labels=4):
    """E_b(S) = P(label = b | S and B) / P(label = b | B) for every label b (Methods, Eq. enrichment), without a null; active and
    reference are boolean per transition"""
    a, r = labels[active & reference], labels[reference]
    return np.array([np.mean(a == b) / np.mean(r == b) for b in range(n_labels)])


def label_enrichment(active, reference, labels, bounds, n_labels=4, n_shift=N_SHIFT, seed=SEED, drop=None):
    """Enrichment of each label on the reference frames where ``active`` is on, against per-session circular shifts of ``active``.

    active, reference: boolean per transition, pooled over sessions; labels: int per transition (label of the produced frame).
    Counts under every shift come from one FFT cross-correlation per session.  ``drop`` leaves one session out.
    Returns dict(enrichment, null_mean, null_sd, p_upper, p_lower), each of length n_labels.
    """
    lags = session_lags(bounds, n_shift, seed)
    obs, null = np.zeros(n_labels + 1), np.zeros((n_labels + 1, n_shift))
    for i, (lo, hi) in enumerate(zip(bounds[:-1], bounds[1:])):
        a = active[lo:hi]
        if i == drop or hi - lo < 50 or not a.any():
            continue
        ref = reference[lo:hi]
        G = np.stack([ref] + [ref & (labels[lo:hi] == b) for b in range(n_labels)])
        cc = np.rint(_lagged_products(a, G))  # (n_labels + 1, T): counts with the indicator shifted by each lag
        obs += cc[:, 0]
        null += cc[:, lags[i]]
    keep = reference.copy()
    if drop is not None:
        keep[bounds[drop]:bounds[drop + 1]] = False
    base = np.array([np.mean(labels[keep] == b) for b in range(n_labels)])
    e = obs[1:] / obs[0] / base
    en = null[1:] / null[0] / base[:, None]
    return dict(enrichment=e, null_mean=en.mean(1), null_sd=en.std(1, ddof=1),
                p_upper=(1 + (en >= e[:, None]).sum(1)) / (1 + n_shift), p_lower=(1 + (en <= e[:, None]).sum(1)) / (1 + n_shift))


def permutation_p(stat, M, n_perm, rng):
    """Upper-tail p of stat(M) against random permutations of the entries of M (Supp. Fig. S1, block-pair profile)."""
    obs = float(stat(M))
    flat, null = M.ravel().copy(), np.empty(n_perm)
    for i in range(n_perm):
        rng.shuffle(flat)
        null[i] = stat(flat.reshape(M.shape))
    return obs, float(null.mean()), p_upper(obs, null)
