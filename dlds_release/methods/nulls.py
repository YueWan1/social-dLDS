"""Null models (Methods, Null methodology): the circular-shift null and the shuffle test, written once for every analysis.

Circular-shift null, for every test on a time series.  In each of N_SHIFT replicates the series under test (an operator's
coefficients, a phase or syllable indicator, a phase amplitude) is rotated within each session by a lag drawn uniformly from
1..T-1; session_lags draws one lag per session per replicate, sessions in order, from seed SEED, so every statistic with the same
seed sees the same lags.  A session is rotated whole and the frame set (the present transitions) is applied afterwards.  The shift
keeps the series' own autocorrelation and breaks its alignment with the state and the labels.  Three ways to evaluate a statistic:

  circular_shift(stat, x, bounds)                                any statistic: x rotated and stat(x) recomputed in every replicate
  circular_shift_sums(X, mask, bounds, lags)                     the sums of the columns of X over a rotated mask, every replicate
                                                                 from one FFT per session (the phase means of action_prediction.py)
  circular_shift_enrichment(active, reference, labels, bounds)   the enrichment of each label on a rotated indicator against a fixed
                                                                 reference set and fixed labels, by FFT (Methods, Behavior enrichment)

Shuffle test, for a statistic that does not involve time: shuffle(stat, M, rng) permutes the entries of a matrix N_SHUFFLE times
(one generator from SHUFFLE_SEED, consumed in the caller's order) and recomputes stat (the block concentration of an operator).

p values are Monte Carlo, (b + 1)/(N + 1): upper tail (b = null values >= the observed one) for an enrichment, an alignment or a
correlation, lower tail (<=) for a depletion; the smallest possible p is 1/(N + 1).  report() is the one record an analysis stores
per test (statistic, what was shifted, N, seed, observed, null mean and 95th percentile, p), enrichment_reports one per label;
p_text writes p for the conclusions.  Every test reports p, not z.
Not a null: the session bootstrap of the decoding (decoding.py).
"""

from __future__ import annotations

import numpy as np

N_SHIFT, SEED = 1000, 0
N_SHUFFLE, SHUFFLE_SEED = 10_000, 20261021


# ---- p values ------------------------------------------------------------------------------------------------------------------
def p_upper(obs, null):
    null = np.asarray(null)
    return float((1 + np.sum(null >= obs)) / (1 + null.size))


def p_lower(obs, null):
    null = np.asarray(null)
    return float((1 + np.sum(null <= obs)) / (1 + null.size))


def p_text(p, n_null):
    """p as the conclusions write it: '< 0.001 (the floor)' when it is the smallest value N replicates can give"""
    return f"< {1 / n_null:g} (the floor)" if p <= (1 + 1e-9) / (n_null + 1) else f"{p:.3f}"


def report(obs, null, statistic, shifted, tail="upper", seed=SEED, **extra):
    """the record of one test: the statistic, what the null shifted or shuffled, N, seed, observed value, null mean and 95th
    percentile, p (upper or lower tail); extra fields (e.g. n frames) are added as given"""
    null = np.asarray(null, float)
    p = p_upper(obs, null) if tail == "upper" else p_lower(obs, null)
    return dict(statistic=statistic, shifted=shifted, n_shift=int(null.size), seed=seed, **extra, obs=float(obs),
                null_mean=float(null.mean()), null_95=float(np.percentile(null, 95)), tail=tail, p=p)


# ---- circular shift ------------------------------------------------------------------------------------------------------------
def session_lags(bounds, n_shift=N_SHIFT, seed=SEED):
    """(n_sessions, n_shift) lags, uniform on 1..T-1 per session, drawn for every session in order."""
    rng = np.random.default_rng(seed)
    return [rng.integers(1, hi - lo, size=n_shift) for lo, hi in zip(bounds[:-1], bounds[1:])]


def shift_series(x, bounds, lags_i):
    """``x`` (..., N) pooled over sessions, each session rotated by its lag for one replicate (np.roll)."""
    out = np.empty_like(x)
    for (lo, hi), lag in zip(zip(bounds[:-1], bounds[1:]), lags_i):
        out[..., lo:hi] = np.roll(x[..., lo:hi], lag, axis=-1)
    return out


def circular_shift(stat, x, bounds, n_shift=N_SHIFT, seed=SEED):
    """The null distribution of ``stat(x_shifted)``, x any series pooled over sessions (general and slow)."""
    lags = session_lags(bounds, n_shift, seed)
    return np.array([stat(shift_series(x, bounds, [l[i] for l in lags])) for i in range(n_shift)])


def _lagged_products(a, g):
    """r[l] = sum_t g[t] * a[t - l] = g @ np.roll(a, l) for every lag l (one FFT); a: (T,), g: (..., T)"""
    T = a.shape[-1]
    return np.fft.irfft(np.conj(np.fft.rfft(a.astype(float))) * np.fft.rfft(np.asarray(g, float), axis=-1), n=T, axis=-1)


def circular_shift_sums(X, mask, bounds, lags):
    """Sums of the columns of X over a circularly shifted mask: observed (lag 0) and one per replicate.

    X (d, N) and mask (N,) pooled over sessions; lags from ``session_lags``.  Returns (observed (d,), null (n_shift, d)); the shift
    is np.roll(mask of the session, lag), as in ``shift_series``."""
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
    """E_b(S) = P(label = b | S and B) / P(label = b | B) for every label b (Methods, Eq. enrichment): the observed value of
    circular_shift_enrichment, without its null; active and reference are boolean per transition"""
    a, r = labels[active & reference], labels[reference]
    return np.array([np.mean(a == b) / np.mean(r == b) for b in range(n_labels)])


def circular_shift_enrichment(active, reference, labels, bounds, n_labels=4, n_shift=N_SHIFT, seed=SEED, drop=None):
    """The enrichment of each label on the reference frames where ``active`` is on, against per-session circular shifts of
    ``active`` (the reference set and the labels stay in place).

    active, reference: boolean per transition, pooled over sessions; labels: int per transition (label of the produced frame).
    Counts under every shift come from one FFT cross-correlation per session; sessions with fewer than 50 transitions are left out.
    ``drop`` leaves one session out.  Returns dict(enrichment, null_mean, null_sd, p_upper, p_lower), each of length n_labels, and
    null, (n_labels, n_shift).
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
                p_upper=(1 + (en >= e[:, None]).sum(1)) / (1 + n_shift), p_lower=(1 + (en <= e[:, None]).sum(1)) / (1 + n_shift), null=en)


def enrichment_reports(r, names, shifted):
    """one report per label from a circular_shift_enrichment result r: the upper tail when the label is enriched (above its null
    mean), the lower tail when it is depleted"""
    return {name: report(r["enrichment"][b], r["null"][b], f"enrichment of {name}", shifted,
                         tail="upper" if r["enrichment"][b] >= r["null_mean"][b] else "lower")
            for b, name in enumerate(names)}


# ---- shuffle -------------------------------------------------------------------------------------------------------------------
def shuffle(stat, M, rng, n=N_SHUFFLE):
    """stat(M) and its null over n random permutations of the entries of M (rng: np.random.default_rng(SHUFFLE_SEED), shared by
    the caller's calls in a fixed order).  Returns (observed, null array)."""
    obs = float(stat(M))
    flat, null = M.ravel().copy(), np.empty(n)
    for i in range(n):
        rng.shuffle(flat)
        null[i] = stat(flat.reshape(M.shape))
    return obs, null
