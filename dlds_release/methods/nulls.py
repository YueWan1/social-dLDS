"""The circular-shift null (per-session rotations of a series, three ways to evaluate a statistic), shuffle test and p values."""

from __future__ import annotations

import numpy as np

N_SHIFT, SEED = 1000, 0
N_SHUFFLE, SHUFFLE_SEED = 10_000, 20261021


def p_upper(obs, null):
    null = np.asarray(null)
    return float((1 + np.sum(null >= obs)) / (1 + null.size))


def p_lower(obs, null):
    null = np.asarray(null)
    return float((1 + np.sum(null <= obs)) / (1 + null.size))


def p_text(p, n_null):
    return f"< {1 / n_null:g} (the floor)" if p <= (1 + 1e-9) / (n_null + 1) else f"{p:.3f}"


def report(obs, null, statistic, shifted, tail="upper", seed=SEED, **extra):
    """the record of one test: statistic, what was shifted or shuffled, N, seed, observed, null mean and 95th percentile, tail, p;
    extra fields (e.g. n frames) as given"""
    null = np.asarray(null, float)
    p = p_upper(obs, null) if tail == "upper" else p_lower(obs, null)
    return dict(statistic=statistic, shifted=shifted, n_shift=int(null.size), seed=seed, **extra, obs=float(obs),
                null_mean=float(null.mean()), null_95=float(np.percentile(null, 95)), tail=tail, p=p)


def session_lags(bounds, n_shift=N_SHIFT, seed=SEED):
    """per session, n_shift lags uniform on 1..T-1, drawn in session order so that one seed gives every statistic the same lags"""
    rng = np.random.default_rng(seed)
    return [rng.integers(1, hi - lo, size=n_shift) for lo, hi in zip(bounds[:-1], bounds[1:])]


def shift_series(x, bounds, lags_i):
    """x (..., N) pooled over sessions, each session rotated by its lag for one replicate (np.roll)"""
    out = np.empty_like(x)
    for (lo, hi), lag in zip(zip(bounds[:-1], bounds[1:]), lags_i):
        out[..., lo:hi] = np.roll(x[..., lo:hi], lag, axis=-1)
    return out


def circular_shift(stat, x, bounds, n_shift=N_SHIFT, seed=SEED):
    """the null of stat(x shifted), x any series pooled over sessions (general and slow); sessions are rotated whole, so stat
    applies the frame set"""
    lags = session_lags(bounds, n_shift, seed)
    return np.array([stat(shift_series(x, bounds, [l[i] for l in lags])) for i in range(n_shift)])


def _lagged_products(a, g):
    """r[l] = sum_t g[t] * a[t - l] = g @ np.roll(a, l) for every lag l (one FFT); a: (T,), g: (..., T)"""
    T = a.shape[-1]
    return np.fft.irfft(np.conj(np.fft.rfft(a.astype(float))) * np.fft.rfft(np.asarray(g, float), axis=-1), n=T, axis=-1)


def circular_shift_sums(X, mask, bounds, lags):
    """(observed (d,), null (n_shift, d)): sums of the columns of X (d, N) over mask (N,) rotated as in shift_series, by FFT; lags
    from session_lags"""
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
    """E_b = P(label b | active and reference) / P(label b | reference) per label: circular_shift_enrichment without its null"""
    a, r = labels[active & reference], labels[reference]
    return np.array([np.mean(a == b) / np.mean(r == b) for b in range(n_labels)])


def circular_shift_enrichment(active, reference, labels, bounds, n_labels=4, n_shift=N_SHIFT, seed=SEED, drop=None):
    """Enrichment of each label on the reference frames where active is on, against per-session shifts of active (reference
    and labels fixed): dict(enrichment, null_mean, null_sd, p_upper, p_lower, null); sessions < 50 transitions or drop left out"""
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
    return {name: report(r["enrichment"][b], r["null"][b], f"enrichment of {name}", shifted,
                         tail="upper" if r["enrichment"][b] >= r["null_mean"][b] else "lower")
            for b, name in enumerate(names)}


def shuffle(stat, M, rng, n=N_SHUFFLE):
    """(stat(M), its null over n permutations of the entries of M); rng = default_rng(SHUFFLE_SEED), shared by the caller's calls
    in a fixed order"""
    obs = float(stat(M))
    flat, null = M.ravel().copy(), np.empty(n)
    for i in range(n):
        rng.shuffle(flat)
        null[i] = stat(flat.reshape(M.shape))
    return obs, null
