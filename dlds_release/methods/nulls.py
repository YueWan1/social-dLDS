from __future__ import annotations
import numpy as np
N_SHIFTS, SHIFT_SEED = 1000, 0
N_SHUFFLES, SHUFFLE_SEED = 10_000, 20261021
MIN_SESSION_TRANSITIONS = 50


def p_upper(observed, null):
    null = np.asarray(null)
    return float((1 + np.sum(null >= observed)) / (1 + null.size))


def p_lower(observed, null):
    null = np.asarray(null)
    return float((1 + np.sum(null <= observed)) / (1 + null.size))


def format_p(p_value, n_replicates):
    if p_value <= (1 + 1e-9) / (n_replicates + 1):
        return f"< {1 / n_replicates:g} (the floor)"
    return f"{p_value:.3f}" if p_value >= 0.001 else f"{p_value:.1e}"


def report(observed, null, statistic, shifted_series, tail="upper", seed=SHIFT_SEED, **extra):
    null = np.asarray(null, float)
    p_value = p_upper(observed, null) if tail == "upper" else p_lower(observed, null)
    return dict(statistic=statistic, shifted=shifted_series, n_shift=int(null.size), seed=seed, **extra, obs=float(observed),
                null_mean=float(null.mean()), null_95=float(np.percentile(null, 95)), tail=tail, p=p_value)


def session_lags(session_bounds, n_shifts=N_SHIFTS, seed=SHIFT_SEED):
    rng = np.random.default_rng(seed)
    return [rng.integers(1, end - start, size=n_shifts) for start, end in zip(session_bounds[:-1], session_bounds[1:])]


def shift_series(series, session_bounds, lag_per_session):
    shifted = np.empty_like(series)
    for (start, end), lag in zip(zip(session_bounds[:-1], session_bounds[1:]), lag_per_session):
        shifted[..., start:end] = np.roll(series[..., start:end], lag, axis=-1)
    return shifted


def circular_shift(statistic, series, session_bounds, n_shifts=N_SHIFTS, seed=SHIFT_SEED):
    """the null of statistic"""
    lags = session_lags(session_bounds, n_shifts, seed)
    return np.array([statistic(shift_series(series, session_bounds, [one_session[i] for one_session in lags])) for i in range(n_shifts)])


def _lagged_products(indicator, series):
    """r[l] = sum_t series[t] * indicator[t - l] = series @ np.roll(indicator, l) for every lag l (one FFT); indicator: (T,),
    series: (..., T)"""
    n_frames = indicator.shape[-1]
    return np.fft.irfft(np.conj(np.fft.rfft(indicator.astype(float))) * np.fft.rfft(np.asarray(series, float), axis=-1), n=n_frames,
                        axis=-1)


def circular_shift_sums(series, indicator, session_bounds, lags):
    observed = np.zeros(series.shape[0])
    null = np.zeros((len(lags[0]), series.shape[0]))
    for (start, end), lag in zip(zip(session_bounds[:-1], session_bounds[1:]), lags):
        session_indicator = indicator[start:end]
        if not session_indicator.any():
            continue
        lagged_sums = _lagged_products(session_indicator, series[:, start:end])  # (d, T)
        observed += lagged_sums[:, 0]
        null += lagged_sums[:, lag].T
    return observed, null


def enrichment(active, labels, reference, n_labels=4):
    active_labels, reference_labels = labels[active & reference], labels[reference]
    return np.array([np.mean(active_labels == label) / np.mean(reference_labels == label) for label in range(n_labels)])


def circular_shift_enrichment(active, labels, reference, session_bounds, n_labels=4, n_shifts=N_SHIFTS, seed=SHIFT_SEED,
                              left_out_session=None):
    lags = session_lags(session_bounds, n_shifts, seed)
    observed_counts, null_counts = np.zeros(n_labels + 1), np.zeros((n_labels + 1, n_shifts))
    for session, (start, end) in enumerate(zip(session_bounds[:-1], session_bounds[1:])):
        session_active = active[start:end]
        if session == left_out_session or end - start < MIN_SESSION_TRANSITIONS or not session_active.any():
            continue
        session_reference = reference[start:end]
        indicators = np.stack([session_reference] + [session_reference & (labels[start:end] == label) for label in range(n_labels)])
        counts = np.rint(_lagged_products(session_active, indicators))  # (n_labels + 1, T): counts with the indicator shifted by each lag
        observed_counts += counts[:, 0]
        null_counts += counts[:, lags[session]]
    kept_reference = reference.copy()
    if left_out_session is not None:
        kept_reference[session_bounds[left_out_session]:session_bounds[left_out_session + 1]] = False
    baseline = np.array([np.mean(labels[kept_reference] == label) for label in range(n_labels)])
    observed_enrichment = observed_counts[1:] / observed_counts[0] / baseline
    null_enrichment = null_counts[1:] / null_counts[0] / baseline[:, None]
    return dict(enrichment=observed_enrichment, null_mean=null_enrichment.mean(1), null_sd=null_enrichment.std(1, ddof=1),
                p_upper=(1 + (null_enrichment >= observed_enrichment[:, None]).sum(1)) / (1 + n_shifts),
                p_lower=(1 + (null_enrichment <= observed_enrichment[:, None]).sum(1)) / (1 + n_shifts), null=null_enrichment)


def shuffle(statistic, matrix, rng, n_shuffles=N_SHUFFLES):
    observed = float(statistic(matrix))
    entries, null = matrix.ravel().copy(), np.empty(n_shuffles)
    for i in range(n_shuffles):
        rng.shuffle(entries)
        null[i] = statistic(entries.reshape(matrix.shape))
    return observed, null
