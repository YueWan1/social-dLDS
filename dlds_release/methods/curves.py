from __future__ import annotations
import numpy as np


def bins(binned_variable, edges, mask):
    return [mask & (binned_variable >= left) & (binned_variable < right) for left, right in zip(edges[:-1], edges[1:])]


def binned(values, binned_variable, edges, mask, statistic=np.mean, min_count=0, empty_value=None):
    """statistic(values) on the frames of mask in each bin of binned_variable; empty_value for a bin with fewer than min_count frames"""
    return [statistic(values[in_bin]) if in_bin.sum() >= min_count else empty_value for in_bin in bins(binned_variable, edges, mask)]


def binomial(hits, binned_variable, edges, mask):
    """P(hit) in each bin of binned_variable with its binomial s.e. and n, json-ready (None for an empty bin)"""
    bin_masks = bins(binned_variable, edges, mask)
    counts = np.array([in_bin.sum() for in_bin in bin_masks])
    probability = np.array([hits[in_bin].mean() if count else np.nan for in_bin, count in zip(bin_masks, counts)])
    standard_error = np.sqrt(probability * (1 - probability) / np.maximum(counts, 1))
    return dict(p=np.where(np.isnan(probability), None, probability.round(5)).tolist(),
                se=np.where(np.isnan(standard_error), None, standard_error.round(5)).tolist(), n=counts.tolist())


def crossing(bin_centres, curve, level=0.5):
    """the first bin centre at which the curve reaches the level, interpolated between bins"""
    first_above = int(np.flatnonzero(curve >= level)[0])
    return float(bin_centres[first_above - 1] + (bin_centres[first_above] - bin_centres[first_above - 1]) * (level - curve[first_above - 1])
                 / (curve[first_above] - curve[first_above - 1]))
