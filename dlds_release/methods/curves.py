"""Binned curves (Fig 5a, b, 6e and Supp. Fig. S3b): a statistic of one variable in bins [edges[i], edges[i + 1]) of another, the
probability of an event with its binomial s.e., and where a curve crosses a level."""

from __future__ import annotations

import numpy as np


def bins(x, edges, mask):
    return [mask & (x >= lo) & (x < hi) for lo, hi in zip(edges[:-1], edges[1:])]


def binned(y, x, edges, mask, stat=np.mean, min_n=0, empty=None):
    """stat(y) on the frames of mask in each bin of x; empty for a bin with fewer than min_n frames"""
    return [stat(y[b]) if b.sum() >= min_n else empty for b in bins(x, edges, mask)]


def binomial(hit, x, edges, mask):
    """P(hit) in each bin of x with its binomial s.e. and n, json-ready (None for an empty bin)"""
    B = bins(x, edges, mask)
    n = np.array([b.sum() for b in B])
    p = np.array([hit[b].mean() if k else np.nan for b, k in zip(B, n)])
    se = np.sqrt(p * (1 - p) / np.maximum(n, 1))
    return dict(p=np.where(np.isnan(p), None, p.round(5)).tolist(), se=np.where(np.isnan(se), None, se.round(5)).tolist(), n=n.tolist())


def crossing(x, p, level=0.5):
    """the first x at which the curve p reaches the level, interpolated between bins"""
    i = int(np.flatnonzero(p >= level)[0])
    return float(x[i - 1] + (x[i] - x[i - 1]) * (level - p[i - 1]) / (p[i] - p[i - 1]))
