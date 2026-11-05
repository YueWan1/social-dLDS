"""The dyadic dataset: the 69 CalMS21 sessions, the dictionaries, the coefficients, the labels and the transition table."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from . import frames, keypoints, paths
from .features import (BLOCK_PAIRS, BLOCKS, DIRC, DIST, DIST_NAMES, DIST_ORDER, INPUT, SELF,  # noqa: F401  (re-exported)
                       normalise, pixels_per_unit)

SUBSTRATE, GEOMETRY, SOCIAL = (2, 3, 6), (4, 11, 10), (9, 15)
PARTNER_OF = {7: 4, 8: 15}
PREDICTION_KIND = {2: "eig2", 3: "eig1", 6: "eig2", 9: "row", 15: "row"}
GEOMETRY_ROWS = {4: ("DIST", DIST), 11: ("DIRC", DIRC), 10: ("DIRC", DIRC)}
FAMILY = {**{m: "substrate" for m in SUBSTRATE}, **{m: "geometry" for m in GEOMETRY}, **{m: "social" for m in SOCIAL}}
LABELS = ("attack", "investigation", "mount", "other")  # CalMS21 codes 0..3
ATTACK, INVESTIGATION, MOUNT, OTHER = range(4)
DECODED = (4, 2, 3, 6, 9, 15, 11, 10)  # the eight interpreted operators, the candidates of the decoding ladder
ELIGIBLE = {ATTACK: 0.005, MOUNT: 0.01, INVESTIGATION: 0.02}  # decoding: sessions where the behaviour fills at least this share

_STAMP = "M15_l1_0.4_smooth_0.15_Flr_2.0_FlrDecay_0.997_decorr_0.1_D27_iter300_snips350/infer_l1_0.4_smooth_0.15"
REFITS = ([("all_frames", s, f"full_cs/seed{s}") for s in (1, 2)]
          + [("snippets", s, f"global_cs/seed{s}") for s in (1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 14, 15)])


def refit(kind: str, seed: int, rel: str):
    return paths.DERIVED / "dyadic" / "refits" / f"{kind}_seed{seed}.npy", paths.RESULTS_ROOT / rel / _STAMP


@lru_cache(maxsize=None)
def dictionary(cs_dir=None) -> np.ndarray:
    return np.load(paths.DICTIONARY if cs_dir is None else cs_dir / "F_universal.npy")


@lru_cache(maxsize=None)
def sessions() -> tuple[int, ...]:
    return tuple(sorted(int(p.stem[-3:]) for p in paths.need("dyadic_cs").glob("cs_mouse*.npy")))


def coefficients(sid: int, cs_dir=None) -> np.ndarray:
    return np.load((cs_dir or paths.need("dyadic_cs")) / f"cs_mouse{sid:03d}.npy")


def pooled_coefficients(cs_dir=None) -> np.ndarray:
    return np.concatenate([coefficients(s, cs_dir) for s in sessions()], 1)


def _calms21(sid: int, what: str) -> np.ndarray:
    return np.load(paths.need("calms21_raw") / f"mouse{sid:03d}_{what}.npy")


def mars_keypoints(sid: int):
    """(T, mouse, xy, keypoint) px, mouse 0 the resident, and the confidences (T, mouse, keypoint)"""
    return _calms21(sid, "keypoints").astype(float), _calms21(sid, "scores")


@lru_cache(maxsize=None)
def animals(sid: int):
    """the resident's and the intruder's keypoints (T, 7, 2) px of one session, low-confidence samples interpolated and smoothed"""
    kp = keypoints.smooth(keypoints.clean(*mars_keypoints(sid))[0])
    return kp[:, 0].transpose(0, 2, 1), kp[:, 1].transpose(0, 2, 1)


@lru_cache(maxsize=None)
def animals_next():
    """animals() on the produced frame t + 1 of every transition, pooled as transitions()"""
    tr = transitions()
    pairs = [animals(s) for s in tr.sids]
    return tuple(np.concatenate([p[i][1:k + 1] for p, k in zip(pairs, tr.n)]) for i in (0, 1))


@lru_cache(maxsize=None)
def features_raw(sid: int) -> np.ndarray:
    return np.load(paths.need("feature27") / f"FEATURE27_mouse{sid:03d}.npy")


@lru_cache(maxsize=None)
def absent(sid: int) -> np.ndarray:
    """the frames where the resident is out of view (derived/dyadic/absent_segments.tsv, from the videos)"""
    flag = np.zeros(features_raw(sid).shape[1], bool)
    for s, first, last in np.loadtxt(paths.DERIVED / "dyadic" / "absent_segments.tsv", skiprows=1, usecols=(0, 1, 2), dtype=int):
        if s == sid:
            flag[first:last + 1] = True
    return flag


def present(sid: int, n_transitions: int) -> np.ndarray:
    a = absent(sid)
    return ~(a[:n_transitions] | a[1:n_transitions + 1])


@lru_cache(maxsize=None)
def median_px() -> np.ndarray:
    return np.median([pixels_per_unit(features_raw(s)) for s in sessions()], 0)


@lru_cache(maxsize=None)
def self_px() -> np.ndarray:
    k = median_px()[SELF].copy()
    k[k < 1.0] = 0.0  # the neck's y is zero by construction
    return k


@lru_cache(maxsize=None)
def transitions():
    """The transition table of the 69 sessions, the frames of every dyadic statistic: present (resident in view), labels (of
    t + 1), XI / XO (normalised SELF of t / t + 1), X27 (the normalised state of t), separation (mean of the 11 distances, px)."""
    sids = sessions()
    n = [coefficients(s).shape[1] for s in sids]
    XI, XO, X27, sep = [], [], [], []
    for s, k in zip(sids, n):
        y = features_raw(s)
        x = normalise(y)
        XI.append(x[SELF, :k])
        X27.append(x[:, :k])
        XO.append(x[SELF, 1:k + 1])
        sep.append(y[DIST, :k].mean(0))
    labels = [_calms21(s, "annotations").astype(int)[1:k + 1] for s, k in zip(sids, n)]  # the label of the produced frame t + 1
    tr = frames.table(sids, n, [present(s, k) for s, k in zip(sids, n)], labels=labels, XI=XI, XO=XO, X27=X27, separation=sep)
    tr.present = tr.valid
    return tr


def near(C: np.ndarray) -> np.ndarray:
    return transitions().present & (C[3] == 0)


@lru_cache(maxsize=None)
def intruder_position(frame: str = "next") -> np.ndarray:
    """(N, 2) the intruder's centre in the resident's frame (DIRC, px; x forward, y left) on t + 1 ('next') or t ('input')"""
    tr = transitions()
    o = 1 if frame == "next" else 0
    return np.concatenate([features_raw(s)[DIRC, o:k + o].T for s, k in zip(tr.sids, tr.n)])


def intruder_bearing(frame: str = "next") -> np.ndarray:
    """rad, + = the resident's left"""
    p = intruder_position(frame)
    return np.arctan2(p[:, 1], p[:, 0])


@lru_cache(maxsize=None)
def produced_state() -> np.ndarray:
    """(27, N) the normalised state of t + 1"""
    tr = transitions()
    return np.concatenate([normalise(features_raw(s))[:, 1:k + 1] for s, k in zip(tr.sids, tr.n)], 1)


@lru_cache(maxsize=None)
def mean_pose_direction() -> np.ndarray:
    tr = transitions()
    v = tr.X27[SELF][:, tr.present].mean(1)
    return v / np.linalg.norm(v)
