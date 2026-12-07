from __future__ import annotations
from functools import lru_cache
from pathlib import Path
import tarfile
import numpy as np
from . import calms21, frames, paths
from .calms21 import (BLOCK_PAIRS, BLOCKS, DIRC, DIST, DIST_NAMES, DIST_ORDER, INPUT, SELF,  
                      FEATURE_NAMES)
from .features import normalise, pixels_per_unit

NAME = "dyadic"
NAMES = tuple(range(1, 16))  
SUBSTRATE, GEOMETRY, SOCIAL = (2, 3, 6), (4, 11, 10), (9, 15)
PARTNER_OF = {7: 4, 8: 15}
PREDICTION_KIND = {2: "eig2", 3: "eig1", 6: "eig2", 9: "row", 15: "row"}
GEOMETRY_ROWS = {4: ("DIST", DIST), 11: ("DIRC", DIRC), 10: ("DIRC", DIRC)}
FAMILY = {**{m: "substrate" for m in SUBSTRATE}, **{m: "geometry" for m in GEOMETRY}, **{m: "social" for m in SOCIAL}}
LABELS = ("attack", "investigation", "mount", "other")  
ATTACK, INVESTIGATION, MOUNT, OTHER = range(4)
DECODED = (4, 2, 3, 6, 9, 15, 11, 10)  
ELIGIBLE = {ATTACK: 0.005, MOUNT: 0.01, INVESTIGATION: 0.02}
ENGAGED = SUBSTRATE + GEOMETRY + SOCIAL + (7, 8)
S, D, C = "SELF", "DIST", "DIRC"
READ_ROWS = {2: [(S, S)], 3: [(S, S)], 6: [(S, S)], 4: [(D, S), (D, D)], 11: [(C, S), (C, D)], 10: [(C, S), (C, D)],
             9: [(S, S), (S, D)], 15: [(S, S), (S, D)]}
READ_DIRC = {9: [(C, S), (C, D)], 15: [(C, S), (C, D)]}
READ_PARTNER = {7: READ_ROWS[4], 8: READ_ROWS[15] + READ_DIRC[15]}
HEAD = (calms21.NECK, calms21.NOSE)
BODY = [0, 1, 6, 7, 8, 9, 10, 11, 12, 13]  # SELF dimensions with no ears
REFITS = [("all_frames", s) for s in (1, 2)] + [("snippets", s) for s in (1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 14, 15)]


def index(m: int) -> int:
    return m - 1


def refit(kind: str, seed: int):
    return (paths.DERIVED / "dyadic" / "refits" / f"{kind}_seed{seed}.npy",
            paths.RESULTS_ROOT / "fits" / "calms21" / "refits" / f"{kind}_seed{seed}")


def complete_refit_dirs() -> set[Path]:
    """Refits with the dictionary and all session coefficients used in the analysis."""
    directories = [refit(*spec)[1] for spec in REFITS]
    if not any(d.is_dir() for d in directories):
        return set()
    core = paths.RESULTS_ROOT / paths.INPUTS["dyadic_cs"]
    names = [p.name for p in core.glob("cs_mouse*.npy")]
    if not names:
        # The main fit ships with the repository and identifies the published sessions.
        with tarfile.open(paths.DERIVED / "dyadic" / "coefficients_F30.tar.xz") as archive:
            names = [Path(m.name).name for m in archive if Path(m.name).match("cs_mouse*.npy")]
    names.append("F_universal.npy")
    return {d for d in directories if all((d / name).is_file() for name in names)}


@lru_cache(maxsize=None)
def dictionary(cs_dir=None) -> np.ndarray:
    return np.load(paths.DERIVED / "dyadic" / "F_universal.npy" if cs_dir is None else cs_dir / "F_universal.npy")


@lru_cache(maxsize=None)
def sessions() -> tuple[int, ...]:
    return tuple(sorted(int(p.stem[-3:]) for p in paths.need("dyadic_cs").glob("cs_mouse*.npy")))


def coefficients(sid: int, cs_dir=None) -> np.ndarray:
    return np.load((cs_dir or paths.need("dyadic_cs")) / f"cs_mouse{sid:03d}.npy")


def pooled_coefficients(cs_dir=None) -> np.ndarray:
    return np.concatenate([coefficients(s, cs_dir) for s in sessions()], 1)


@lru_cache(maxsize=None)
def features_raw(sid: int) -> np.ndarray:
    return np.load(paths.need("features_calms21") / f"mouse{sid:03d}.npy")


def mars_keypoints(sid: int):
    kp, sc, _ = calms21.load(sid)
    return kp.astype(float), sc


@lru_cache(maxsize=None)
def animals(sid: int):
    kp = calms21.prepared(sid)[0]
    return kp[:, 0], kp[:, 1]


@lru_cache(maxsize=None)
def animals_next():
    tr = transitions()
    pairs = [animals(s) for s in tr.sids]
    return tuple(np.concatenate([p[i][1:k + 1] for p, k in zip(pairs, tr.n)]) for i in (0, 1))


@lru_cache(maxsize=None)
def absent(sid: int) -> np.ndarray:
    flag = np.zeros(features_raw(sid).shape[1], bool)
    for s, first, last in np.loadtxt(paths.DERIVED / "dyadic" / "absent_segments.tsv", skiprows=1, usecols=(0, 1, 2), dtype=int):
        if s == sid:
            flag[first:last + 1] = True
    return flag


def transition_mask(sid: int, n_transitions: int) -> np.ndarray:
    a = absent(sid)
    return ~(a[:n_transitions] | a[1:n_transitions + 1])


@lru_cache(maxsize=None)
def median_px() -> np.ndarray:
    return np.median([pixels_per_unit(features_raw(s)) for s in sessions()], 0)


@lru_cache(maxsize=None)
def self_px() -> np.ndarray:
    k = median_px()[SELF].copy()
    k[k < 1.0] = 0.0 
    return k


@lru_cache(maxsize=None)
def transitions():
    sids = sessions()
    n = [coefficients(s).shape[1] for s in sids]
    X, X_next, sep, labels = [], [], [], []
    for s, k in zip(sids, n):
        y = features_raw(s)
        x = normalise(y)
        X.append(x[:, :k])
        X_next.append(x[:, 1:k + 1])
        sep.append(y[DIST, :k].mean(0))
        labels.append(calms21.load(s)[2].astype(int)[1:k + 1])
    return frames.table(sids, n, [transition_mask(s, k) for s, k in zip(sids, n)], labels=labels, X=X, X_next=X_next, separation=sep)


def near(C: np.ndarray) -> np.ndarray:
    return transitions().mask & (C[index(4)] == 0)


@lru_cache(maxsize=None)
def intruder_position(frame: str = "next") -> np.ndarray:
    """(N, 2) the intruder's center in the resident's frame (DIRC, px; x forward, y left) on t + 1 ('next') or t ('input')"""
    tr = transitions()
    o = 1 if frame == "next" else 0
    return np.concatenate([features_raw(s)[DIRC, o:k + o].T for s, k in zip(tr.sids, tr.n)])


def intruder_bearing(frame: str = "next") -> np.ndarray:
    """rad, + = the resident's left"""
    p = intruder_position(frame)
    return np.arctan2(p[:, 1], p[:, 0])


@lru_cache(maxsize=None)
def mean_pose_direction() -> np.ndarray:
    tr = transitions()
    v = tr.X[SELF][:, tr.mask].mean(1)
    return v / np.linalg.norm(v)
