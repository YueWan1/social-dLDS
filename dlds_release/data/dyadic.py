"""The dyadic dataset (CalMS21 resident-intruder, 69 sessions with coefficients): what is on disk and how to read it, written once.

Operators: f_k is array slot k - 1 of the dictionary (f_4 = F[3]); the published dictionary is F_30, the sign-aligned mean of LOSO
folds 001-030; REFITS lists the 14 re-fitted dictionaries of Supp. Figs S1c and S2.  Families (Fig 4d): substrate f_2 f_3 f_6,
geometry f_4 f_11 f_10, social f_9 f_15; f_7 and f_8 are read through f_4 and f_15; f_1 f_5 f_12 f_13 f_14 are unused.
State layout, normalisation: features.py (re-exported here).  Frames: frames.py; transitions() is the table every dyadic statistic
uses (present transitions, labels on the produced frame).  The near frames are the present transitions with c_4 = 0 (near()).
Pose read-out (Supp. Fig. S4): READOUT_KIND names how each read operator is read and readout_block() gives the matrix it is read from.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from . import frames, paths
from .features import (BLOCK_PAIRS, BLOCKS, DIRC, DIST, DIST_NAMES, DIST_ORDER, INPUT, SELF,  # noqa: F401  (re-exported)
                       normalise, pixels_per_unit)

SUBSTRATE, GEOMETRY, SOCIAL = (2, 3, 6), (4, 11, 10), (9, 15)
PARTNER_OF = {7: 4, 8: 15}
# Supp. Fig. S4: the bends by the two leading eigenvectors of SELF<-SELF, the hold by the leading one, the social operators by the
# leading left singular vector of their SELF output row (inputs SELF u DIST)
READOUT_KIND = {2: "eig2", 3: "eig1", 6: "eig2", 9: "row", 15: "row"}
# result_6: each geometry operator is read through one output row (inputs SELF u DIST): f_4 its DIST row, f_11 and f_10 their DIRC row
GEOMETRY_ROWS = {4: ("DIST", DIST), 11: ("DIRC", DIRC), 10: ("DIRC", DIRC)}
FAMILY = {**{m: "substrate" for m in SUBSTRATE}, **{m: "geometry" for m in GEOMETRY}, **{m: "social" for m in SOCIAL}}

_STAMP = "M15_l1_0.4_smooth_0.15_Flr_2.0_FlrDecay_0.997_decorr_0.1_D27_iter300_snips350/infer_l1_0.4_smooth_0.15"

# Re-fits of the dictionary from new random initialisations with the published hyperparameters (Supp. Figs S1c and S2):
# two on all frames of the 69 sessions and twelve on 350 snippets per iteration (seeds 6, 12, 13 and 16 diverged).
REFITS = ([("all_frames", s, f"full_cs/seed{s}") for s in (1, 2)]
          + [("snippets", s, f"global_cs/seed{s}") for s in (1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 14, 15)])


def refit_dir(rel: str):
    return paths.require(paths.results_path(rel, _STAMP), "dyadic_cs")


@lru_cache(maxsize=None)
def dictionary(cs_dir=None) -> np.ndarray:
    """(15, 27, 27) operators: the published F_30 by default, or the dictionary stored next to a re-fit's coefficients."""
    return np.load(paths.dyadic_dictionary() if cs_dir is None else cs_dir / "F_universal.npy")


@lru_cache(maxsize=None)
def sessions() -> tuple[int, ...]:
    return tuple(sorted(int(p.stem[-3:]) for p in paths.dyadic_cs_dir().glob("cs_mouse*.npy")))


def coefficients(sid: int, cs_dir=None) -> np.ndarray:
    """(15, T - 1) coefficients of one session; column t is the step x_t -> x_{t+1}."""
    d = paths.dyadic_cs_dir() if cs_dir is None else cs_dir
    return np.load(d / f"cs_mouse{sid:03d}.npy")


@lru_cache(maxsize=None)
def absent(sid: int) -> np.ndarray:
    """Per-frame flag, True where the resident has been removed from the cage (video-based detection)."""
    return np.load(paths.require(paths.results_path("resident_presence", f"mouse{sid:03d}_absent.npy"), "dyadic_cs")).astype(bool)


def present(sid: int, n_transitions: int) -> np.ndarray:
    """Transitions t -> t + 1 with the resident in view on both frames."""
    a = absent(sid)
    return ~(a[:n_transitions] | a[1:n_transitions + 1])


def readout_block(Fm: np.ndarray, kind: str) -> np.ndarray:
    """the matrix an operator's pose read-out uses (readout.py): SELF<-SELF for 'eig1' / 'eig2', the SELF row (inputs SELF u DIST)
    for 'row'"""
    return Fm[SELF, INPUT] if kind == "row" else Fm[SELF, SELF]


def mars_keypoints(sid: int):
    """The MARS keypoints of one session as tracked: (T, mouse, xy, keypoint) px, mouse 0 the resident, keypoints in SELF order, and
    their confidences (T, mouse, keypoint)."""
    kp = np.load(paths.require(paths.results_path("calms21_raw", f"mouse{sid:03d}_keypoints.npy"), "feature27")).astype(float)
    sc = np.load(paths.require(paths.results_path("calms21_raw", f"mouse{sid:03d}_scores.npy"), "feature27"))
    return kp, sc


LABELS = ("attack", "investigation", "mount", "other")  # CalMS21 codes 0..3
ATTACK, INVESTIGATION, MOUNT, OTHER = range(4)


def labels_next(sid: int, n_transitions: int) -> np.ndarray:
    """Raw CalMS21 annotation of the frame each step produces (t + 1), one per transition."""
    a = np.load(paths.require(paths.results_path("calms21_raw", f"mouse{sid:03d}_annotations.npy"), "feature27")).astype(int)
    return a[1:n_transitions + 1]


@lru_cache(maxsize=None)
def features_raw(sid: int) -> np.ndarray:
    """(27, T) model input before normalisation (px)."""
    return np.load(paths.feature27_dir() / f"FEATURE27_mouse{sid:03d}.npy")


@lru_cache(maxsize=None)
def median_px() -> np.ndarray:
    """(27,) median over sessions of the px-per-unit factors of the state (features.pixels_per_unit), to draw normalised vectors in px."""
    return np.median([pixels_per_unit(features_raw(s)) for s in sessions()], 0)


@lru_cache(maxsize=None)
def self_px() -> np.ndarray:
    """median_px of the SELF dimensions (figures draw poses in px); the dead neck-y dimension is set to 0."""
    k = median_px()[SELF].copy()
    k[k < 1.0] = 0.0
    return k


@lru_cache(maxsize=None)
def transitions():
    """The transition table of the 69 sessions (frames.table), the frame set of every dyadic statistic: sids, n, bounds, session,
    valid = present (resident in view on both frames), labels (raw label of the produced frame t + 1), XI / XO (normalised SELF on
    the input / produced frame), X27 (the whole normalised state on the input frame), separation (mean of the eleven distances on
    the input frame, px)."""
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
    tr = frames.table(sids, n, [present(s, k) for s, k in zip(sids, n)], labels=[labels_next(s, k) for s, k in zip(sids, n)],
                      XI=XI, XO=XO, X27=X27, separation=sep)
    tr.present = tr.valid
    return tr


def near(C: np.ndarray) -> np.ndarray:
    """the near frames: present transitions on which f_4 is silent (c_4 = 0); C = pooled_coefficients()"""
    return transitions().present & (C[3] == 0)


@lru_cache(maxsize=None)
def intruder_position(frame: str = "next") -> np.ndarray:
    """(N, 2) per transition, the intruder's centre in the resident's egocentric frame from the DIRC features of the model input (px;
    x forward, y to the resident's left), on the produced frame ('next') or the input frame ('input')"""
    tr = transitions()
    o = 1 if frame == "next" else 0
    return np.concatenate([features_raw(s)[DIRC, o:k + o].T for s, k in zip(tr.sids, tr.n)])


def intruder_bearing(frame: str = "next") -> np.ndarray:
    """per transition, the intruder's bearing atan2(y, x) of intruder_position (rad; + = the resident's left)"""
    p = intruder_position(frame)
    return np.arctan2(p[:, 1], p[:, 0])


@lru_cache(maxsize=None)
def produced_state() -> np.ndarray:
    """(27, N) the whole normalised state on the produced frame of every transition (transitions().XO is its SELF part)"""
    tr = transitions()
    return np.concatenate([normalise(features_raw(s))[:, 1:k + 1] for s, k in zip(tr.sids, tr.n)], 1)


@lru_cache(maxsize=None)
def mean_pose_direction() -> np.ndarray:
    """m_hat: the unit mean SELF pose of the present transitions' input frames (orients the right singular vectors of a row,
    operators.row_svd)"""
    tr = transitions()
    v = tr.X27[SELF][:, tr.present].mean(1)
    return v / np.linalg.norm(v)


def pooled_coefficients(cs_dir=None) -> np.ndarray:
    """(15, N) coefficients pooled over the sessions of ``transitions()``."""
    return np.concatenate([coefficients(s, cs_dir) for s in sessions()], 1)
