"""CalMS21 task 1 (the dyadic dataset): the training JSON as per-session arrays (keypoints, scores, annotations), and the recipe
and layout of its model input (27-D: SELF, DIST, DIRC)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from . import keypoints, paths

FIELDS = ("keypoints", "scores", "annotations")
RAW_DIR = paths.RESULTS_ROOT / paths.INPUTS["calms21_raw"]
_SEQUENCE = re.compile(r"^task1/train/mouse(\d{3})_task1_annotator1$")

PARTS = ("nose", "l_ear", "r_ear", "neck", "l_hip", "r_hip", "tail")  # MARS, for both mice; mouse 0 is the resident
NOSE, NECK, HIPS, TAIL = 0, 3, (4, 5), 6
KP_SIGMA = 1.0  # frames, the smoothing of the keypoints
ENCODING = dict(origin="mean", axis=(None, NECK), partner=dict(nose=NOSE, tail=TAIL, head=(1, 0, 2, 3), body=(3, 4, 6, 5)), pose_sigma=0.5)

SELF, DIST, DIRC = slice(0, 14), slice(14, 25), slice(25, 27)
INPUT = slice(0, 25)
BLOCKS = {"SELF": SELF, "DIST": DIST, "DIRC": DIRC}
BLOCK_PAIRS = [(r, s) for r in BLOCKS for s in BLOCKS]
DIST_NAMES = ("cent", "nose", "l ear", "r ear", "neck", "l hip", "r hip", "tail", "n–I head", "n–I body", "n–I tail")
DIST_ORDER = (0, 7, 5, 6, 4, 2, 3, 1, 8, 9, 10)
FEATURE_NAMES = tuple(f"{p} {a}" for p in PARTS for a in ("fwd", "left")) + DIST_NAMES + ("intruder fwd", "intruder left")


def read_json(path: Path) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    out = {}
    for key, s in json.loads(Path(path).read_text())["annotator-id_0"].items():
        kp, sc = np.asarray(s["keypoints"], np.float32), np.asarray(s["scores"], np.float32)
        ann = np.asarray(s["annotations"]).astype(np.int8)
        if kp.shape[1:] != (2, 2, 7) or sc.shape != (len(kp), 2, 7) or ann.shape != (len(kp),):
            raise ValueError(f"{key}: not the CalMS21 task 1 layout ({kp.shape}, {sc.shape}, {ann.shape})")
        out[int(_SEQUENCE.fullmatch(key).group(1))] = kp, sc, ann
    if sorted(out) != list(range(1, 71)):
        raise ValueError(f"expected sessions 1-70, found {sorted(out)}")
    return dict(sorted(out.items()))


def convert(json_path: Path, out_dir: Path | None = None, overwrite: bool = False) -> dict[int, int]:
    out_dir = Path(out_dir or RAW_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = {}
    for sid, arrays in read_json(json_path).items():
        for field, a in zip(FIELDS, arrays):
            f = out_dir / f"mouse{sid:03d}_{field}.npy"
            if overwrite or not f.exists():
                np.save(f, a)
        frames[sid] = len(arrays[0])
    return frames


def load(sid: int, root: Path | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """keypoints (T, mouse, keypoint, xy) px, scores (T, mouse, keypoint) and annotations (T,) of one session"""
    root = Path(root or RAW_DIR)
    kp, sc, ann = (np.load(paths.require(root / f"mouse{sid:03d}_{field}.npy", "calms21_raw")) for field in FIELDS)
    return kp.transpose(0, 1, 3, 2), sc, ann


def prepared(sid: int):
    """(the cleaned and smoothed keypoints of one session, its full-pose failures: frames where > 60% of the samples are low)"""
    kp, sc, _ = load(sid)
    kp, failure = keypoints.clean(kp, sc)
    return keypoints.smooth(kp, KP_SIGMA), failure
