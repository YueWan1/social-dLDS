"""Methods, Dataset and preprocessing: the CalMS21 task 1 training split as per-session arrays, written once.

Source: calms21_task1_train.json inside task1_classic_classification.zip (CaltechDATA, doi:10.22002/D1.1991; fetched by
features/fetch_calms21.sh).  For each of its 70 sessions it holds the MARS keypoints of both animals in image pixels (1024 x 570,
y pointing down), their confidences and the frame annotations.

convert() writes them unchanged except for the data type, one file per session and field under raw_dir():
  mouseNNN_keypoints.npy    (T, mouse, xy, keypoint) float32; mouse 0 is the resident, keypoints in features.SELF_PARTS order
                            (nose, left ear, right ear, neck, left hip, right hip, tail base)
  mouseNNN_scores.npy       (T, mouse, keypoint) float32 confidences in [0, 1]
  mouseNNN_annotations.npy  (T,) int8 labels, LABELS order (attack 0, investigation 1, mount 2, other 3)
float32 is the type the published model inputs were built from; with float64 coordinates the features differ by about 1e-7 of their
size.  mouse036 has 96 frames, fewer than one 200-frame fitting snippet, so it is converted but left out of the fits.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from . import paths

SESSION_IDS = tuple(range(1, 71))
LABELS = ("attack", "investigation", "mount", "other")
IMAGE_W, IMAGE_H = 1024, 570
FPS = 30.0
FIELDS = ("keypoints", "scores", "annotations")

_GROUP = "annotator-id_0"
_SEQUENCE = re.compile(r"^task1/train/mouse(\d{3})_task1_annotator1$")


class SchemaError(RuntimeError):
    """The file does not match the CalMS21 task 1 training split."""


def raw_dir() -> Path:
    """Where convert() writes the per-session arrays and load() reads them."""
    return paths.results_path("calms21_raw")


def find_json(root: Path | None = None) -> Path | None:
    """calms21_task1_train.json under the raw data root (as unpacked by features/fetch_calms21.sh), or None."""
    root = Path(root) if root is not None else paths.RAW_ROOT / "calms21"
    hits = sorted(root.rglob("calms21_task1_train.json")) if root.exists() else []
    return hits[0] if hits else None


def session_arrays(key: str, payload: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """keypoints (T, 2, 2, 7), scores (T, 2, 7) and annotations (T,) of one sequence of the JSON, checked against the schema."""
    missing = set(FIELDS) - payload.keys()
    if missing:
        raise SchemaError(f"{key}: missing {sorted(missing)}")
    kp = np.asarray(payload["keypoints"], dtype=np.float32)
    sc = np.asarray(payload["scores"], dtype=np.float32)
    ann = np.asarray(payload["annotations"])
    T = len(kp)
    if kp.shape != (T, 2, 2, 7) or sc.shape != (T, 2, 7) or ann.shape != (T,):
        raise SchemaError(f"{key}: shapes {kp.shape}, {sc.shape}, {ann.shape}; expected (T, 2, 2, 7), (T, 2, 7), (T,)")
    if not np.isfinite(sc).all() or sc.min() < 0 or sc.max() > 1:
        raise SchemaError(f"{key}: confidences must be finite and in [0, 1]")
    if not set(np.unique(ann)) <= set(range(len(LABELS))):
        raise SchemaError(f"{key}: labels outside 0..{len(LABELS) - 1}")
    vocab = (payload.get("metadata") or {}).get("vocab")
    if vocab is not None and dict(vocab) != {name: i for i, name in enumerate(LABELS)}:
        raise SchemaError(f"{key}: label vocabulary {vocab} differs from {LABELS}")
    with np.errstate(invalid="ignore"):  # an x/y swap would put y beyond the 570-px height
        x99, y99 = np.nanpercentile(kp[:, :, 0], 99), np.nanpercentile(kp[:, :, 1], 99)
    if x99 > IMAGE_W * 1.05 or y99 > IMAGE_H * 1.05:
        raise SchemaError(f"{key}: coordinates exceed the {IMAGE_W} x {IMAGE_H} frame (x99 {x99:.0f}, y99 {y99:.0f})")
    return kp, sc, ann.astype(np.int8)


def read_json(path: Path) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """{session id: (keypoints, scores, annotations)} for every session of the training JSON (about 1.2 GB; needs several GB of
    memory and a minute or two)."""
    with Path(path).open() as f:
        blob = json.load(f)
    if _GROUP not in blob:
        raise SchemaError(f"top-level key {_GROUP!r} not found in {path}")
    out = {}
    for key, payload in blob[_GROUP].items():
        m = _SEQUENCE.fullmatch(key)
        if m is None:
            raise SchemaError(f"unexpected sequence {key!r}; expected the task 1 training split")
        out[int(m.group(1))] = session_arrays(key, payload)
    if tuple(sorted(out)) != SESSION_IDS:
        raise SchemaError(f"expected sessions 1-70, found {sorted(out)}")
    return dict(sorted(out.items()))


def convert(json_path: Path, out_dir: Path | None = None, overwrite: bool = False) -> dict[int, int]:
    """Write the arrays of every session (module docstring) and return {session id: frames}.  Existing files are kept unless
    overwrite is set."""
    out_dir = Path(out_dir) if out_dir is not None else raw_dir()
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
    """keypoints (T, mouse, xy, keypoint), scores (T, mouse, keypoint) and annotations (T,) of one session, as written by convert()."""
    root = Path(root) if root is not None else raw_dir()
    return tuple(np.load(paths.require(root / f"mouse{sid:03d}_{field}.npy", "calms21_raw")) for field in FIELDS)
