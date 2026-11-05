"""The CalMS21 task 1 training split (one JSON file) as per-session arrays: keypoints, scores and annotations."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from . import paths

FIELDS = ("keypoints", "scores", "annotations")
RAW_DIR = paths.RESULTS_ROOT / paths.INPUTS["calms21_raw"]
_SEQUENCE = re.compile(r"^task1/train/mouse(\d{3})_task1_annotator1$")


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
    """keypoints (T, mouse, xy, keypoint), scores (T, mouse, keypoint) and annotations (T,) of one session"""
    root = Path(root or RAW_DIR)
    return tuple(np.load(paths.require(root / f"mouse{sid:03d}_{field}.npy", "calms21_raw")) for field in FIELDS)
