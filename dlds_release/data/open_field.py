"""Zenodo, doi 10.5281/zenodo.15171335)"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import keypoints, paths

RAW = paths.RAW_ROOT / "keypoint_moseq_zenodo_15171335" / "open_field_2D" / "videos"
TRACKED = ("tail", "spine4", "spine3", "spine2", "spine1", "head", "nose", "right ear", "left ear")  
PARTS = ("spine4", "spine3", "spine2", "spine1", "head", "nose", "r_ear", "l_ear")  
SPINE4, NOSE = 0, 5
ENCODING = dict(origin="median", axis=(SPINE4, NOSE), eps=0.0)
QC_LONG_GAP = 0.05  

SELF = slice(0, 16)
BLOCKS = {"SELF": SELF}
FEATURE_NAMES = tuple(f"{p} {a}" for p in PARTS for a in ("fwd", "left"))


def files() -> list[Path]:
    return sorted(paths.require(RAW, "open_field_raw").glob("*.h5"))


def session_id(path: Path) -> str:
    return path.stem.split("DLC", 1)[0].removesuffix(".top.ir").rstrip(".")


def load(path: Path) -> tuple[np.ndarray, np.ndarray]:
    import h5py
    with h5py.File(path, "r") as f:
        table = f["df_with_missing"]
        axes = bytes(table.attrs["non_index_axes"])
        first = [axes.find(f"V{p}\n".encode()) for p in TRACKED]  
        assert min(first) >= 0 and first == sorted(first), f"{path}: unexpected DeepLabCut columns"
        values = table["table"]["values_block_0"]
    values = values.reshape(len(values), 1, len(TRACKED), 3).astype(float)
    return values[..., :2], values[..., 2]


def prepared(path: Path):
    """(T, 1, 8, 2)"""
    kp, conf = load(path)
    conf = keypoints.mark_outliers(kp, conf)
    use = [TRACKED.index(p) for p in TRACKED[1:]]
    return keypoints.clean(kp[:, :, use], conf[:, :, use])[0], conf[:, :, use]


def qc(confidence) -> dict:
    bad = confidence[:, 0] < keypoints.CONF_THRESHOLD
    out = {f"{p}_long_gap": keypoints.long_gap_fraction(bad[:, i]) for p, i in (("nose", NOSE), ("spine4", SPINE4))}
    return dict(out, passed=all(v <= QC_LONG_GAP for v in out.values()))
