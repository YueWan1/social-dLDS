"""Where everything is: the four roots (paths.yml or the SOCIAL_DLDS_* variables), the inputs in results_root, and the json files the
analyses write and the figures read."""

from __future__ import annotations

import json
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _config() -> dict:
    # paths.yml is a flat file of four keys: read by hand, no PyYAML
    cfg = REPO / "paths.yml"
    pairs = (line.split("#", 1)[0].partition(":") for line in (cfg.read_text().splitlines() if cfg.exists() else []))
    return {k.strip(): v.strip().strip("'\"") for k, sep, v in pairs if sep and v.strip().strip("'\"")}


_CFG = _config()


def _root(env: str, key: str, default: Path) -> Path:
    if value := os.environ.get(env):
        return Path(value).expanduser().resolve()
    path = Path(_CFG.get(key, default)).expanduser()
    return (path if path.is_absolute() else REPO / path).resolve()  # relative to paths.yml, not to the shell


ROOT = _root("SOCIAL_DLDS_ROOT", "data_root", REPO / "data_root")
RAW_ROOT = _root("SOCIAL_DLDS_RAW_ROOT", "raw_data_root", ROOT / "data")
RESULTS_ROOT = _root("SOCIAL_DLDS_RESULTS_ROOT", "results_root", ROOT / "dLDS" / "results")
OUT = _root("SOCIAL_DLDS_OUT", "out_root", REPO / "out")
DERIVED = REPO / "derived"
DICTIONARY = DERIVED / "dyadic" / "F_universal.npy"  # F_30
VIDEOS = RAW_ROOT / "calms21" / "task1_videos_mp4" / "train"  # optional: only the video frames need them

# the inputs in results_root that bash reproduce.sh data makes
INPUTS = {
    "calms21_raw": "calms21_raw",
    "feature27": "feature_inputs_feature27_kp1p0_pose0p5",
    "dyadic_cs": "universal_feature27_kp1p0_pose0p5_meanF30_cs/M15_l1_0.4_smooth_0.15_Flr_2.0_FlrDecay_0.997_decorr_0.1_D27_iter300_snips350/"
                 "infer_l1_0.4_smooth_0.15",
    "moseq_dyadic": "keypoint_moseq/results.h5",
}
_DATA = "bash reproduce.sh data"
NEXT_STEP = {"moseq_dyadic": _DATA + " (a GitHub release asset); or bash fit.sh kpms (about 2.5 h)",
             "refits": _DATA + " (a GitHub release asset); or bash fit.sh refits (about 4 min)"}


class MissingInput(FileNotFoundError):
    """An input of a script is not there yet (scripts/run.py reports it with the next step)."""


class Skip(Exception):
    """An optional input of a script is absent (scripts/run.py reports the script as skipped)."""


def _missing(path, step: str) -> MissingInput:
    msg = f"Required input not found: {path}"
    if not ROOT.exists():
        msg += f"\n  data_root {ROOT} does not exist yet: bash reproduce.sh data makes it (or set it in paths.yml)"
    return MissingInput(msg + f"\n  next step: {step}")


def require(path: Path, what: str = "") -> Path:
    if Path(path).exists():
        return Path(path)
    raise _missing(path, NEXT_STEP.get(what, _DATA))


def need(name: str) -> Path:
    return require(RESULTS_ROOT / INPUTS[name], name)


def out_dir(*parts: str) -> Path:
    d = OUT.joinpath(*parts)
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_result(name: str, data, group: str = "analyses", **dump) -> Path:
    """out/<group>/<name>.json (group 'analyses' for the analyses, 'statistics/kpms' for the keypoint-MoSeq ones)"""
    path = out_dir(group) / f"{name}.json"
    path.write_text(json.dumps(data, **dump))
    print("wrote", path)
    return path


def read_result(name: str, group: str = "analyses"):
    path = OUT / group / f"{name}.json"
    if not path.exists():
        raise _missing(path, "bash reproduce.sh all")
    return json.loads(path.read_text())
