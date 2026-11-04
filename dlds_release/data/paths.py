"""Where everything is: the four roots (paths.yml or the SOCIAL_DLDS_* variables), the published fits, and the json files the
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

_DYADIC_STAMP = "M15_l1_0.4_smooth_0.15_Flr_2.0_FlrDecay_0.997_decorr_0.1_D27_iter300_snips350"
_REL = {
    "dyadic_cs": f"universal_feature27_kp1p0_pose0p5_meanF30_cs/{_DYADIC_STAMP}/infer_l1_0.4_smooth_0.15",
    "moseq_dyadic": "keypoint_moseq/results.h5",
    "feature27": "feature_inputs_feature27_kp1p0_pose0p5",
}
_FITS = "download social_dlds_fits.tar.zst (README, Data) and extract it into data_root"
_CALMS21 = "bash features/fetch_calms21.sh; bash reproduce.sh convert-calms21"
NEXT_STEP = {"dyadic_cs": _FITS, "moseq_dyadic": _FITS + "; or bash reproduce.sh fit-kpms (about 2.5 h)",
             "feature27": _CALMS21 + "; bash reproduce.sh features-dyadic", "calms21_raw": _CALMS21,
             "refits": "bash reproduce.sh refits (about 4 min)"}


class MissingInput(FileNotFoundError):
    """An input of a script is not there yet (scripts/run.py reports it with the next step)."""


class Skip(Exception):
    """An optional input of a script is absent (scripts/run.py reports the script as skipped)."""


def _missing(path, step: str) -> MissingInput:
    msg = f"Required input not found: {path}"
    if not ROOT.exists():
        msg += f"\n  data_root {ROOT} does not exist: set it in paths.yml or SOCIAL_DLDS_ROOT"
    return MissingInput(msg + (f"\n  next step: {step}" if step else ""))


def require(path: Path, what: str = "") -> Path:
    if Path(path).exists():
        return Path(path)
    raise _missing(path, NEXT_STEP.get(what, ""))


def videos() -> Path:
    """the CalMS21 videos (optional, only the video frames need them)"""
    return RAW_ROOT / "calms21" / "task1_videos_mp4" / "train"


def results_path(*parts: str) -> Path:
    return RESULTS_ROOT.joinpath(*parts)


def dyadic_cs_dir() -> Path:
    return require(RESULTS_ROOT / _REL["dyadic_cs"], "dyadic_cs")


def dyadic_dictionary() -> Path:
    """F_30 (15, 27, 27): the copy in derived/, else the one in the published fits"""
    shipped = DERIVED / "dyadic" / "F_universal.npy"
    return shipped if shipped.exists() else require(dyadic_cs_dir() / "F_universal.npy", "dyadic_cs")


def feature27_dir() -> Path:
    return require(RESULTS_ROOT / _REL["feature27"], "feature27")


def moseq_dir() -> Path:
    return RESULTS_ROOT / Path(_REL["moseq_dyadic"]).parent


def moseq_results() -> Path:
    return require(RESULTS_ROOT / _REL["moseq_dyadic"], "moseq_dyadic")


def out_dir(*parts: str) -> Path:
    d = OUT.joinpath(*parts)
    d.mkdir(parents=True, exist_ok=True)
    return d


def _write(path: Path, data, **dump) -> Path:
    path.write_text(json.dumps(data, **dump))
    print("wrote", path)
    return path


def _read(path: Path, step: str):
    if not path.exists():
        raise _missing(path, step)
    return json.loads(path.read_text())


def result_path(analysis: str) -> Path:
    return OUT / "analyses" / f"{analysis}.json"


def write_result(analysis: str, data) -> Path:
    return _write(out_dir("analyses") / f"{analysis}.json", data)


def read_result(analysis: str):
    return _read(result_path(analysis), f"run analyses/{analysis}.py (bash reproduce.sh analyses)")


def statistics_path(group: str, name: str) -> Path:
    return OUT / "statistics" / group / f"{name}.json"


def write_statistics(group: str, name: str, data, **dump) -> Path:
    return _write(out_dir("statistics", group) / f"{name}.json", data, **dump)


def read_statistics(group: str, name: str):
    return _read(statistics_path(group, name), "run the kpms/analyses script that writes it (bash reproduce.sh kpms)")
