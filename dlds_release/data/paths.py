"""Where the data are.  Every script reaches its inputs and outputs through this module.

Roots, each from an environment variable, else paths.yml, else the default:
  REPO          this repository; derived/ holds the small published values that ship in git (DERIVED)
  ROOT          SOCIAL_DLDS_ROOT, data_root: where the companion archive is unpacked (default REPO/data_root)
  RAW_ROOT      SOCIAL_DLDS_RAW_ROOT, raw_data_root: the public source data (CalMS21; default ROOT/data)
  RESULTS_ROOT  SOCIAL_DLDS_RESULTS_ROOT, results_root: features, fits, coefficients (default ROOT/dLDS/results; set it elsewhere for
                a full refit, so the deposited files stay untouched)
  OUT           SOCIAL_DLDS_OUT, out_root: what the scripts write (default REPO/out); never read as a model input
The accessors (dyadic_cs_dir(), feature27_dir(), moseq_results(), ...) name the published fits exactly, so a script cannot pick up a
neighbouring run.  A missing input raises MissingInput with the step that makes it.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]  # dlds_release/data/paths.py -> the repository


# ---- roots ---------------------------------------------------------------------------------------------------------------------
def _config() -> dict:
    """paths.yml as {key: value}, read by hand: a flat file of four keys does not need PyYAML"""
    cfg_file = REPO / "paths.yml"
    if not cfg_file.exists():
        return {}
    out = {}
    for line in cfg_file.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        key, _, value = line.partition(":")
        value = value.strip().strip("'\"")
        if value:
            out[key.strip()] = value
    return out


_CFG = _config()


def _root(env_var: str, cfg_key: str, default: Path) -> Path:
    if value := os.environ.get(env_var):
        return Path(value).expanduser().resolve()
    if value := _CFG.get(cfg_key):
        path = Path(value).expanduser()
        return (REPO / path).resolve() if not path.is_absolute() else path.resolve()  # relative to paths.yml, not to the shell
    return default.resolve()


ROOT = _root("SOCIAL_DLDS_ROOT", "data_root", REPO / "data_root")
RAW_ROOT = _root("SOCIAL_DLDS_RAW_ROOT", "raw_data_root", ROOT / "data")
RESULTS_ROOT = _root("SOCIAL_DLDS_RESULTS_ROOT", "results_root", ROOT / "dLDS" / "results")
OUT = _root("SOCIAL_DLDS_OUT", "out_root", REPO / "out")
DERIVED = REPO / "derived"


# ---- the published files under RESULTS_ROOT, and how to get each one -----------------------------------------------------------
_DYADIC_STAMP = "M15_l1_0.4_smooth_0.15_Flr_2.0_FlrDecay_0.997_decorr_0.1_D27_iter300_snips350"
_REL = {
    "dyadic_cs": f"universal_feature27_kp1p0_pose0p5_meanF30_cs/{_DYADIC_STAMP}/infer_l1_0.4_smooth_0.15",
    "moseq_dyadic": "keypoint_moseq/results.h5",
    "feature27": "feature_inputs_feature27_kp1p0_pose0p5",
}

_FITS_HINT = "download social_dlds_fits.tar.zst (README.md, Data) and extract it into data_root"
_PROVENANCE = {  # the next step for each missing input
    "dyadic_cs": _FITS_HINT,
    "moseq_dyadic": _FITS_HINT + "; or fit keypoint-MoSeq: bash reproduce.sh fit-kpms (about 2.5 h)",
    "calms21_videos": ("the CalMS21 task 1 videos (CaltechDATA) unpacked as raw_data_root/calms21/task1_videos_mp4/train/"
                       "mouseNNN_task1_annotator1.mp4; only the video-frame figures need them"),
    "feature27": "bash features/fetch_calms21.sh; bash reproduce.sh convert-calms21; bash reproduce.sh features-dyadic",
    "refits": "bash reproduce.sh refits (infers the coefficients of the 14 dictionaries in derived/dyadic/refits, about 4 min)",
    "calms21_raw": ("bash features/fetch_calms21.sh; bash reproduce.sh convert-calms21 "
                    "(writes results_root/calms21_raw/mouseNNN_{keypoints,scores,annotations}.npy)"),
}


# ---- missing inputs ------------------------------------------------------------------------------------------------------------
class MissingInput(FileNotFoundError):
    """An input of a script is not there yet.  The message names the file and the step that makes it (a download, a conversion,
    a feature build, `bash reproduce.sh refits`, another analysis to run first).  scripts/run.py reports it without a traceback and
    exits with status 3, so reproduce.sh can tell a missing input from an error."""


def _missing(path, step: str = "") -> MissingInput:
    lines = [f"Required input not found: {path}"] + ([f"  next step:         {step}"] if step else [])
    return MissingInput("\n".join(lines))


def require(path: Path, what: str = "") -> Path:
    """path, or MissingInput with the roots and the next step for `what` (a key of _PROVENANCE)"""
    path = Path(path)
    if path.exists():
        return path
    lines = [f"Required input not found: {path}", f"  data root (ROOT) = {ROOT}", f"  results root     = {RESULTS_ROOT}"]
    if what in _PROVENANCE:
        lines.append(f"  next step:         {_PROVENANCE[what]}")
    if not ROOT.exists():
        lines.append("  ROOT itself does not exist. Set it in paths.yml (copy paths.example.yml) or export SOCIAL_DLDS_ROOT.")
    raise MissingInput("\n".join(lines))


def results_path(*parts: str) -> Path:
    """a path under RESULTS_ROOT, not created"""
    return RESULTS_ROOT.joinpath(*parts)


# ---- inputs --------------------------------------------------------------------------------------------------------------------
def dyadic_cs_dir() -> Path:
    """the published coefficients: cs_mouseNNN.npy of 69 sessions (mouse036, 96 frames, is shorter than one fitting snippet) and
    F_universal.npy"""
    return require(RESULTS_ROOT / _REL["dyadic_cs"], "dyadic_cs")


def dyadic_dictionary() -> Path:
    """F_30, (15, 27, 27): derived/dyadic/F_universal.npy (ships in git), else the coefficient directory"""
    shipped = DERIVED / "dyadic" / "F_universal.npy"
    if shipped.exists():
        return shipped
    return require(dyadic_cs_dir() / "F_universal.npy", "dyadic_cs")


def feature27_dir() -> Path:
    """the model inputs, FEATURE27_mouseNNN.npy (SELF 14 + DIST 11 + DIRC 2; kp_sigma 1.0, pose_sigma 0.5)"""
    return require(RESULTS_ROOT / _REL["feature27"], "feature27")


def moseq_dir() -> Path:
    """where the dyadic keypoint-MoSeq fit lives (results.h5, config.yml), not created; kpms/fit.py writes a fit here"""
    return RESULTS_ROOT / Path(_REL["moseq_dyadic"]).parent


def moseq_results() -> Path:
    """results.h5 of the published dyadic keypoint-MoSeq fit (kappa = 3e4, 28 substantive syllables)"""
    return require(RESULTS_ROOT / _REL["moseq_dyadic"], "moseq_dyadic")


# ---- outputs: out/analyses/<topic>.json (analyses/), out/statistics/kpms/<name>.json (kpms/analyses/) ---------------------------
def out_dir(*parts: str) -> Path:
    """a directory under OUT, created"""
    d = OUT.joinpath(*parts)
    d.mkdir(parents=True, exist_ok=True)
    return d


def result_path(analysis: str) -> Path:
    """out/analyses/<analysis>.json: settings, results, tests, claims, display of analyses/<analysis>.py"""
    return OUT / "analyses" / f"{analysis}.json"


def write_result(analysis: str, data) -> Path:
    path = out_dir("analyses") / f"{analysis}.json"
    path.write_text(json.dumps(data))
    print("wrote", path)
    return path


def read_result(analysis: str):
    """an analysis's json; MissingInput when analyses/<analysis>.py has not run"""
    path = result_path(analysis)
    if not path.exists():
        raise _missing(path, f"run analyses/{analysis}.py (bash reproduce.sh analyses)")
    return json.loads(path.read_text())


def statistics_path(group: str, name: str) -> Path:
    return OUT / "statistics" / group / f"{name}.json"


def write_statistics(group: str, name: str, data, **dump) -> Path:
    """one json of a kpms/analyses script, group 'kpms' (json.dumps keywords in dump)"""
    path = out_dir("statistics", group) / f"{name}.json"
    path.write_text(json.dumps(data, **dump))
    print("wrote", path)
    return path


def read_statistics(group: str, name: str):
    """a json of a kpms/analyses script; MissingInput when it has not run"""
    path = statistics_path(group, name)
    if not path.exists():
        raise _missing(path, "run the kpms/analyses script that writes it (bash reproduce.sh kpms)")
    return json.loads(path.read_text())
