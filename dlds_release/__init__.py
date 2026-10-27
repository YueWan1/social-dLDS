"""Shared helpers for the social-dLDS release.

Install in editable mode from the repository root so every stage script can
import it regardless of where it is run from::

    pip install -e .

Modules, one per section of the Methods (statistics scripts import these; figure scripts add dlds_release.plotting):
    paths       where the data are (four roots: repository, data, raw data, results, outputs)
    keypoints   Dataset and preprocessing: cleaning of the CalMS21 keypoints
    features    Egocentric interaction feature encoding: state layout (SELF / DIST / DIRC), observation map D
    dyadic      the CalMS21 dataset: sessions, dictionaries (F_30, re-fits), coefficients, labels, presence, transitions()
    single      the single-mouse dataset: sessions, dictionary, coefficients, transitions()
    frames      Analysis Frames: alignment t -> t + 1, valid transitions, exact non-zero activation, phase size limits
    operators   Reading the operators block by block: block profile, read blocks, EVD / SVD, eta_1, level form, rigid rotation
    readout     Pose read-out and its test (V1)
    nulls       Null methodology: per-session circular shifts, enrichment, permutation, p and z
    geometry    vector and angle helpers; two-animal geometry from the keypoints
    refits      Re-fitted dictionaries: the functions looked for in each dictionary
    plotting    style, labels, panels, skeleton, shared figure pieces (see plotting/__init__.py)
    kpms_clip_video_frames   keypoint-MoSeq video clip frames for Figs 1-3 (August release)
"""

from . import paths  # noqa: F401

__version__ = "0.1.0"
