"""The data layer: where the data are, how the model state is built, and which frames every statistic uses.

  paths       the roots (repository, data, raw data, results, outputs), the published fits, the statistics json files
  calms21     Dataset: the CalMS21 task 1 training JSON as per-session arrays (convert, load)
  keypoints   Dataset and preprocessing: confidence QC and smoothing of the CalMS21 keypoints
  features    Egocentric interaction feature encoding: encode_dyadic, the state layout (SELF / DIST / DIRC) and its normalisation
  frames      Analysis Frames; Active frames and phases: the transition table, exact non-zero activation, phase size limits
  dyadic      the CalMS21 dataset: sessions, dictionaries (F_30, re-fits), coefficients, labels, presence, transitions(), near()

Nothing here imports dlds_release.methods or dlds_release.plotting.
"""
