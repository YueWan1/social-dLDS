# Feature preprocessing

The public pipeline converts the CalMS21 dataset into one NumPy matrix per
session, of shape `(features, frames)`.

## FEATURE27: two mice

Input: CalMS21 Task 1 from
[CaltechDATA](https://doi.org/10.22002/D1.1991).

```bash
bash reproduce.sh data     # fetch_calms21.sh, then calms21_to_npy.py and build_feature27_dyadic.py (about 15 s after the download)
```

`calms21_to_npy.py` first splits the public JSON into per-session keypoints,
confidence scores and labels (`dlds_release/data/calms21.py`), checks the public
schema, shapes, labels and coordinate orientation, and writes them as float32 to
`<results_root>/calms21_raw/`, the files every dyadic analysis reads. The feature
builder then cleans and smooths the keypoints (`keypoints.clean_calms21`,
`smooth_calms21`) and encodes them (`features.encode_dyadic`).

The feature builder then produces:

| dimensions | block | contents |
| --- | --- | --- |
| 0–13 | SELF | resident pose in its heading frame |
| 14–24 | DIST | centroid, matched-keypoint and head/body/tail distances |
| 25–26 | DIRC | partner centroid in the resident frame |

The published smoothing values are the defaults:
`--kp-sigma 1.0 --pose-sigma 0.5`. Output goes to
`<results_root>/feature_inputs_feature27_kp1p0_pose0p5/`.

`mouse036` has only 96 frames. It is converted to FEATURE27 but was too short
for the paper's 200-frame fitting snippets, so the deposited coefficients cover
69 of the 70 sessions.

## Paths and overwrite policy

Raw downloads use `raw_data_root`; the converted CalMS21 arrays and the feature
outputs use `results_root`. Configure both in `paths.yml` or with the environment
variables documented in the root README.

The builder does not replace existing feature exports unless `--overwrite` is
passed explicitly.
