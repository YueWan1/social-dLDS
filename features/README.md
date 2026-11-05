# Feature preprocessing

Both datasets go through one pipeline. The tracking of each session is cleaned,
smoothed and encoded into one matrix of shape `(features, frames)`, by the same
encoder (`dlds_release/data/features.py: encode`) with a recipe per dataset
(`calms21.ENCODING`, `open_field.ENCODING`).

```bash
bash reproduce.sh data                                             # downloads what is missing, then builds both
python3 features/build_features.py --dataset calms21 [--overwrite]
python3 features/build_features.py --dataset open_field [--overwrite]
```

| dataset | source | sessions | features |
| --- | --- | --- | --- |
| CalMS21 Task 1, two mice | [CaltechDATA, doi 10.22002/D1.1991](https://doi.org/10.22002/D1.1991) (`fetch_calms21.sh`, 457 MB) | 70 | 27: SELF 0–13, DIST 14–24, DIRC 25–26 |
| keypoint-MoSeq open field, one mouse | [Zenodo 15171335](https://doi.org/10.5281/zenodo.15171335), `open_field_2D.zip` (`fetch_open_field.sh`, 288 MB) | 10, of which 5 pass QC | 16: SELF |

## CalMS21

`calms21_to_npy.py` splits the public JSON into per-session keypoints,
confidence scores and labels (`dlds_release/data/calms21.py`), checks the
schema, shapes, labels and coordinate orientation, and writes them as float32
to `<results_root>/calms21_raw/`. The builder then interpolates the
low-confidence samples (`keypoints.clean`), smooths the keypoints with a
Gaussian of 1 frame (`keypoints.smooth`) and encodes the pair: the resident's
seven keypoints in its own frame (origin the keypoint mean, axis centroid to
neck), the 11 distances to the intruder (DIST) and the intruder's centroid in the
resident's frame (DIRC).
The SELF block is then smoothed with a Gaussian of 0.5 frames.

`mouse036` has only 96 frames. It is encoded but was too short for the 200-frame
fitting snippets, so the deposited coefficients cover 69 of the 70 sessions.

## Open field

`open_field.prepared` reads the DeepLabCut tracking (`.h5`), marks a keypoint as an
outlier where it lies farther from the frame's median keypoint than its session
median plus 6 MAD, drops the tail tip and interpolates
the low-confidence samples. It does not smooth. The encoding puts the eight
keypoints in the frame of the body axis (origin the keypoint median, axis spine4
to nose). A session passes QC when nose and spine4 each spend at most 5% of the
frames in low-confidence gaps longer than 30 frames; the dictionary is fitted to
the five sessions that pass (`passed` in `sessions.csv`).

The published single-mouse fit used features from an earlier script. This
builder reproduces them to within 2e-14 px (floating-point order).

## Outputs

`<results_root>/features/<dataset>/` holds one `<session>.npy` per session,
`sessions.csv` (frames, and the failure frames or the QC of each session) and
`encoding.json` (the recipe). Raw downloads go to `raw_data_root`, everything
else to `results_root` (see `paths.yml`). Existing sessions are kept unless
`--overwrite` is passed.
