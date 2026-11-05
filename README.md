Code for

> **Discovering compositional, interpretable structure in social behavior**
>
> Yue Wan, Sai Koukuntla, Ahmed El Hady, Mikio Aoi, Adam S. Charles
>
> bioRxiv (2026), [doi 10.64898/2026.11.03.764108](https://doi.org/10.64898/2026.11.03.764108)

```text
keypoints (CalMS21 pairs, open-field single mice) -> features (features/) -> dLDS fit in Julia (julia/, fit.sh) -> F and c (derived/)
F, c, keypoints -> analyses/ (the claims, out/analyses/<dataset>/) -> plots/figures/ (the panels, out/figures/<name>/)
```

## Install

Python 3.11 or later.

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -e .        # '.[moseq]' adds keypoint-MoSeq, for Fig 4b and for fitting it
bash reproduce.sh check
```

Everything is written under `./data_root` and `./out`; `paths.example.yml` says how to put it elsewhere.

## Reproduce the paper

```bash
bash reproduce.sh data            # once: the data below (940 MB of downloads, then about 30 s)
bash reproduce.sh all             # every analysis and figure panel, compared with the published results (about 4 min)
```

`all` writes the claims of the paper, each with its value and its test, to `out/analyses/conclusions.md` (one json per analysis
and dataset in `out/analyses/dyadic/` and `out/analyses/single/`) and the data panels of the figures to `out/figures/<name>/`, one pdf per panel
([docs/FIGURE_INDEX.md](docs/FIGURE_INDEX.md) maps them to the paper). It ends by comparing every result with the published one in
`reproduction/`. A step whose input is absent is reported with the step that makes it, and the others still run.

## Data

`bash reproduce.sh data` gathers:

| | size | from |
| --- | ---: | --- |
| CalMS21 Task 1 keypoints and annotations (two mice) | 457 MB | [CaltechDATA, doi 10.22002/D1.1991](https://doi.org/10.22002/D1.1991), converted and encoded ([features/README.md](features/README.md)) |
| keypoint-MoSeq open-field tracking (one mouse) | 288 MB | [Zenodo 15171335](https://doi.org/10.5281/zenodo.15171335), `open_field_2D.zip`, encoded the same way |
| F_30 and the coefficients of the 69 CalMS21 sessions | 11.5 MB | this repository, `derived/dyadic/` |
| the single-mouse dictionary and the coefficients of its five sessions | 4.2 MB | this repository, `derived/single/` |
| the keypoint-MoSeq fit (`results.h5`, kappa = 3e4) | 29 MB | the [v0.2.0 release](https://github.com/YueWan1/social-dLDS/releases/tag/v0.2.0), `keypoint_moseq_fit.tar.xz` |
| the coefficients of the 14 re-fitted dictionaries | 161 MB | the same release, `refit_coefficients.tar.xz` |
| the CalMS21 videos (only for the video frames of Fig 7d, e) | 26 GB | CaltechDATA, with `bash reproduce.sh data --videos` |

## Fit from scratch

`bash fit.sh` fits the models instead of using the published fits: the leave-one-session-out dictionaries and their consensus F_30,
the coefficients of a dictionary, the 14 re-fits, the single-mouse dictionary, keypoint-MoSeq ([julia/README.md](julia/README.md),
[kpms/README.md](kpms/README.md)). A keypoint-MoSeq refit is a new Gibbs chain whose syllables are numbered differently, so the
paper's syllable numbers come from the published `results.h5`.

## Layout

```text
reproduce.sh    the data, every analysis and figure, and the comparison with reproduction/
fit.sh          the fits from scratch
features/       the downloads and the features of both datasets
julia/          the dLDS model and the drivers of the fits
dlds_release/   the Methods as a package: data/methods/plotting/
analyses/       one script per result of the paper, with its tests
plots/figures/  one script per figure
kpms/           the keypoint-MoSeq comparison on CalMS21: the fit, its analyses, Fig 4b
derived/        the dictionaries and coefficients: dyadic/ (F_30, the re-fitted dictionaries), single/
reproduction/   the published results that reproduce.sh all is compared with
scripts/        the script runner, the data step, the comparison, the environment check
```

## Licence

Python code: MIT. `julia/`: GPL-3.0-or-later. Fitted dictionaries and coefficients: CC-BY-4.0. See [LICENSE](LICENSE); cite with
[CITATION.cff](CITATION.cff).




# Feature preprocessing

The tracking of each session is cleaned, smoothed and encoded into one matrix `(features, frames)`, by the same encoder (`dlds_release/data/features.py: encode`).

```bash
bash reproduce.sh data                                            
python3 features/build_features.py --dataset calms21 [--overwrite]
python3 features/build_features.py --dataset open_field [--overwrite]
```

| dataset | source | sessions | features |
| --- | --- | --- | --- |
| CalMS21 Task 1, two mice | [CaltechDATA, doi 10.22002/D1.1991](https://doi.org/10.22002/D1.1991) 
| keypoint-MoSeq open field, one mouse | [Zenodo 15171335](https://doi.org/10.5281/zenodo.15171335)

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

We aborted `mouse036` because it has only 96 frames.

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
`encoding.json` (the recipe). 
Raw downloads go to `raw_data_root`, everything else to `results_root` (see `paths.yml`). 



## Set up Julia

The release uses Julia 1.12.1.

```bash
julia --project=julia -e 'using Pkg; Pkg.instantiate()'
```

The drivers were checked with Julia 1.12.1 (the global fit and the inference above).


## Implementation

The paper uses the no-observation path: the feature vector is the model state,
`fit_no_obs_model` learns the operator dictionary, and
`infer_no_obs_state` estimates the coefficients. Features are normalized per
session by dimension-wise standard deviation and then by the 99th percentile
of the absolute values, matching the paper pipeline.

The model code in `src/` is Sai Koukuntla's dLDS (https://github.com/saikoukunt/dLDS); the header of each file says what this
version does differently. This directory is licensed under GNU GPL v3 or later (`julia/LICENSE`).


# Leave-one-session-out fits

The published dictionary F_30 is the sign-aligned mean of the leave-one-session-out dictionaries of folds 001-030 (Methods,
"Dictionary fitting"). `fit_loso.jl` fits the folds (fold k holds out session k; 4-6 min per fold with 12 workers) and
`consensus.jl` aligns the sign of every operator to the first fold and averages:

```bash
bash fit.sh loso --output LOSO_ROOT [--folds 1-30]               # julia/loso/fit_loso.jl, on the CalMS21 features
bash fit.sh consensus --loso-dir LOSO_ROOT --output DIR          # julia/loso/consensus.jl, folds 1-30 by default
```

Checks against the published files: a refit of fold 001 matches the published fold to 4e-15, and `consensus.jl` on the published
folds 001-030 reproduces `derived/dyadic/F_universal.npy` to 1.1e-16.

