# social-dLDS

Code for:

> **Decomposed Linear Dynamical Systems (dLDS) reveal interpretable temporal
> structure in mouse social behavior**
>
> Yue Wan, Mikio Aoi, Adam Charles

This release does three things:

```text
public data -> FEATURE16 / FEATURE27
one feature session -> Julia dLDS -> Fs.npy / cs.npy
published Fs / cs -> statistical analyses -> paper data panels
```

## Setup

Python 3.11 or later is required.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
cp paths.example.yml paths.yml
# edit paths.yml
bash reproduce.sh check
```

## 1. Build features from the public datasets

Single-mouse data come from keypoint-MoSeq open-field 2D
([Zenodo 15171335](https://doi.org/10.5281/zenodo.15171335)); dyadic data come
from CalMS21 Task 1 ([CaltechDATA](https://doi.org/10.22002/D1.1991)).

```bash
# FEATURE16, one file per open-field session plus the paper QC table
bash features/fetch_zenodo_kpms.sh
bash reproduce.sh features-single

# FEATURE27, one file per CalMS21 session
bash features/fetch_calms21.sh
bash reproduce.sh convert-calms21
bash reproduce.sh features-dyadic
```

The exact coordinates and output directories are documented in
[`features/README.md`](features/README.md).

## 2. Run one Julia dLDS fit

```bash
julia --project=julia -e 'using Pkg; Pkg.instantiate()'
bash reproduce.sh fit-one \
  --input /path/to/FEATURE27_mouse001.npy \
  --output /path/to/run_seed0 \
  --seed 0
```

This command runs one seed for one session and writes `Fs.npy`, `cs.npy` and
`params.txt`; add `--profile single` or `--profile dyadic` for the paper's
hyperparameters (the default `demo` profile is for checking an install). The
paper's own fits use the other drivers: `fit-joint` (single-mouse dictionary),
`fit-loso` and `consensus` (dyadic F_30), `infer` (dyadic coefficients); see
[`julia/README.md`](julia/README.md). The workflow was validated with Julia 1.12.1, including a small
fit/inference run. See
[`julia/README.md`](julia/README.md).

## 3. Recompute the analyses and paper data panels

Download `dlds_derived_models.tar.zst` from the companion link in
[`docs/DATA_AVAILABILITY.md`](docs/DATA_AVAILABILITY.md), then extract it into
the configured `data_root`:

```bash
tar --zstd -xf /path/to/dlds_derived_models.tar.zst \
  -C /path/to/social-dlds-data
```

Feature matrices can instead be rebuilt from the two public source datasets
with the commands in step 1. After the required inputs are present, run:

```bash
python -m pip install -e '.[moseq]'  # required by three MoSeq-rendering panels
bash reproduce.sh statistics   # plots/statistics -> out/statistics/<figure>/*.json
bash reproduce.sh figures      # plots/figures and figures/ -> out/figures, out/fig0N
bash reproduce.sh audit        # drawing rules on every piece in the new form (S1-S6, Figs 5-7)
bash reproduce.sh test         # convention tests and the regression of every statistic
                               # (SOCIAL_DLDS_SLOW_TESTS=1 adds the Fig 7f decoding, about 15 min)
```

Statistics and figures are written under `out/`; tracked values in `derived/`
remain unchanged. See the [`figure index`](docs/FIGURE_INDEX.md) and the
function-level [`code reference`](docs/CODE_REFERENCE.md).

The initial-submission archive does not include the paper's keypoint-MoSeq
`results.h5` files or cleaned keypoint arrays. Batch commands mark the affected
tasks as `SKIP` and continue; the exact coverage is listed in
[`docs/DATA_AVAILABILITY.md`](docs/DATA_AVAILABILITY.md#artifact-coverage).

`features/fetch_derived_bundle.sh` is the versioned-download route for the
permanent Zenodo release, not the initial Google Drive archive. It requires
`SOCIAL_DLDS_ZENODO_RECORD` once that record is published.

## Layout

```text
features/       public-data download, conversion and FEATURE16/27
julia/          dLDS implementation and the drivers of every fit (single session, joint, LOSO, consensus, inference)
dlds_release/   the Methods as a Python package: data/ (data access, state, frame sets), methods/ (the analyses,
                one module per section), plotting/ (drawing only)
plots/          statistics/ (compute, write json) and figures/ (draw from json) for each figure; audit_figures.py
figures/        main-figure scripts of the August release (Figs 1-4), being rewritten into plots/ one figure at a time
tests/          convention tests on synthetic data and the regression of every statistic against tests/reference/
derived/        small canonical values used by published panels
docs/           code structure, code reference, figure index, data availability
scripts/        environment checks
```

[`docs/CODE_STRUCTURE.md`](docs/CODE_STRUCTURE.md) explains how the Methods, statistics and figure layers fit together and which
script produces each panel; [`docs/CODE_REFERENCE.md`](docs/CODE_REFERENCE.md) lists every function.

Python code is MIT licensed; `julia/` is GPL-3.0-or-later. See
[`LICENSE`](LICENSE) and [`CITATION.cff`](CITATION.cff). Data sources and
release files are listed in [`docs/DATA_AVAILABILITY.md`](docs/DATA_AVAILABILITY.md).
