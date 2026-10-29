# social-dLDS

Code for

> **Decomposed Linear Dynamical Systems (dLDS) reveal interpretable temporal structure in mouse social behavior**
>
> Yue Wan, Sai Koukuntla, Ahmed El Hady, Mikio Aoi, Adam S. Charles

This version covers the two-mouse analysis (CalMS21). The single-mouse open-field analysis of the paper (Figs 1-3) will be added
in a later version.

```text
CalMS21 keypoints -> FEATURE27 (features/) -> dLDS fit in Julia (julia/) -> dictionary F and coefficients c
F, c -> analyses/ (statistics and tests, out/analyses/) -> plots/figures/ (out/figures/<name>/, one pdf per panel)
```

## Install

Python 3.11 or later; Julia 1.12 for the fits.

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -e .                                # '.[moseq]' adds keypoint-MoSeq, for Fig 4b and fit-kpms
julia --project=julia -e 'using Pkg; Pkg.instantiate()'
cp paths.example.yml paths.yml                            # where the data and the outputs go
bash reproduce.sh check
```

## Data

- **CalMS21 Task 1** ([CaltechDATA, doi 10.22002/D1.1991](https://doi.org/10.22002/D1.1991)) is downloaded from its record, not
  redistributed. Download, convert and build the model input (details in [features/README.md](features/README.md)):

  ```bash
  bash features/fetch_calms21.sh
  bash reproduce.sh convert-calms21
  bash reproduce.sh features-dyadic
  ```

- **The paper's fits**, `social_dlds_fits.tar.zst` (42 MB, [download](LINK_TO_BE_ADDED), SHA-256
  `5e51ce4c4ba171134fc1d23252e7fcd07ce80b9b8353fdeaf9019f7d23a6848d`): the dLDS dictionary F_30 with the coefficients of the 69
  sessions, and the keypoint-MoSeq fit (`results.h5`, kappa = 3e4). Extract it into `data_root`:

  ```bash
  tar --zstd -xf social_dlds_fits.tar.zst -C <data_root>
  ```

  F_30 and the 14 re-fitted dictionaries also ship in `derived/dyadic/`.

- **The CalMS21 videos** (the same record) are needed only for the video frames of Fig 7d and e; unpack them as
  `raw_data_root/calms21/task1_videos_mp4/train/`. Without them that figure is reported as skipped.

## Reproduce

```bash
bash reproduce.sh fit-global   # optional: fit one dictionary to all 69 sessions with the paper's settings (about 4 min, 12 workers)
bash reproduce.sh fit-kpms     # optional: fit keypoint-MoSeq with the paper's settings (about 2.5 h; --demo checks it in seconds)
bash reproduce.sh refits       # the coefficients of the 14 re-fitted dictionaries (about 4 min)
bash reproduce.sh analyses     # every analysis -> out/analyses/<topic>.json and out/analyses/conclusions.md
bash reproduce.sh kpms         # the keypoint-MoSeq side of the analyses -> out/statistics/kpms/
bash reproduce.sh figures      # every figure -> out/figures/<name>/
bash reproduce.sh test         # convention tests, and every analysis against tests/reference/ (about 3 min)
```

The analyses use the published dictionary F_30, the mean of 30 leave-one-session-out fits (Methods); the global fit agrees with
it (cos 0.997). Fitting and inference options are in [julia/README.md](julia/README.md). A keypoint-MoSeq refit is a new Gibbs
chain: its syllables are numbered differently from the published fit, so the paper's syllable numbers come from the published
`results.h5`; see [kpms/README.md](kpms/README.md).

Each target runs every script and ends with a summary: what ran, what was skipped (an input that is not distributed), what is
missing (with the step that makes it) and what failed (with its traceback above). `out/analyses/conclusions.md` lists every claim
of the paper with its value and its test. Which paper panel each figure file is: [docs/FIGURE_INDEX.md](docs/FIGURE_INDEX.md).

## Layout

```text
features/       CalMS21 download, conversion and FEATURE27
julia/          the dLDS model and the drivers of the fits
dlds_release/   the Methods as a package: data/, methods/ (every computation and test), plotting/
analyses/       one script per result of the paper, with its tests
plots/figures/  one script per figure
kpms/           the keypoint-MoSeq comparison: the fit, its analyses, Fig 4b
tests/          convention tests on synthetic data; regression against tests/reference/
derived/        F_30 and the re-fitted dictionaries
scripts/        environment check and the script runner
```

## Licence

Python code: MIT. `julia/`: GPL-3.0-or-later. Fitted dictionaries and coefficients: CC-BY-4.0. See [LICENSE](LICENSE); cite with
[CITATION.cff](CITATION.cff).
