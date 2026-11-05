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
