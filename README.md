# social-dLDS

Code for

> **Discovering compositional, interpretable structure in social behavior**
>
> Yue Wan, Sai Koukuntla, Ahmed El Hady, Mikio Aoi, Adam S. Charles
>
> bioRxiv (2026), [doi 10.64898/2026.11.03.764108](https://doi.org/10.64898/2026.11.03.764108)

## Install

Python 3.11 or later.

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -e .          # '.[moseq]' also installs keypoint-MoSeq (Fig 4b, fit.sh kpms)
bash reproduce.sh check             # packages, paths and inputs
```

Julia 1.12.1, only for fitting.

```bash
julia --project=julia -e 'using Pkg; Pkg.instantiate()'
```

Data go to `./data_root` and results to `./out`. To change this, copy `paths.example.yml` to `paths.yml` and edit `data_root`
and `out_root` (and `raw_data_root`, `results_root` to place the downloads or the features and fits elsewhere).

## Reproduce the paper

```bash
bash reproduce.sh data              # once: the downloads and the features
bash reproduce.sh all               # every analysis and figure panel, compared with reproduction/
```

| output | |
| --- | --- |
| `out/analyses/conclusions.md` | every number of the Results text, with the file and field it comes from |
| `out/analyses/<dataset>/<topic>.json` | one result per analysis and dataset (`dyadic`, `single`) |
| `out/figures/<name>/` | one pdf per panel, mapped to the paper in [docs/FIGURE_INDEX.md](docs/FIGURE_INDEX.md) |

Other commands:

```bash
bash reproduce.sh data --videos     # also the CalMS21 videos (only for the video frames of Fig 7d, e)
bash reproduce.sh figures NAME ...  # some figures; bash reproduce.sh lists the names
python analyses/social.py           # one analysis
```

`analyses/timecourse.py` reads the result of `analyses/action_prediction.py`, and `kpms/analyses/decoding_syllables.py` that of
`analyses/decoding.py`. If an input is missing, `all` names the step that makes it and runs the rest. If keypoint-MoSeq is
installed in another environment, set `MOSEQ_PYTHON` to its python for Fig 4b.

## Data

`bash reproduce.sh data` gathers:

| data | source |
| --- | --- |
| CalMS21 Task 1 keypoints and annotations | [CaltechDATA, doi 10.22002/D1.1991](https://doi.org/10.22002/D1.1991) |
| open-field keypoints of single mice | [Zenodo 15171335](https://doi.org/10.5281/zenodo.15171335), `open_field_2D.zip` |
| F_30 and the coefficients of the 69 CalMS21 sessions | this repository, `derived/dyadic/` |
| the single-mouse dictionary and its coefficients | this repository, `derived/single/` |
| the keypoint-MoSeq fit (`results.h5`) | [release v0.2.0](https://github.com/YueWan1/social-dLDS/releases/tag/v0.2.0), `keypoint_moseq_fit.tar.xz` |
| the coefficients of the 14 re-fitted dictionaries | release v0.2.0, `refit_coefficients.tar.xz` |
| the CalMS21 videos (`--videos`) | CaltechDATA |

To rebuild the features (`reproduce.sh data` already does):

```bash
python features/build_features.py --dataset calms21 [--overwrite]
python features/build_features.py --dataset open_field [--overwrite]
```

Each writes `<results_root>/features/<dataset>/`: one `<session>.npy` per session, `sessions.csv` and `encoding.json`.

## Fit from scratch

```bash
bash fit.sh loso --output LOSO_DIR [--folds 1-30]                  # the leave-one-session-out dictionaries (2-3 h for 30 folds)
bash fit.sh consensus --loso-dir LOSO_DIR --output DIR             # F_30 from the folds
bash fit.sh infer --dictionary F.npy --input-dir FEATURES --output DIR   # the coefficients of a fixed dictionary
bash fit.sh refits                                                 # the coefficients of the 14 re-fitted dictionaries
bash fit.sh joint --input-dir FEATURES --output DIR                # one dictionary fitted jointly to the given sessions
bash fit.sh single --output DIR                                    # the single-mouse dictionary
bash fit.sh kpms --demo                                            # checks that keypoint-MoSeq runs
bash fit.sh kpms --output DIR                                      # keypoint-MoSeq with the paper's settings (about 2.5 h)
```

`bash fit.sh` lists the targets; the Julia targets print their options with `--help`. `FEATURES` is `<results_root>/features/calms21`. The
analyses read the published fits (`derived/` and `<results_root>/fits/`). A keypoint-MoSeq refit numbers its syllables differently,
so the syllable numbers of the paper come from the published `results.h5`.

## Licence

Python code MIT; `julia/` GPL-3.0-or-later (`julia/src` is Sai Koukuntla's [dLDS](https://github.com/saikoukunt/dLDS)); fitted
dictionaries and coefficients CC-BY-4.0. See [LICENSE](LICENSE), and cite with [CITATION.cff](CITATION.cff).
