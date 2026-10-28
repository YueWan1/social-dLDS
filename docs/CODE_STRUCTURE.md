# Code structure

This page describes how the release is organised: where each method is computed, how each published number is produced, and how each figure is drawn from those numbers. Function-level details are in [`CODE_REFERENCE.md`](CODE_REFERENCE.md). The mapping from paper panels to output files is in [`FIGURE_INDEX.md`](FIGURE_INDEX.md).

## The layers

```text
public data ──features/──▶ FEATURE16 / FEATURE27 ──julia/──▶ dictionaries F, coefficients c
                                                                  │
                         dlds_release/data/      where the data are, the model state, the frame sets
                         dlds_release/methods/   the analyses of the Methods, one module per section, written once
                                                                  │
          plots/statistics/<Fig>_*.py ──▶ out/statistics/<Fig>/*.json      every number in the figures and the text
                                                                  │
          plots/figures/<Fig>_*.py    ──▶ out/figures/<Fig>/*.pdf          pieces at their printed size
```

| layer | where | what it may do |
|---|---|---|
| Fits | `features/`, `julia/` | build the model inputs from the public data; fit the dictionaries; infer the coefficients |
| Data | `dlds_release/data/` | locate the data and the published fits; build the model state; define the transitions every statistic uses |
| Methods | `dlds_release/methods/` | every computation of the Methods: read-outs, nulls, enrichment, two-animal geometry, bouts, decoding |
| Statistics | `plots/statistics/` | one script per figure (or per independent part of one); each script calls the data and methods modules and writes one json file |
| Figures | `plots/figures/`, drawing helpers in `dlds_release/plotting/` | read the json files and draw; no statistic is computed here |

These rules keep the layers apart:

- Imports go one way: `data` imports nothing from `methods` or `plotting`, and `methods` imports `data` but never `plotting`.
- A statistics script imports `dlds_release.data` and `dlds_release.methods` only. It never imports `dlds_release.plotting`.
- A figure script reads its numbers with `paths.read_statistics(fig, name)`. From `dlds_release.data` it takes only names, layout constants and the data it draws directly: the dictionary matrices (S1), the px scale (S2), and the raw keypoints over the video frames (F7d).
- A convention is written once, in the module of its Methods section. Statistics scripts call it and never re-implement it. Examples of conventions: the analysis frames, exact non-zero activation, the near frames and the circular-shift null.
- A drawing helper goes to `dlds_release/plotting/` only when two or more figures use it. Otherwise it stays in its figure script. The one exception is `plotting/labels.py`, which holds every text printed on a figure, even text that only one figure prints.

A statistics script starts with imports like these:

```python
from dlds_release.data import dyadic as dy, frames, paths
from dlds_release.methods import geometry as gm, nulls, readout
```

## Directory tree

```text
features/                 download, conversion and the FEATURE16 / FEATURE27 builders (features/README.md)
julia/                    the dLDS implementation (src/) and the driver of every fit (drivers/, julia/README.md)
dlds_release/
  data/                   paths, keypoints, features, frames, dyadic, single
  methods/                operators, readout, nulls, geometry, timecourse, syllables, decoding, refits
  plotting/               everything that draws (figure scripts only)
plots/
  statistics/             <Fig>_<topic>.py  ->  out/statistics/<Fig>/<topic>.json
  figures/                <Fig>_<topic>.py  ->  out/figures/<Fig>/*.pdf
  audit_figures.py        checks every written piece against the drawing rules
figures/fig01..fig04/     main-figure scripts of the August release, redrawn into plots/ one figure at a time
tests/                    test_conventions.py (synthetic data), test_regression.py (every statistic against tests/reference/)
derived/                  small published artifacts that ship in git (the dyadic dictionary F_30, single-mouse fit, QC table)
scripts/                  environment and optional-input checks
docs/                     this page, CODE_REFERENCE, FIGURE_INDEX, DATA_AVAILABILITY
reproduce.sh              entry point for every stage (bash reproduce.sh help)
run_figures.sh            the figure targets used by reproduce.sh figures
```

The section names in the two tables below are the headings of the Methods in the paper; a name in parentheses describes a module that serves several sections. The model itself and every fit are in `julia/`.

## Data: `dlds_release/data/`

| module | Methods section | holds |
|---|---|---|
| `paths` | (data access) | the five roots (repository, data, raw data, results, outputs); the published fit directories; `require()` with a download hint for missing inputs; `write_statistics` / `read_statistics` / `statistics_path` for the json files between the statistics and figure layers |
| `keypoints` | Dataset and preprocessing | confidence QC and smoothing of the CalMS21 keypoints |
| `features` | Egocentric interaction feature encoding | the state layout (SELF 14, DIST 11, DIRC 2; `INPUT` = SELF ∪ DIST), block names, normalisation and its px-per-unit factors |
| `frames` | Analysis Frames; Active frames and phases | the alignment t → t + 1, the transition table, exact non-zero activation, phase size limits |
| `dyadic` | Dataset and preprocessing (the dyadic data) | the CalMS21 sessions, the dictionary F_30 and the 14 re-fits, coefficients, labels, presence; `transitions()` is the table every dyadic statistic uses; `near()` (c_4 = 0); the read-out block of each operator (`READOUT_KIND`, `readout_block`, `GEOMETRY_ROWS`); intruder position and bearing; px scales (`median_px`, `self_px`) |
| `single` | Dataset and preprocessing (the single-mouse data) | the open-field sessions, the single-mouse dictionary, coefficients, `transitions()` |

`paths`, `keypoints`, `features` and `frames` import no other module of the package; `dyadic` and `single` build on `paths`, `features` and `frames`.

## Methods: `dlds_release/methods/`

| module | Methods section | holds |
|---|---|---|
| `operators` | Reading the operators block by block; Geometry tests | block-pair profile, read blocks, EVD / SVD of a block, the output axis of a row, the scalar inputs z and s, output share, level form, rigid rotation |
| `readout` | Pose read-out and its test (V1) | the predicted against the measured pose change of a phase, and its circular-shift test |
| `nulls` | Null methodology and significance reporting; Behavior enrichment of an operator phase | per-session circular shifts, shifted sums, p values and z scores, permutation p; `enrichment` (E_b) and `label_enrichment` (E_b with its null) |
| `geometry` | (angles; the two animals' configuration and kinematics) | angle helpers (`angle_deg`, `wrap`, `resultant`, ...); each animal's frame from the keypoints; relative heading groups; body-centre kinematics (chase / flee speeds) |
| `timecourse` | (behavior bouts, c_9 pulses, f_15⁺ events; Fig 7) | bouts, the proximity gate around a bout, c_9 pulses, f_15⁺ events, averages with s.e.m. |
| `syllables` | keypoint-MoSeq baseline | the dyadic syllable on each transition, its mean angular velocity, syllable enrichment |
| `decoding` | Behavior enrichment of an operator phase (decoding paragraph) | eligible sessions, leave-one-session-out AUC, bootstrap s.d., the greedy-minimum ladder |
| `refits` | Decomposed linear dynamical system (re-fitted dictionaries) | the operator functions looked for in each re-fitted dictionary |

`nulls` and `timecourse` import no other module of the package. `geometry` builds on `data.dyadic` and `data.keypoints`, `operators` on `data.features` and `geometry`, and `readout` on `data.frames`, `nulls`, `geometry` and `operators`. `syllables`, `decoding` and `refits` build on `data.dyadic` and the methods above them.

## Statistics: `plots/statistics/`

Each script states, in its docstring, which panels and which lines of the text it supports and on which frames it computes them. It writes one json file through `paths.write_statistics`. Every json file has an accepted copy in `tests/reference/`.

| script | writes `out/statistics/…` | panels |
|---|---|---|
| `S1_operator_selection.py` | `S1/operator_selection.json` | Supp. Fig. S1a–c: activation rate, block-pair profile |
| `S1_refit_f8_f15.py` | `S1/refit_f8_f15.json` | Supp. Fig. S1d: f_8 as part of f_15's unit in the re-fits |
| `S2_dictionary_robustness.py` | `S2/dictionary_robustness.json` | Supp. Fig. S2: recurrence of each operator function in the re-fits |
| `S3_single_readout.py` | `S3/single_readout.json` | Supp. Fig. S3: single-mouse pose read-outs and their test |
| `S4_dyadic_readout.py` | `S4/dyadic_readout.json` | Supp. Fig. S4, Fig 4e: dyadic pose read-outs and their test |
| `S5_geometry_readout.py` | `S5/geometry_readout.json` | Supp. Fig. S5: the geometry operators through one output row each |
| `S6_negative_bends_f9_headings.py` | `S6/negative_bends_f9_headings.json` | Supp. Fig. S6: negative bend phases; f_9⁺ by relative heading |
| `F5_geometry_operators.py` | `F5/geometry_operators.json` | Fig 5a, b: z and s against the separation, the gate, the f_11 / f_10 compass |
| `F6_social_operators.py` | `F6/social_operators.json` | Fig 6: SELF and DIRC read-outs of f_9 and f_15, near-frame configurations, attack against the separation |
| `F7_bouts.py` | `F7/bouts.json` | Fig 7a, c top, e top: coefficients and gate around bouts |
| `F7_pulses_events.py` | `F7/pulses_events.json` | Fig 7b, c bottom, d: c_9 pulses, f_15⁺ events and the chase / flee speeds |
| `F7_syllables.py` | `F7/syllables.json` | Fig 7e bottom: syllables in investigation bouts (needs the keypoint-MoSeq results) |
| `F7_decoding.py` | `F7/decoding.json` | Fig 7f: decoding ladders and syllable baselines (needs the keypoint-MoSeq results; slow, cached) |

Two comment lines at the top of a script control how it is run:

- `# requires: <artifact>` marks a script that needs an input that is not distributed. `bash reproduce.sh statistics` skips such a script, with a message, when the input is missing.
- `# regression: slow` keeps a script out of the default regression test. Set `SOCIAL_DLDS_SLOW_TESTS=1` to include it.

## Figures: `plots/figures/` and `dlds_release/plotting/`

A figure script draws the panels of one figure as separate PDF pieces at their printed width (at most 130.7 mm, text at least 6.5 pt), plus a `<Fig>_preview.pdf` that shows how the pieces fit together. The pieces are placed at 100 % in the final figure.

| script | reads | writes `out/figures/…` |
|---|---|---|
| `S1_operator_selection.py` | `S1/*.json` | `S1/S1a, S1b, S1c_left, S1c_right` |
| `S2_dictionary_robustness.py` | `S2/dictionary_robustness.json` | `S2/S2a, S2b` |
| `S3_single_readout.py` | `S3/single_readout.json` | `S3/S3a, S3b` |
| `S4_dyadic_readout.py` | `S4/dyadic_readout.json` | `S4/S4a, S4b, S4c` |
| `S5_geometry_readout.py` | `S5/geometry_readout.json` | `S5/S5ab, S5c, S5d` |
| `S6_negative_bends_f9_headings.py` | `S6/negative_bends_f9_headings.json` | `S6/S6ab, S6c` |
| `F5_geometry_operators.py` | `F5/geometry_operators.json` | `F5/F5a, F5b` |
| `F6_social_operators.py` | `F6/social_operators.json` | `F6/F6a, F6b, F6c, F6ab_key` |
| `F7_temporal_dynamics.py` | `F7/*.json` | `F7/F7a, F7b_top, F7b_bottom, F7c_top, F7c_bottom, F7e, F7f` |
| `F7_video_frames.py` | `F7/pulses_events.json`, CalMS21 videos | `F7/F7d, F7e_photos`, `F7/candidates/` |

| `plotting/` module | holds |
|---|---|
| `style` | printed sizes, type sizes, family and operator colours, `save()` with the size and type checks |
| `labels` | every text printed on a figure (operator names, phases, vectors, statistics, p values) |
| `panels` | primitives placed in mm: letters, headings, axes, operator matrices, read-out cells, two-animal cells, histograms, eigenplane clouds, previews |
| `skeleton` | resident and intruder skeletons, arrow fields |
| `readout_pieces` | the pieces shared by the pose read-out figures (Supp. Figs S3, S4) |
| `lds_topchain`, `empirical_wireframe`, `kpms_clip_video_frames` | diagrams and video clip frames of Figs 1–3 (August release; used by `figures/fig01–03` until those figures are redrawn) |

`plots/audit_figures.py` checks every written piece: its printed size, the smallest type size, the panel letters, bold text and text colour.

## Running and checking

```bash
bash reproduce.sh statistics     # every plots/statistics script -> out/statistics/
bash reproduce.sh figures        # every figure target -> out/figures/
bash reproduce.sh audit          # drawing rules on every piece
bash reproduce.sh test           # convention tests, then every statistic against tests/reference/
```

- `tests/test_conventions.py` checks the conventions on synthetic data and runs in seconds: normalisation, the transition alignment, p values and shifted sums, enrichment, the operator read-outs, angles, bouts, pulses, events and the decoding ladder.
- `tests/test_regression.py` reruns every statistics script into a temporary output root and compares each json file with `tests/reference/`. Numbers must match to a relative tolerance of 1e-9; everything else must match exactly.

## Changing a figure

1. Put any new convention or computation in the Methods module of its section, and add a test to `tests/test_conventions.py` when it can be checked on synthetic data.
2. Compute the numbers in `plots/statistics/<Fig>_<topic>.py` and write them with `paths.write_statistics`.
3. Draw from the json in `plots/figures/<Fig>_<topic>.py`. Take every printed text from `plotting/labels.py`.
4. Run `bash reproduce.sh audit` and `bash reproduce.sh test`. When a change of method is intended, copy the new json files into `tests/reference/<Fig>/`.

## Not yet in this structure

Figs 1–4 are still drawn by the August scripts in `figures/fig01–fig04` (see `run_figures.sh`). Each of them will be replaced by a statistics script and a figure script under `plots/`, following the layout above.
