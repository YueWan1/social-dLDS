# Figure index

Each script in `plots/figures/` reads the json of the analyses (`out/analyses/<dataset>/<topic>.json`, dataset `dyadic` or
`single`) and writes one folder, `out/figures/<name>/`, with one pdf per panel; a figure drawn for both datasets has one subfolder
per dataset, `out/figures/<name>/<dataset>/`. The figures reproduce the curves, points and numbers of the paper's panels in a
plain matplotlib layout; the printed layout (panel sizes, letters, the arrangement of each composite) was done separately and is
not part of the release. The rules for the text on the figures are in [FIGURE_TEXT.md](FIGURE_TEXT.md).

```bash
bash reproduce.sh all                                       # every analysis and every figure
bash reproduce.sh figures geometry_operators temporal_dynamics   # some again, by name
```

A figure whose input is missing is reported as such and the others still run. The video frames need the CalMS21 videos and are
reported as `SKIP` without them; Fig 4b needs the `moseq` extra (see the [README](../README.md#data)). The panel letters below are
those of the preprint (bioRxiv, doi 10.64898/2026.11.03.764108). For the single mouse the release has the dLDS
panels (Fig 1d, 2a, the skeletons of 2b, S2a); its keypoint-MoSeq side (Fig 1c, e, f, the syllables of Fig 2b, Fig 3) and Supp.
Tables S1, S3, S4 and S6 are not in this version.

## Main figures

| Paper panel | Figure (`plots/figures/`) | Panel files | Reads |
| --- | --- | --- | --- |
| Fig 1d, the single-mouse operators and their usage | `operator_usage`, `operator_dictionary` | `single/usage`, `single/operators` | single dictionary |
| Fig 2a, the spectra of f_14, f_2, f_6 | `action_prediction_tests` | `single/spectra` | single action_prediction |
| Fig 2b, the phases of f_14, f_2, f_6 (the skeletons; the shares and the mean angular velocity are in the json) | `action_prediction_skeletons` | `single/phases` | single action_prediction |
| Fig 4b, the 28 keypoint-MoSeq syllables | `syllable_dictionary` (`kpms/figures/syllable_dictionary.py`) | `substantive_syllables` | the keypoint-MoSeq fit, the CalMS21 keypoints |
| Fig 4d, the operator overview | not regenerated; `operator_dictionary` draws the 15 operators as plain matrices | `dyadic/operators` | dictionary |
| Fig 4e, the five phases of f_2, f_3 and f_6 | `action_prediction_skeletons` (the f_2, f_3 and f_6 cells) | `dyadic/phases` | action_prediction |
| Fig 5a | `geometry_operators` | `z_and_s_against_separation` | geometry |
| Fig 5b | `geometry_operators` | `gate_by_bearing_octant` | geometry |
| Fig 5c | `geometry_operators` | `intruder_position_f4` | geometry |
| Fig 5d | `geometry_operators` | `intruder_position_f11_f10` | geometry |
| Fig 6a, b | `social_operators` | `f9_action_and_bearing` (a); `f9_plus_near_frames`, `f9_minus_near_frames` (b) | action_prediction, social |
| Fig 6c, d | `social_operators` | the same for `f15_*` | action_prediction, social |
| Fig 6e | `social_operators` | `attack_against_distance` | social |
| Fig 7a | `temporal_dynamics` | `gate_around_mount` | timecourse |
| Fig 7b | `temporal_dynamics` | `mount_bout_example`, `c9_pulses` | timecourse |
| Fig 7c | `temporal_dynamics` | `gate_around_attack`, `chase_flee_around_f15` | timecourse |
| Fig 7d | `video_frames` | `attack_event_frames` | timecourse, the CalMS21 videos |
| Fig 7e | `temporal_dynamics`, `video_frames` | `investigation_by_side` (with the syllable bars of kpms `timecourse_syllables`), `investigation_photos` | timecourse, kpms `timecourse_syllables` |
| Fig 7f | `temporal_dynamics` | `decoding_ladders` (with the syllable references of kpms `decoding_syllables`) | decoding, kpms `decoding_syllables` |

Fig 1a, 4a (montages of source frames) and Fig 1b, 4c (schematics) are not data panels. Without a dataset in the last column,
the json is the dyadic one.

## Supplementary figures

| Paper panel | Figure (`plots/figures/`) | Panel files | Reads |
| --- | --- | --- | --- |
| S1a, b | `operator_selection` | `activation`, `block_profile` | dictionary |
| S1c | `operator_selection` | `dist_rows`, `f8_in_f15` | dictionary, robustness |
| S2a | `action_prediction_tests` | `single/alignment_nulls` | single action_prediction |
| S2b, c | `action_prediction_tests` | `dyadic/spectra`, `dyadic/alignment_nulls` | action_prediction |
| S3a | `geometry_validation` | `level_form` | geometry |
| S3b | `geometry_validation` | `labels_and_separation_by_c4` | geometry |
| S4a, b | `headings` | `f9_plus_by_heading`, `f15_plus_by_heading` | social |

## Release figures, not in the paper

| Figure | Panel files | Reads |
| --- | --- | --- |
| `operator_dictionary`: all 15 dyadic operators of F_30 | `dyadic/operators` | dictionary |
| `operator_usage`: the dyadic operators ranked by their share of the coefficient mass | `dyadic/usage` | dictionary |
| `action_prediction_skeletons`: both phases of the five dyadic pose operators, with the alignment and its circular-shift p | `dyadic/phases` | action_prediction |

## Tables and numbers in the text

| Paper item | Source |
| --- | --- |
| Table 1, the dLDS settings of both datasets | `julia/drivers/profiles.jl` (profiles `dyadic`, `single`) |
| Supp. Table S2, sign of the scalar inputs | `analyses/geometry.py` (f_4, f_11, f_10), `analyses/social.py` (f_9, f_15) |
| Supp. Table S5, action prediction and bearing | `analyses/action_prediction.py` (\|cos\|, p), `analyses/social.py` (bearing error) |
| Supp. Table S7, recurrence in the 14 re-fits | `analyses/robustness.py` |
| Supp. Table S1a, keypoint-MoSeq kappa (dyadic rows) | not in this release: only the kappa = 3e4 fit is published |
| Every number of the Results text | `out/analyses/conclusions.md` (`analyses/conclusions.py`) |
