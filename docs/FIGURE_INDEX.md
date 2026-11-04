# Figure index

Each script in `plots/figures/` reads the json of the analyses (`out/analyses/<topic>.json`) and writes one folder,
`out/figures/<name>/`, with one pdf per panel. The figures reproduce the curves, points and numbers of the paper's panels in a
plain matplotlib layout; the printed layout (panel sizes, letters, the arrangement of each composite) was done separately and is
not part of the release. The rules for the text on the figures are in [FIGURE_TEXT.md](FIGURE_TEXT.md).

```bash
bash reproduce.sh analyses                                  # every analysis first
bash reproduce.sh figures                                   # every figure
bash reproduce.sh figures geometry_operators temporal_dynamics   # some, by name
```

A figure whose input is missing is reported as such and the others still run. The video frames need the CalMS21 videos and are
reported as `SKIP` without them; Fig 4b needs the `moseq` extra (see the [README](../README.md#data)). The panel letters below are
those of the preprint (bioRxiv, doi 10.64898/2026.11.03.764108). The single-mouse figures and tables (Figures 1-3, Supp. Fig. S2a,
Supp. Tables S1, S3, S4, S6) are not in this version of the release.

## Main figures

| Paper panel | Figure (`plots/figures/`) | Panel files | Reads |
| --- | --- | --- | --- |
| Fig 4b, the 28 keypoint-MoSeq syllables | `syllable_dictionary` (`kpms/figures/syllable_dictionary.py`) | `substantive_syllables` | the keypoint-MoSeq fit, the CalMS21 keypoints |
| Fig 4d, the operator overview | not regenerated; `operator_dictionary` draws the 15 operators as plain matrices | `operators` | operators |
| Fig 4e, the five phases of f_2, f_3 and f_6 | `action_prediction_skeletons` (the f_2, f_3 and f_6 cells) | `phases` | action_prediction |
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
| Fig 7e | `temporal_dynamics`, `video_frames` | `investigation_by_side` (the syllable bars when `bash reproduce.sh kpms` has run), `investigation_photos` | timecourse, kpms `timecourse_syllables` |
| Fig 7f | `temporal_dynamics` | `decoding_ladders` (the syllable references when `bash reproduce.sh kpms` has run) | decoding, kpms `decoding_syllables` |

Fig 4a (a montage of source frames) and Fig 4c (a schematic) are not data panels.

## Supplementary figures

| Paper panel | Figure (`plots/figures/`) | Panel files | Reads |
| --- | --- | --- | --- |
| S1a, b | `operator_selection` | `activation`, `block_profile` | operators |
| S1c | `operator_selection` | `dist_rows`, `f8_in_f15` | operators, robustness |
| S2b, c | `action_prediction` (writes `out/figures/action_prediction_tests/`) | `spectra`, `alignment_nulls` | action_prediction |
| S3a | `geometry_rows` | `level_form` | geometry |
| S3b | `geometry_rows` | `labels_and_separation_by_c4` | geometry |
| S4a, b | `bends_and_headings` | `f9_plus_by_heading`, `f15_plus_by_heading` | social |

## Release figures, not in the paper

| Figure | Panel files | Reads |
| --- | --- | --- |
| `operator_dictionary`: all 15 dyadic operators of F_30 | `operators` | operators |
| `action_prediction_skeletons`: both phases of the five pose operators, with the alignment and its circular-shift p | `phases` | action_prediction |
| `geometry_rows`: v_{k,s} on the mean pose and the weights on the eleven distances (the angles quoted in the text) | `v_s_on_mean_pose`, `distance_weights` | geometry |
| `bends_and_headings`: the negative bends f_2- and f_6- (the cells of Fig 4e at their own scale) | `negative_bends` | action_prediction |

## Tables and numbers in the text

| Paper item | Source |
| --- | --- |
| Supp. Table S2, sign of the scalar inputs | `analyses/geometry.py` (f_4, f_11, f_10), `analyses/social.py` (f_9, f_15) |
| Supp. Table S5, action prediction and bearing | `analyses/action_prediction.py` (\|cos\|, p), `analyses/social.py` (bearing error) |
| Supp. Table S7, recurrence in the 14 re-fits | `analyses/robustness.py` |
| Supp. Table S1a, keypoint-MoSeq kappa (dyadic rows) | not in this release: only the kappa = 3e4 fit is published |
| Every claim with its test | `out/analyses/conclusions.md` (`analyses/conclusions.py`) |
