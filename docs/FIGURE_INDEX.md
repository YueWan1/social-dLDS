# Figure index

`run_figures.sh` is the executable panel list. Outputs are written under
`out/`; the table below records how they enter the paper.

Panels that require non-distributed keypoint-MoSeq results or cleaned
keypoints are reported as `SKIP` rather than failed. Their coverage is listed
in [`DATA_AVAILABILITY.md`](DATA_AVAILABILITY.md#artifact-coverage).

```bash
bash reproduce.sh statistics
bash reproduce.sh figures
```

| Paper figure | Command target | Generated material | Final layout |
| --- | --- | --- | --- |
| Figure 1 | `fig01` | Panel a and the c, d usage plots (new form, below); the rest of c–f | Manual; panel b is a schematic |
| Figure 2 | `fig02` | Panel a and the panel-b components | Manual |
| Figure 3 | `fig03 assemble` | Panels a–d | Scripted in `figures/fig03/compose.tex` |
| Figure 4 | `fig04` | Panels b and d | Manual; panel a is a representative source-frame montage and panel c is a schematic |
| Figure 5 | `fig05` | Panels a, b (new form, below) | Manual |
| Figure 6 | `fig06` | Panels a–d (new form, below) | Manual |
| Figure 7 | `fig07` | Panels a–f (new form, below) | Manual |

Manual means that the scripts regenerate the data-derived source panels placed
in the published layout; they do not reproduce panel letters or
typography-only assembly fragments.

## Supplementary figures

Each supplementary figure has one statistics script (computes, writes `out/statistics/<figure>/*.json`) and one figure script
(draws every piece at its printed size from that json, into `out/figures/<figure>/`, plus `<figure>_preview.pdf`).

| Paper figure | Statistics | Figure | Pieces |
| --- | --- | --- | --- |
| S1 operator selection | `plots/statistics/S1_operator_selection.py`, `S1_refit_f8_f15.py` | `plots/figures/S1_operator_selection.py` | S1a, S1b, S1c_left, S1c_right |
| S2 dictionary robustness | `plots/statistics/S2_dictionary_robustness.py` | `plots/figures/S2_dictionary_robustness.py` | S2a, S2b |
| S3 single-mouse read-outs | `plots/statistics/S3_single_readout.py` | `plots/figures/S3_single_readout.py` | S3a, S3b |
| S4 dyadic read-outs | `plots/statistics/S4_dyadic_readout.py` | `plots/figures/S4_dyadic_readout.py` | S4a, S4b, S4c |
| S5 geometry operators | `plots/statistics/S5_geometry_readout.py` | `plots/figures/S5_geometry_readout.py` | S5ab, S5c, S5d |
| S6 negative bends, f_9+ headings | `plots/statistics/S6_negative_bends_f9_headings.py` | `plots/figures/S6_negative_bends_f9_headings.py` | S6ab, S6c |
| Fig 1a video frames (main) | – (no statistics) | `plots/figures/F1_video_frames.py` (needs the open-field videos, `bash features/fetch_zenodo_kpms.sh`) | F1a |
| Fig 1c, d usage plots (main) | `plots/statistics/F1_operator_usage.py`; with the keypoint-MoSeq fit `F1_syllable_usage.py` | `plots/figures/F1_usage.py` | F1c_usage, F1d_usage |
| Fig 5 the geometry operators (main) | `plots/statistics/F5_geometry_operators.py` | `plots/figures/F5_geometry_operators.py` | F5a, F5b |
| Fig 6 the social operators (main) | `plots/statistics/F6_social_operators.py` | `plots/figures/F6_social_operators.py` | F6a, F6b, F6c, F6ab_key |
| Fig 7 temporal dynamics (main) | `plots/statistics/F7_bouts.py`, `F7_pulses_events.py`; with the keypoint-MoSeq results `F7_syllables.py`, `F7_decoding.py` (slow) | `plots/figures/F7_temporal_dynamics.py`, `F7_video_frames.py` (needs the CalMS21 videos) | F7a, F7b_top, F7b_bottom, F7c_top, F7c_bottom, F7d, F7e, F7e_photos, F7f |

```bash
bash reproduce.sh statistics      # every statistics script
bash reproduce.sh figures supp    # every supplementary figure
bash reproduce.sh audit           # drawing rules on every piece
```

Figures 5–7 are in the new form (the August `figures/fig05/` and `figures/fig06/` scripts are removed; the August Figure 5 was split
into Figures 5 and 6 on 2026-10-27, so the August Figure 6 is now Figure 7); fig01..fig04 above are still the August
scripts and are being rewritten in the same statistics / figure form, one figure at a time.
