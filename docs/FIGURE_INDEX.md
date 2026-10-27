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
| Figure 1 | `fig01` | Panels a and c–f | Manual; panel b is a schematic |
| Figure 2 | `fig02` | Panel a and the panel-b components | Manual |
| Figure 3 | `fig03 assemble` | Panels a–d | Scripted in `figures/fig03/compose.tex` |
| Figure 4 | `fig04` | Panels b and d | Manual; panel a is a representative source-frame montage and panel c is a schematic |
| Figure 5 | `fig05` | Panels a–f (new form, below) | Manual |
| Figure 6 | – | Panels a–f (new form, below) | Manual |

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
| Fig 5 the four dyadic operators (main) | `plots/statistics/F5_geometry_operators.py`, `F5_social_operators.py` | `plots/figures/F5_operators.py` | F5a, F5b, F5cd, F5cd_key, F5ef |
| Fig 6 temporal dynamics (main) | `plots/statistics/F6_bouts.py`, `F6_pulses_events.py`; with the keypoint-MoSeq results `F6_syllables.py`, `F6_decoding.py` (slow) | `plots/figures/F6_temporal_dynamics.py`, `F6_video_frames.py` (needs the CalMS21 videos) | F6a, F6b_top, F6b_bottom, F6c_top, F6c_bottom, F6d, F6e, F6e_photos, F6f |

```bash
bash reproduce.sh statistics      # every statistics script
bash reproduce.sh figures supp    # every supplementary figure
bash reproduce.sh audit           # drawing rules on every piece
```

Figures 5 and 6 are in the new form (the August `figures/fig05/` and `figures/fig06/` scripts are removed); fig01..fig04 above are still the August
scripts and are being rewritten in the same statistics / figure form, one figure at a time.
