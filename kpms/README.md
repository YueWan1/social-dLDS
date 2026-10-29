# keypoint-MoSeq comparison

The keypoint-MoSeq side of the dyadic analysis. It reads the published keypoint-MoSeq fit (`keypoint_moseq/results.h5` in the
companion archive, see the Data section of the [README](../README.md#data)); nothing in `dlds_release/`, `analyses/` or `plots/`
imports this folder.

| file | what it does | output |
|---|---|---|
| `syllables.py` | the fit's syllables on the transitions, their angular velocity and enrichment; the resident keypoints the fit was given | |
| `fit.py` | fits keypoint-MoSeq with the paper's settings (kappa = 3e4, 5 latent dimensions, 50 AR-HMM + 500 full iterations; about 2.5 h on a CPU) | `results_root/keypoint_moseq/` |
| `analyses/timecourse_syllables.py` | the syllable side of `analyses/timecourse.py`: investigation by the intruder's side, coverage, speeds | `out/statistics/kpms/timecourse_syllables.json` (Fig 7e) |
| `analyses/decoding_syllables.py` | the syllable references of `analyses/decoding.py` (run that first) | `out/statistics/kpms/decoding_syllables.json` (Fig 7f) |
| `figures/syllable_dictionary.py` | the 28 substantive syllables | `out/figures/syllable_dictionary/` (Fig 4b) |

```bash
bash reproduce.sh kpms                          # kpms/analyses
bash reproduce.sh figures syllable_dictionary   # Fig 4b (pip install -e '.[moseq]')
bash reproduce.sh fit-kpms --demo               # two sessions, a few iterations: checks that keypoint-MoSeq runs
bash reproduce.sh fit-kpms --output DIR         # the full fit (it does not overwrite the published one)
```

A refit is a new Gibbs chain: its syllables are numbered differently and do not match the published fit frame for frame, so the
numbers of the paper come from the published `results.h5`.
