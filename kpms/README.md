# keypoint-MoSeq comparison

The Fig 7e and 7f comparisons read the published fit (`keypoint_moseq/results.h5`).
`bash reproduce.sh data` downloads it, and `bash reproduce.sh all` runs both analyses.

| file | what it does | output |
|---|---|---|
| `syllables.py` | the fit's syllables on the transitions, their angular velocity and enrichment; the resident keypoints the fit was given | |
| `fit.py` | fits keypoint-MoSeq with the paper's settings (kappa = 3e4, 5 latent dimensions, 50 AR-HMM + 500 full iterations; about 2.5 h on a CPU) | `results_root/keypoint_moseq/` |
| `analyses/timecourse_syllables.py` | the syllable side of `analyses/timecourse.py`: investigation by the intruder's side, coverage, speeds | `out/statistics/kpms/timecourse_syllables.json` (Fig 7e) |
| `analyses/decoding_syllables.py` | the syllable references of `analyses/decoding.py` (run that first) | `out/statistics/kpms/decoding_syllables.json` (Fig 7f) |

## Fit keypoint-MoSeq from scratch

To train a new model, run these commands from the repository root.

```bash
python -m pip install -e '.[moseq]'
bash fit.sh kpms --demo                         # two sessions, a few iterations: checks that keypoint-MoSeq runs
bash fit.sh kpms --output DIR                   # the full fit (it does not overwrite the published one)
```

A refit is a new Gibbs chain: its syllables are numbered differently and do not match the published fit frame for frame, so the
numbers of the paper come from the published `results.h5`.
