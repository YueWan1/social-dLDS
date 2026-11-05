# Julia dLDS

The dLDS model (`src/`, Sai Koukuntla's https://github.com/saikoukunt/dLDS) and the drivers of the fits (`drivers/`, `loso/`):

| Driver | What it does |
| --- | --- |
| `loso/fit_loso.jl` | the leave-one-session-out fits behind F_30 (`bash fit.sh loso`; see [loso/README.md](loso/README.md)) |
| `loso/consensus.jl` | F_30 from the folds: each operator's sign aligned to the first fold, then the mean (`bash fit.sh consensus`) |
| `fit_joint_sessions.jl` | one dictionary fitted jointly to several sessions, then their coefficients (`bash fit.sh joint`) |
| `infer_coefficients.jl` | the coefficients of every session for a fixed dictionary (how the published coefficients were made from F_30) |
| `profiles.jl` | the hyperparameters (`demo`, `dyadic`, `single`) and the code the drivers share: loading and normalising the inputs, fitting, inference, naming |

The published dictionary F_30 is the sign-aligned mean of 30 leave-one-session-out fits (Methods; `loso/`); it ships in
`../derived/dyadic/F_universal.npy` with its fit record `F_universal_params.txt`.  Checks against the published files:
`infer_coefficients.jl` with F_30 gives the same active frames as the published coefficients and values within 7e-9 (the solver
tolerance is 1e-8); `fit_joint_sessions.jl --profile dyadic --seed 0` on the 69 sessions reproduces the September global fit bit for
bit (237 s with 12 workers) and agrees with F_30 at cos 0.997.

## Set up Julia

The release uses Julia 1.12.1.

```bash
julia --project=julia -e 'using Pkg; Pkg.instantiate()'
```

The drivers were checked with Julia 1.12.1 (the global fit and the inference above).

## Profiles

| Profile | M | L1 | Smooth | Iterations | Snippets |
| --- | ---: | ---: | ---: | ---: | ---: |
| `demo` | 10 | 0.30 | 0.10 | 150 | 150 |
| `dyadic` | 15 | 0.40 | 0.15 | 300 | 350 |
| `single` | 15 | 0.65 | 0.30 | 300 | 300 |

`dyadic` and `single` are the paper's settings (Table 1; `bash fit.sh single` fits the single-mouse dictionary jointly to the
five open-field sessions that pass the QC); `demo` is a fast check of the install, e.g.
`julia --project=julia julia/drivers/fit_joint_sessions.jl --inputs A.npy,B.npy --output DIR --profile demo`. The analyses and
figures use the published dictionaries and their coefficients (`derived/dyadic/`, `derived/single/`).

## Implementation

The paper uses the no-observation path: the feature vector is the model state,
`fit_no_obs_model` learns the operator dictionary, and
`infer_no_obs_state` estimates the coefficients. Features are normalized per
session by dimension-wise standard deviation and then by the 99th percentile
of the absolute values, matching the paper pipeline.

The model code in `src/` is Sai Koukuntla's dLDS (https://github.com/saikoukunt/dLDS); the header of each file says what this
version does differently. This directory is licensed under GNU GPL v3 or later (`julia/LICENSE`).
