# Julia dLDS

This directory contains the dLDS implementation (`src/`) and the drivers that produced every fit of the paper (`drivers/`):

| Driver | What it does | Paper result |
| --- | --- | --- |
| `fit_one_session.jl` | one session, one seed (teaching example) | none |
| `fit_joint_sessions.jl` | one dictionary fitted jointly to several sessions, then their coefficients | the single-mouse dictionary (`--profile single`, the five QC-pass sessions in the order of `derived/single_mouse/params.txt`) |
| `fit_loso.jl` | leave-one-session-out folds of the dyadic data | folds 001-030 behind F_30 (folds 031-070 were added later with the same settings) |
| `consensus.jl` | sign-align the folds to the first, then average | F_30 (`derived/dyadic/F_universal.npy`) |
| `infer_coefficients.jl` | coefficients of every session for a fixed dictionary | the 69 dyadic coefficient files |
| `profiles.jl` | hyperparameters (`demo`, `single`, `dyadic`) and the shared fitting, inference and naming code | |

Checks of 2026-10-27 against the published files: `consensus.jl` on folds 001-030 reproduces F_30 to 1.1e-16 (one unit in the last
place; the released file was written by an earlier run); `infer_coefficients.jl` with F_30 gives the same active frames as the
published coefficients and values within 7e-9 (the solver tolerance is 1e-8); `fit_joint_sessions.jl --profile single --seed 0`
reproduces the single-mouse dictionary to 1.4e-15 and its coefficients to 7e-15.  A LOSO fold (68 sessions) takes hours and was
checked on a small demo run only.

The one-session example fits one FEATURE16 or FEATURE27 session with one random seed and writes:

```text
Fs.npy       operator dictionary, shape (M, D, D)
cs.npy       per-frame coefficients, shape (M, T - 1)
params.txt   input path, seed and hyperparameters
```

## Set up Julia

The release uses Julia 1.12.1.

```bash
julia --project=julia -e 'using Pkg; Pkg.instantiate()'
```

The full Julia workflow was run and validated with Julia 1.12.1, including a
small fit and inference run through the public driver.

## Fit one session

First create either FEATURE16 or FEATURE27 data with the scripts under
`features/`. Then pass one `.npy` file and a new output directory:

```bash
julia --project=julia julia/drivers/fit_one_session.jl \
  --input /path/to/FEATURE27_mouse001.npy \
  --output /path/to/run_seed0 \
  --seed 0 \
  --profile demo
```

The default `demo` profile uses 10 operators, 150 iterations and 150 snippets.
Two additional profiles apply the paper hyperparameters to the same
one-session driver:

| Profile | M | L1 | Smooth | Iterations | Snippets |
| --- | ---: | ---: | ---: | ---: | ---: |
| `demo` | 10 | 0.30 | 0.10 | 150 | 150 |
| `single` | 15 | 0.65 | 0.30 | 300 | 300 |
| `dyadic` | 15 | 0.40 | 0.15 | 300 | 350 |

The profiles select hyperparameters; the drivers above select the protocol. The
published single-mouse dictionary was fitted jointly across five sessions
(`fit_joint_sessions.jl`); the published dyadic dictionary was formed from 30
LOSO fits (`fit_loso.jl`, then `consensus.jl`) and its coefficients inferred with
it (`infer_coefficients.jl`). Their exact
fit records are
[`../derived/single_mouse/params.txt`](../derived/single_mouse/params.txt) and
[`../derived/dyadic/F_universal_params.txt`](../derived/dyadic/F_universal_params.txt).
Use the companion paper `Fs` and `cs` files for analysis and figure
reproduction.

## Implementation

The paper uses the no-observation path: the feature vector is the model state,
`fit_no_obs_model` learns the operator dictionary, and
`infer_no_obs_state` estimates the coefficients. Features are normalized per
session by dimension-wise standard deviation and then by the 99th percentile
of the absolute values, matching the paper pipeline.

This directory is licensed under GNU GPL v3 or later. It derives from Sai
Koukuntla's dLDS implementation; provenance and modifications are recorded in
the source headers and `julia/LICENSE`.
