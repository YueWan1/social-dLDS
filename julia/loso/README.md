# Leave-one-session-out fits

The published dictionary F_30 is the sign-aligned mean of the leave-one-session-out dictionaries of folds 001-030 (Methods,
"Dictionary fitting"). `fit_loso.jl` fits the folds (fold k holds out session k; 4-6 min per fold with 12 workers) and
`consensus.jl` aligns the sign of every operator to the first fold and averages:

```bash
bash fit.sh loso --output LOSO_ROOT [--folds 1-30]               # julia/loso/fit_loso.jl, on the CalMS21 features
bash fit.sh consensus --loso-dir LOSO_ROOT --output DIR          # julia/loso/consensus.jl, folds 1-30 by default
```

Checks against the published files: a refit of fold 001 matches the published fold to 4e-15, and `consensus.jl` on the published
folds 001-030 reproduces `derived/dyadic/F_universal.npy` to 1.1e-16.
