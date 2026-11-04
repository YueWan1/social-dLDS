#!/usr/bin/env bash
# Fit the models from scratch: dLDS in Julia (julia/), keypoint-MoSeq in Python (kpms/fit.py). Needs FEATURE27 (bash reproduce.sh data).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
PYTHON="${PYTHON:-python3}"
JULIA="${JULIA:-julia}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

path() { "$PYTHON" -c "from dlds_release.data import paths; print(paths.$1)"; }

usage() {
    cat <<'EOF'
Usage: bash fit.sh <target> [options]      (once: julia --project=julia -e 'using Pkg; Pkg.instantiate()')

  loso       the leave-one-session-out fits behind F_30: --output DIR [--folds 1-30] (4-6 min per fold)
  consensus  F_30 from the folds, each operator sign-aligned to the first fold: --loso-dir DIR --output DIR [--folds 1-30]
  infer      the coefficients of every session for a fixed dictionary (julia/drivers/infer_coefficients.jl options)
  refits     the coefficients of the 14 re-fitted dictionaries in derived/dyadic/refits/ (about 4 min)
  joint      one dictionary fitted jointly to the sessions given (julia/drivers/fit_joint_sessions.jl options)
  kpms       keypoint-MoSeq with the paper's settings (about 2.5 h; pip install -e '.[moseq]'; --demo checks the install)
EOF
}

target="${1:-help}"
[ $# -eq 0 ] || shift
case "$target" in
    loso) "$JULIA" --project=julia julia/loso/fit_loso.jl --input-dir "$(path 'feature27_dir()')" "$@" ;;
    consensus) "$JULIA" --project=julia julia/loso/consensus.jl "$@" ;;
    infer) "$JULIA" --project=julia julia/drivers/infer_coefficients.jl "$@" ;;
    joint) "$JULIA" --project=julia julia/drivers/fit_joint_sessions.jl "$@" ;;
    refits)
        "$PYTHON" -c 'from dlds_release.data import dyadic as d
for kind, seed, rel in d.REFITS: print(d.refit_dictionary(kind, seed), d.refit_output(rel))' |
        while read -r dictionary output; do
            "$JULIA" --project=julia julia/drivers/infer_coefficients.jl --dictionary "$dictionary" --output "$output" \
                --input-dir "$(path 'feature27_dir()')" --profile dyadic "$@"
        done
        ;;
    kpms) JAX_PLATFORMS="${JAX_PLATFORMS:-cpu}" JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1 "${MOSEQ_PYTHON:-$PYTHON}" kpms/fit.py "$@" ;;
    help|-h|--help) usage ;;
    *) echo "unknown target: $target" >&2; usage >&2; exit 2 ;;
esac
