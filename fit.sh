#!/usr/bin/env bash
# Fit the models from scratch: dLDS in Julia (julia/), keypoint-MoSeq in Python (kpms/fit.py). Needs the features (bash reproduce.sh data).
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
  single     the single-mouse dictionary: joint, profile single, on the five sessions that pass the QC: --output DIR
  kpms       keypoint-MoSeq with the paper's settings (about 2.5 h; pip install -e '.[moseq]'; --demo checks the install)
EOF
}

target="${1:-help}"
[ $# -eq 0 ] || shift
case "$target" in
    loso) "$JULIA" --project=julia julia/loso/fit_loso.jl --input-dir "$(path 'need("features_calms21")')" "$@" ;;
    consensus) "$JULIA" --project=julia julia/loso/consensus.jl "$@" ;;
    infer) "$JULIA" --project=julia julia/drivers/infer_coefficients.jl "$@" ;;
    joint) "$JULIA" --project=julia julia/drivers/fit_joint_sessions.jl "$@" ;;
    single)
        inputs=$("$PYTHON" -c 'import csv; from dlds_release.data import paths
d = paths.need("features_open_field"); print(",".join(str(d / (r["session"] + ".npy")) for r in csv.DictReader(open(d / "sessions.csv")) if r["passed"] == "True"))')
        "$JULIA" --project=julia julia/drivers/fit_joint_sessions.jl --inputs "$inputs" --profile single "$@"
        ;;
    refits)
        "$PYTHON" -c 'from dlds_release.data import dyadic as d
for r in d.REFITS: print(*d.refit(*r))' |
        while read -r dictionary output; do
            "$JULIA" --project=julia julia/drivers/infer_coefficients.jl --dictionary "$dictionary" --output "$output" \
                --input-dir "$(path 'need("features_calms21")')" --profile dyadic "$@"
        done
        ;;
    kpms) JAX_PLATFORMS="${JAX_PLATFORMS:-cpu}" JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1 "${MOSEQ_PYTHON:-$PYTHON}" kpms/fit.py "$@" ;;
    help|-h|--help) usage ;;
    *) echo "unknown target: $target" >&2; usage >&2; exit 2 ;;
esac
