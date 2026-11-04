#!/usr/bin/env bash
# The entry point of the release: bash reproduce.sh <target> [options]; without a target, the list of targets.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
PYTHON="${PYTHON:-python3}"
JULIA="${JULIA:-julia}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" MPLCONFIGDIR="${MPLCONFIGDIR:-${TMPDIR:-/tmp}/social-dlds-matplotlib}"

path() { "$PYTHON" -c "from dlds_release.data import paths; print(paths.$1)"; }
analyses() { ls analyses/*.py | grep -v conclusions; echo analyses/conclusions.py; }  # conclusions reads the others
FIGURES=$(cd plots/figures && ls [a-z]*.py | sed 's/\.py$//'; echo syllable_dictionary)
figure_script() { [ "$1" = syllable_dictionary ] && echo kpms/figures/syllable_dictionary.py || echo "plots/figures/$1.py"; }

usage() {
    cat <<'EOF'
Usage: bash reproduce.sh <target> [options]

  paths              the four roots (paths.yml or the SOCIAL_DLDS_* variables)
  check              dependencies, roots and data
  convert-calms21    the CalMS21 JSON -> per-session arrays
  features-dyadic    the arrays -> FEATURE27, the input of the fits
  fit-global         optional: one dictionary fitted to all 69 sessions [--seed 0] [--output DIR] (about 4 min)
  fit-loso           the leave-one-session-out fits behind F_30 --output DIR [--folds 1-30] (4-6 min per fold)
  consensus          F_30 from the folds: sign-aligned mean --loso-dir DIR --output DIR [--folds 1-30]
  fit-joint          a dictionary fitted to the sessions given (julia/drivers/fit_joint_sessions.jl options)
  infer              the coefficients of every session for a fixed dictionary (julia/drivers/infer_coefficients.jl options)
  fit-kpms           optional: keypoint-MoSeq with the paper's settings (about 2.5 h; '.[moseq]'; --demo checks the install)
  refits             the coefficients of the 14 re-fitted dictionaries (about 4 min)
  analyses           every analysis -> out/analyses/<topic>.json and out/analyses/conclusions.md
  kpms               the keypoint-MoSeq side of the analyses -> out/statistics/kpms/
  figures [names]    the figures -> out/figures/<name>/ (all by default)
  all                analyses, kpms and figures
  test               the convention tests and the regression of every analysis against tests/reference/ (about 3 min)
EOF
    echo; echo "figures: $FIGURES" | tr '\n' ' '; echo
}

target="${1:-help}"
[ $# -eq 0 ] || shift
case "$target" in
    paths) for p in ROOT RAW_ROOT RESULTS_ROOT OUT; do printf '%-13s %s\n' "$p" "$(path $p)"; done ;;
    check) "$PYTHON" scripts/check_env.py ;;
    convert-calms21) "$PYTHON" features/calms21_to_npy.py "$@" ;;
    features-dyadic) "$PYTHON" features/build_feature27_dyadic.py "$@" ;;
    fit-loso) "$JULIA" --project=julia julia/loso/fit_loso.jl --input-dir "$(path 'feature27_dir()')" "$@" ;;
    consensus) "$JULIA" --project=julia julia/loso/consensus.jl "$@" ;;
    fit-joint) "$JULIA" --project=julia julia/drivers/fit_joint_sessions.jl "$@" ;;
    infer) "$JULIA" --project=julia julia/drivers/infer_coefficients.jl "$@" ;;
    fit-global)
        seed=0 output=""
        while [ $# -gt 0 ]; do
            case "$1" in
                --seed) seed="$2"; shift 2 ;;
                --output) output="$2"; shift 2 ;;
                *) echo "fit-global takes --seed N and --output DIR" >&2; exit 2 ;;
            esac
        done
        "$JULIA" --project=julia julia/drivers/fit_joint_sessions.jl --input-dir "$(path 'feature27_dir()')" --profile dyadic \
            --seed "$seed" --output "${output:-$(path "results_path('global_fit', 'seed$seed')")}"
        ;;
    fit-kpms) JAX_PLATFORMS="${JAX_PLATFORMS:-cpu}" JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1 "${MOSEQ_PYTHON:-$PYTHON}" kpms/fit.py "$@" ;;
    refits)
        "$PYTHON" -c 'from dlds_release.data import dyadic as d
for kind, seed, rel in d.REFITS: print(d.refit_dictionary(kind, seed), d.refit_output(rel))' |
        while read -r dictionary output; do
            "$JULIA" --project=julia julia/drivers/infer_coefficients.jl --dictionary "$dictionary" --output "$output" \
                --input-dir "$(path 'feature27_dir()')" --profile dyadic "$@"
        done
        ;;
    analyses) "$PYTHON" scripts/run.py $(analyses) ;;
    kpms) "$PYTHON" scripts/run.py kpms/analyses/*.py ;;
    figures)
        names="${*:-$FIGURES}"
        for n in $names; do
            [[ " $(echo $FIGURES) " == *" $n "* ]] || { echo "unknown figure: $n (figures: $(echo $FIGURES))" >&2; exit 2; }
        done
        "$PYTHON" scripts/run.py $(for n in $names; do figure_script "$n"; done)
        ;;
    all) "$PYTHON" scripts/run.py $(analyses) kpms/analyses/*.py $(for n in $FIGURES; do figure_script "$n"; done) ;;
    test) "$PYTHON" tests/test_conventions.py && "$PYTHON" tests/test_regression.py ;;
    help|-h|--help) usage ;;
    *) echo "unknown target: $target" >&2; usage >&2; exit 2 ;;
esac
