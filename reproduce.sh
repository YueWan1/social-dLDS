#!/usr/bin/env bash
#
# Public entry point for the release workflows: build features, run one dLDS
# fit, recompute the downstream analyses, and redraw the published data panels.

set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO"

PYTHON="${PYTHON:-python3}"
JULIA="${JULIA:-julia}"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"

resolve_path() {
    "$PYTHON" -c "from dlds_release.data.paths import $1; print($1)"
}

export SOCIAL_DLDS_ROOT="${SOCIAL_DLDS_ROOT:-$(resolve_path ROOT)}"
export SOCIAL_DLDS_RAW_ROOT="${SOCIAL_DLDS_RAW_ROOT:-$(resolve_path RAW_ROOT)}"
export SOCIAL_DLDS_RESULTS_ROOT="${SOCIAL_DLDS_RESULTS_ROOT:-$(resolve_path RESULTS_ROOT)}"
export SOCIAL_DLDS_OUT="${SOCIAL_DLDS_OUT:-$(resolve_path OUT)}"

configure_matplotlib() {
    export MPLCONFIGDIR="${MPLCONFIGDIR:-${TMPDIR:-/tmp}/social-dlds-matplotlib}"
    mkdir -p "$MPLCONFIGDIR"
}

# The batch targets (analyses, kpms, figures, all, test) run every script through scripts/run.py: a script that cannot run is
# recorded and the batch goes on.  The summary at the end lists what ran, what was skipped (an optional input that is not
# distributed), what is missing (with the step that makes it) and what failed (an error, traceback above); the target exits 1
# after a missing input or an error.
batch_start() {
    SOCIAL_DLDS_RUN_REPORT="$(mktemp "${TMPDIR:-/tmp}/social-dlds-run.XXXXXX")"
    export SOCIAL_DLDS_RUN_REPORT
    trap 'rm -f "$SOCIAL_DLDS_RUN_REPORT"' EXIT
}

run_script() {
    echo "--> $1"
    "$PYTHON" scripts/run.py "$@" || true  # how it ended is in the report
}

run_analyses() {
    local script
    for script in analyses/*.py; do
        [ "$script" = analyses/conclusions.py ] || run_script "$script"
    done
    run_script analyses/conclusions.py  # the table of every analysis that ran; it names those without a result
}

run_kpms() {
    local script
    for script in kpms/analyses/*.py; do
        run_script "$script"
    done
}

usage() {
    cat <<'EOF'
social-dLDS reproduction workflow

Usage: bash reproduce.sh <target> [target options]

  paths              print the four resolved paths
  check              validate dependencies and deposited artifacts
  convert-calms21    convert the public CalMS21 JSON to per-session arrays
  features-dyadic    build the published 27-D dyadic features
  fit-global         fit one dictionary and its coefficients to all 69 sessions with the paper's settings [--seed 0] [--output DIR]
  fit-joint          fit one dictionary jointly to the sessions given (julia/drivers/fit_joint_sessions.jl options)
  infer              infer the coefficients of every session for a fixed dictionary
  fit-kpms           fit keypoint-MoSeq to the 69 sessions with the paper's settings (about 2.5 h; needs '.[moseq]')
                     [--output DIR] [--demo: two sessions, a few iterations, to check the install]
  refits             infer the coefficients of the 14 re-fitted dictionaries (Supp. Figs S1, S2; about 4 min)
  analyses           run every analysis (analyses/*.py -> out/analyses/*.json) and write the table of conclusions
  kpms               the keypoint-MoSeq side of the analyses (kpms/analyses -> out/statistics/kpms/)
  figures [names]    redraw the figures (out/figures/<name>/, one pdf per panel); names are the scripts in plots/figures/
                     and syllable_dictionary (Fig 4b, needs '.[moseq]'); all of them by default
  all                analyses, kpms and figures in one run, with one summary
  test               convention tests (synthetic, seconds) and the regression of every analysis (needs the data)

analyses, kpms, figures, all and test run every script even when one cannot run, and end with a summary: what ran, what
was skipped (an optional input that is not distributed), what is missing (and the step that makes it), what failed.

Environment overrides: PYTHON, MOSEQ_PYTHON (the interpreter with keypoint-MoSeq), JULIA, SOCIAL_DLDS_ROOT,
SOCIAL_DLDS_RAW_ROOT, SOCIAL_DLDS_RESULTS_ROOT, SOCIAL_DLDS_OUT.
EOF
}

target="${1:-help}"
[ $# -eq 0 ] || shift

case "$target" in
    help|-h|--help)
        usage
        ;;
    paths)
        printf 'data_root:    %s\n' "$SOCIAL_DLDS_ROOT"
        printf 'raw_data_root:%s\n' " $SOCIAL_DLDS_RAW_ROOT"
        printf 'results_root: %s\n' "$SOCIAL_DLDS_RESULTS_ROOT"
        printf 'out_root:     %s\n' "$SOCIAL_DLDS_OUT"
        ;;
    check)
        configure_matplotlib
        "$PYTHON" scripts/check_env.py "$@"
        ;;
    convert-calms21)
        "$PYTHON" features/calms21_to_npy.py "$@"
        ;;
    features-dyadic)
        "$PYTHON" features/build_feature27_dyadic.py "$@"
        ;;
    fit-joint)
        "$JULIA" --project=julia julia/drivers/fit_joint_sessions.jl "$@"
        ;;
    fit-global)
        seed=0
        output=""
        while [ $# -gt 0 ]; do
            case "$1" in
                --seed) seed="$2"; shift 2 ;;
                --output) output="$2"; shift 2 ;;
                *) echo "fit-global takes --seed N and --output DIR" >&2; exit 2 ;;
            esac
        done
        features_dir="$("$PYTHON" -c 'from dlds_release.data import paths; print(paths.feature27_dir())')"
        output="${output:-$("$PYTHON" -c "from dlds_release.data import paths; print(paths.results_path('global_fit', 'seed$seed'))")}"
        "$JULIA" --project=julia julia/drivers/fit_joint_sessions.jl --input-dir "$features_dir" --output "$output" \
            --profile dyadic --seed "$seed"
        ;;
    infer)
        "$JULIA" --project=julia julia/drivers/infer_coefficients.jl "$@"
        ;;
    fit-kpms)
        JAX_PLATFORMS="${JAX_PLATFORMS:-cpu}" JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1 "${MOSEQ_PYTHON:-$PYTHON}" kpms/fit.py "$@"
        ;;
    refits)
        features_dir="$("$PYTHON" -c 'from dlds_release.data import paths; print(paths.feature27_dir())')"
        "$PYTHON" -c 'from dlds_release.data import dyadic as d
for kind, seed, rel in d.REFITS: print(d.refit_dictionary(kind, seed), d.refit_output(rel))' |
        while read -r dictionary output; do
            "$JULIA" --project=julia julia/drivers/infer_coefficients.jl --dictionary "$dictionary" --output "$output" \
                --input-dir "$features_dir" --profile dyadic "$@"
        done
        ;;
    analyses)
        [ $# -eq 0 ] || {
            echo "'analyses' takes no options; run an individual script to customize it." >&2
            exit 2
        }
        batch_start
        run_analyses
        "$PYTHON" scripts/run.py --summary analyses
        ;;
    kpms)
        configure_matplotlib
        batch_start
        run_kpms
        "$PYTHON" scripts/run.py --summary kpms
        ;;
    figures)
        configure_matplotlib
        batch_start
        bash run_figures.sh "$@" || true
        "$PYTHON" scripts/run.py --summary figures
        ;;
    all)
        [ $# -eq 0 ] || {
            echo "'all' takes no options." >&2
            exit 2
        }
        configure_matplotlib
        batch_start
        echo "===== analyses ====="
        run_analyses
        echo; echo "===== kpms ====="
        run_kpms
        bash run_figures.sh || true
        "$PYTHON" scripts/run.py --summary all
        ;;
    test)
        batch_start
        run_script tests/test_conventions.py
        run_script tests/test_regression.py
        "$PYTHON" scripts/run.py --summary test
        ;;
    *)
        echo "unknown target: $target" >&2
        usage >&2
        exit 2
        ;;
esac
