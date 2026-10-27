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
    "$PYTHON" -c "from dlds_release.paths import $1; print($1)"
}

export SOCIAL_DLDS_ROOT="${SOCIAL_DLDS_ROOT:-$(resolve_path ROOT)}"
export SOCIAL_DLDS_RAW_ROOT="${SOCIAL_DLDS_RAW_ROOT:-$(resolve_path RAW_ROOT)}"
export SOCIAL_DLDS_RESULTS_ROOT="${SOCIAL_DLDS_RESULTS_ROOT:-$(resolve_path RESULTS_ROOT)}"
export SOCIAL_DLDS_OUT="${SOCIAL_DLDS_OUT:-$(resolve_path OUT)}"

configure_matplotlib() {
    export MPLCONFIGDIR="${MPLCONFIGDIR:-${TMPDIR:-/tmp}/social-dlds-matplotlib}"
    mkdir -p "$MPLCONFIGDIR"
}

run_optional() {
    local artifact="$1"
    shift
    local output
    local status
    if output="$("$PYTHON" scripts/check_optional_input.py "$artifact" 2>&1)"; then
        "$PYTHON" "$@"
    else
        status=$?
        if [ "$status" -eq 1 ]; then
            echo "--- SKIP $1 (optional artifact '$artifact' is not distributed; see docs/DATA_AVAILABILITY.md)"
        else
            echo "invalid optional-artifact guard for $1" >&2
            [ -z "$output" ] || printf '  %s\n' "$output" >&2
            return "$status"
        fi
    fi
}

usage() {
    cat <<'EOF'
social-dLDS reproduction workflow

Usage: bash reproduce.sh <target> [target options]

  paths              print the four resolved paths
  check              validate dependencies and deposited artifacts
  convert-calms21    convert the public CalMS21 JSON to per-session arrays
  features-single    build the published 16-D single-mouse features
  features-dyadic    build the published 27-D dyadic features
  features           run both feature builders
  fit-one            fit one feature file and write Fs.npy + cs.npy (teaching example)
  fit-joint          fit one dictionary jointly to several sessions (the single-mouse dictionary)
  fit-loso           leave-one-session-out folds of the dyadic dictionary
  consensus          build F_30 from LOSO folds 001-030
  infer              infer the coefficients of every session for a fixed dictionary
  statistics         recompute the statistics behind the figures (plots/statistics, then analysis/)
  figures [targets]  redraw panels; targets are fig01..fig06, supp, assemble
  audit              check the drawing rules on every written piece (plots/audit_figures.py)
  test               convention tests (synthetic, seconds) and the regression of every statistic (needs the data)

Environment overrides: PYTHON, JULIA, SOCIAL_DLDS_ROOT,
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
    features-single)
        "$PYTHON" features/build_feature16_single_mouse.py "$@"
        ;;
    features-dyadic)
        "$PYTHON" features/build_feature27_dyadic.py "$@"
        ;;
    features)
        [ $# -eq 0 ] || {
            echo "'features' uses the published defaults and takes no options; run a specific feature target to customize it." >&2
            exit 2
        }
        "$PYTHON" features/build_feature16_single_mouse.py
        "$PYTHON" features/build_feature27_dyadic.py
        ;;
    fit-one)
        "$JULIA" --project=julia julia/drivers/fit_one_session.jl "$@"
        ;;
    fit-joint)
        "$JULIA" --project=julia julia/drivers/fit_joint_sessions.jl "$@"
        ;;
    fit-loso)
        "$JULIA" --project=julia julia/drivers/fit_loso.jl "$@"
        ;;
    consensus)
        "$JULIA" --project=julia julia/drivers/consensus.jl "$@"
        ;;
    infer)
        "$JULIA" --project=julia julia/drivers/infer_coefficients.jl "$@"
        ;;
    statistics|analysis)
        configure_matplotlib
        [ $# -eq 0 ] || {
            echo "'statistics' takes no options; run an individual script to customize it." >&2
            exit 2
        }
        # a script that needs an artifact which is not distributed says so in a '# requires: <artifact>' line and is skipped without it
        for script in plots/statistics/*.py; do
            echo "--> $script"
            requires="$(sed -n 's/^# requires: *//p' "$script" | head -n 1)"
            if [ -n "$requires" ]; then
                run_optional "$requires" "$script"
            else
                "$PYTHON" "$script"
            fi
        done
        "$PYTHON" analysis/loso_stability.py
        ;;
    audit)
        "$PYTHON" plots/audit_figures.py "$@"
        ;;
    test)
        "$PYTHON" tests/test_conventions.py
        "$PYTHON" tests/test_regression.py
        ;;
    figures)
        configure_matplotlib
        bash run_figures.sh "$@"
        ;;
    *)
        echo "unknown target: $target" >&2
        usage >&2
        exit 2
        ;;
esac
