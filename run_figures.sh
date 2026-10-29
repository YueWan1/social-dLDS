#!/usr/bin/env bash
#
# Redraw the figures of the release: each script in plots/figures/ writes one folder, out/figures/<name>/, with one pdf per panel.
#
#   bash run_figures.sh                                        # every figure
#   bash run_figures.sh geometry_operators social_operators    # some, by name
#   bash run_figures.sh syllable_dictionary                    # the 28 keypoint-MoSeq syllables of Fig 4b (needs keypoint-MoSeq)
#
# The figures draw from out/analyses/*.json ('bash reproduce.sh analyses' first).  A figure whose input is missing is reported as
# such and the others still run.  Nothing is written back into the data root.

set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

PYTHON="${PYTHON:-python3}"
# Interpreter that has the optional `moseq` extra: Fig 4b imports keypoint-MoSeq;
# the other keypoint-MoSeq parts (Fig 7e, f) only read results.h5.
MOSEQ_PYTHON="${MOSEQ_PYTHON:-$PYTHON}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${TMPDIR:-/tmp}/social-dlds-matplotlib}"
mkdir -p "$MPLCONFIGDIR"

OUT_ROOT="$("$PYTHON" -c 'from dlds_release.data.paths import OUT; print(OUT)')" || exit 1

# Every panel script runs through scripts/run.py, which records how it ended (ran / skipped / missing input / error) in
# $SOCIAL_DLDS_RUN_REPORT.  Called from reproduce.sh (figures, all), that report is the caller's and it prints the summary; run on
# its own, this script keeps its own report and prints the summary.
if [ -z "${SOCIAL_DLDS_RUN_REPORT:-}" ]; then
    SOCIAL_DLDS_RUN_REPORT="$(mktemp "${TMPDIR:-/tmp}/social-dlds-run.XXXXXX")"
    export SOCIAL_DLDS_RUN_REPORT
    trap 'rm -f "$SOCIAL_DLDS_RUN_REPORT"' EXIT
    OWN_REPORT=1
else
    OWN_REPORT=0
fi

run() {
    echo "--> $1"
    "$PYTHON" scripts/run.py "$@" || true
}

# a panel that needs an optional input that is not distributed (comma-separated artifacts of check_optional_input.py)
run_if_available() {
    local requirements="$1"
    shift
    echo "--> $1"
    "$PYTHON" scripts/run.py --requires "$requirements" "$@" || true
}

# a panel that imports keypoint-MoSeq: run by MOSEQ_PYTHON, on the CPU unless JAX_PLATFORMS says otherwise
run_moseq() {
    local jax_platforms="${JAX_PLATFORMS:-cpu}"
    local -a jax_env=(env "JAX_PLATFORMS=$jax_platforms")
    if [ "$jax_platforms" = cpu ]; then
        jax_env+=("JAX_SKIP_CUDA_CONSTRAINTS_CHECK=1")
    fi
    echo "--> $1"
    "${jax_env[@]}" "$MOSEQ_PYTHON" scripts/run.py --module keypoint_moseq "$@" || true
}

# one figure by name; video_frames needs the CalMS21 videos, syllable_dictionary the keypoint-MoSeq package
draw() {
    case "$1" in
        syllable_dictionary) run_moseq kpms/figures/syllable_dictionary.py ;;
        video_frames) run_if_available calms21_videos plots/figures/video_frames.py ;;
        *) run "plots/figures/$1.py" ;;
    esac
}

FIGURES=()
for script in plots/figures/[a-z]*.py; do
    FIGURES+=("$(basename "$script" .py)")
done
FIGURES+=(syllable_dictionary)

TARGETS=("$@")
[ ${#TARGETS[@]} -eq 0 ] && TARGETS=("${FIGURES[@]}")
for t in "${TARGETS[@]}"; do
    [[ " ${FIGURES[*]} " == *" $t "* ]] || { echo "unknown figure: $t" >&2; echo "valid: ${FIGURES[*]}" >&2; exit 2; }
done

for t in "${TARGETS[@]}"; do
    draw "$t"
done

[ "$OWN_REPORT" -eq 0 ] || "$PYTHON" scripts/run.py --summary figures
