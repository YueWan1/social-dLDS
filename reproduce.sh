#!/usr/bin/env bash
# Reproduce the claims and the figure panels from learned operators and the CalMS21/Single mouse openfield keypoints (fitting: fit.sh).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
PYTHON="${PYTHON:-python3}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" MPLCONFIGDIR="${MPLCONFIGDIR:-${TMPDIR:-/tmp}/social-dlds-matplotlib}"

analyses() { ls analyses/*.py | grep -v conclusions; ls kpms/analyses/*.py; echo analyses/conclusions.py; }  
FIGURES=$(cd plots/figures && ls [a-z]*.py | sed 's/\.py$//'; echo syllable_dictionary)
figure_script() { [ "$1" = syllable_dictionary ] && echo kpms/figures/syllable_dictionary.py || echo "plots/figures/$1.py"; }

usage() {
    cat <<'EOF'
Usage: bash reproduce.sh <target>

  data             once: CalMS21 Task 1 from CaltechDATA and the open-field recordings from Zenodo (288 MB) -> the
                   features of both datasets; their inferred coefficients , the keypoint-MoSeq fit and the re-fit coefficients
                   [--videos: also the 26 GB CalMS21 videos, for the video frames of Fig 7d, e]
  all              every analysis (out/analyses/) and every figure panel (out/figures/)
  figures NAME...  
  check            packages, paths and inputs

Fitting the model from scratch: fit.sh.
EOF
    echo; echo "figures: $FIGURES" | tr '\n' ' '; echo
}

target="${1:-help}"
[ $# -eq 0 ] || shift
case "$target" in
    data)
        raw=$("$PYTHON" -c "from dlds_release.data import open_field, paths; print(paths.RAW_ROOT, open_field.RAW)")
        if [ $# -gt 0 ] || ! find "${raw% *}/calms21" -name calms21_task1_train.json 2>/dev/null | grep -q .; then
            bash features/fetch_calms21.sh "$@"
        fi
        ls "${raw#* }"/*.h5 >/dev/null 2>&1 || bash features/fetch_open_field.sh
        "$PYTHON" features/calms21_to_npy.py
        "$PYTHON" features/build_features.py --dataset calms21
        "$PYTHON" features/build_features.py --dataset open_field
        "$PYTHON" scripts/data.py
        ;;
    all)
        status=0
        "$PYTHON" scripts/run.py $(analyses) $(for n in $FIGURES; do figure_script "$n"; done) || status=$?
        "$PYTHON" scripts/compare_reproduction.py || status=1
        exit $status
        ;;
    figures)
        [ $# -gt 0 ] || { echo "figures needs one or more names: $(echo $FIGURES)" >&2; exit 2; }
        for n in "$@"; do
            [[ " $(echo $FIGURES) " == *" $n "* ]] || { echo "unknown figure: $n (figures: $(echo $FIGURES))" >&2; exit 2; }
        done
        "$PYTHON" scripts/run.py $(for n in "$@"; do figure_script "$n"; done)
        ;;
    check) "$PYTHON" scripts/check_env.py ;;
    help|-h|--help) usage ;;
    *) echo "unknown target: $target" >&2; usage >&2; exit 2 ;;
esac
