#!/usr/bin/env bash
# Reproduce the claims and the figure panels from learned operators and the CalMS21/Single mouse openfield keypoints (fitting: fit.sh).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
PYTHON="${PYTHON:-python3}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" MPLCONFIGDIR="${MPLCONFIGDIR:-${TMPDIR:-/tmp}/social-dlds-matplotlib}"

figures=(plots/figures/[a-z]*.py)
figure_names=("${figures[@]##*/}")
figure_names=("${figure_names[@]%.py}")

usage() {
    cat <<'EOF'
Usage: bash reproduce.sh <target>

  data             once: CalMS21 Task 1 from CaltechDATA and the open-field recordings from Zenodo (288 MB) -> the
                   features and fitted coefficients for both datasets and the keypoint-MoSeq comparison fit
                   [--videos: also the 26 GB CalMS21 videos, for the video frames of Fig 7d, e]
  all              run the core analyses and figures, including Fig S1a and S1b
  refits           after data: fetch or reuse the 14 CalMS21 re-fits, reproduce Fig S1c and add the Table S7
                   statistics to the Results summary
  figures NAME...  
  check            packages, paths and inputs

Fitting the model from scratch: fit.sh.
EOF
    echo
    echo "figures: ${figure_names[*]}"
}

target="${1:-help}"
[ $# -eq 0 ] || shift
case "$target" in
    data)
        raw=$("$PYTHON" -c "from social_dlds.data import open_field, paths; print(paths.RAW_ROOT, open_field.RAW)")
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
        core_analyses=()
        for script in analyses/*.py; do
            case "$script" in
                analyses/conclusions.py|analyses/robustness.py) continue ;;
            esac
            core_analyses+=("$script")
        done
        "$PYTHON" scripts/run.py "${core_analyses[@]}" kpms/analyses/*.py analyses/conclusions.py "${figures[@]}"
        ;;
    refits)
        "$PYTHON" scripts/data.py --refits
        "$PYTHON" scripts/run.py analyses/robustness.py
        "$PYTHON" plots/figures/operator_selection.py --refits
        "$PYTHON" analyses/conclusions.py --refits
        ;;
    figures)
        [ $# -gt 0 ] || { echo "figures needs one or more names: ${figure_names[*]}" >&2; exit 2; }
        selected=()
        for name in "$@"; do
            if [[ $name != [a-z]* || $name == */* || ! -f "plots/figures/$name.py" ]]; then
                echo "unknown figure: $name (figures: ${figure_names[*]})" >&2
                exit 2
            fi
            selected+=("plots/figures/$name.py")
        done
        "$PYTHON" scripts/run.py "${selected[@]}"
        ;;
    check) "$PYTHON" scripts/check_env.py ;;
    help|-h|--help) usage ;;
    *) echo "unknown target: $target" >&2; usage >&2; exit 2 ;;
esac
