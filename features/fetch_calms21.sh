#!/usr/bin/env bash
# CalMS21 Task 1 from CaltechDATA (doi 10.22002/D1.1991, CC-BY-4.0; cite Sun et al., NeurIPS 2021 Datasets and Benchmarks):
# the 457 MB keypoint and annotation archive, of which only calms21_task1_train.json is unpacked, and with --videos the 26 GB
# videos (only the video frames of Fig 7d, e need them).  Files are listed through the CaltechDATA API, which also gives their MD5.
#   bash features/fetch_calms21.sh [--videos] [--dry-run] [--dest DIR] [--only FILE]
# bash reproduce.sh data runs this when the JSON is not there yet, then converts it.

set -euo pipefail

RECORD=s0vdx-0k302
API="https://data.caltech.edu/api/records/${RECORD}"

CORE_FILES="task1_classic_classification.zip readme.md calms21_convert_to_npy.py"
VIDEO_FILES="task1_videos_mp4.zip"

# Resolve the destination with the same path configuration as the Python code.

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

raw_root() {
  PYTHONPATH="$REPO" python3 -c 'from dlds_release.data.paths import RAW_ROOT; print(RAW_ROOT)'
}

DRY_RUN=0
WITH_VIDEOS=0
DEST=""
ONLY=""
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY_RUN=1 ;;
    --videos) WITH_VIDEOS=1 ;;
    --only) ONLY="${2:?--only needs a file name}"; shift ;;
    --dest) DEST="${2:?--dest needs a directory}"; shift ;;
    -h|--help) sed -n '2,45p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
  shift
done

command -v python3 >/dev/null || { echo "missing required tool: python3" >&2; exit 1; }
[ -n "$DEST" ] || DEST="$(raw_root)/calms21"

for tool in curl unzip; do
  command -v "$tool" >/dev/null || { echo "missing required tool: $tool" >&2; exit 1; }
done

md5_of() {
  if command -v md5sum >/dev/null; then md5sum "$1" | cut -d' ' -f1
  else md5 -q "$1"; fi
}

WANTED="$CORE_FILES"
[ "$WITH_VIDEOS" = 1 ] && WANTED="$WANTED $VIDEO_FILES"
[ -n "$ONLY" ] && WANTED="$ONLY"

echo "record      : ${API}"
echo "destination : ${DEST}"

manifest="$(curl -fsSL --retry 3 -H 'Accept: application/json' "$API" | python3 -c '
import json, sys
rec = json.load(sys.stdin)
rights = rec["metadata"].get("rights") or [{}]
print("#license", rights[0].get("id", "unknown"), sep="\t")
for key, entry in sorted(rec["files"]["entries"].items()):
    print(key, entry.get("size", 0), entry.get("checksum", ""), sep="\t")
')"

echo "licence     : $(printf '%s\n' "$manifest" | awk -F'\t' '$1=="#license"{print $2}')"
echo
printf '%s\n' "$manifest" | awk -F'\t' -v want=" $WANTED " '$1!~/^#/ {
  printf "  %-36s %13d  %s\n", $1, $2, (index(want, " " $1 " ") ? "TAKE" : "skip")
}'
echo

[ "$DRY_RUN" = 1 ] || mkdir -p "$DEST"

for key in $WANTED; do
  line="$(printf '%s\n' "$manifest" | awk -F'\t' -v k="$key" '$1==k')"
  [ -n "$line" ] || { echo "'$key' is not in record $RECORD -- has the deposit changed?" >&2; exit 1; }
  size=$(printf '%s\n' "$line" | cut -f2)
  want_md5=$(printf '%s\n' "$line" | cut -f3); want_md5="${want_md5#md5:}"
  url="${API}/files/${key}/content"
  out="$DEST/$key"

  if [ "$DRY_RUN" = 1 ]; then
    echo "DRY RUN. would download $url"
    echo "   -> $out   ($size bytes, md5 $want_md5)"
    continue
  fi

  echo ">> $key ($size bytes)"
  if [ -f "$out" ] && [ "$(md5_of "$out")" = "$want_md5" ]; then
    echo "   already here, md5 ok"
  else
    curl -fL --retry 3 --retry-delay 5 -C - -o "$out" "$url"
    got_md5="$(md5_of "$out")"
    if [ "$got_md5" != "$want_md5" ]; then
      echo "MD5 mismatch for $out (expected $want_md5, got $got_md5)" >&2
      exit 1
    fi
    echo "   md5 ok: $got_md5"
  fi
  case "$key" in
    task1_classic_classification.zip) unzip -q -o "$out" '*/calms21_task1_train.json' -d "$DEST" ;;
    *.zip) unzip -q -o "$out" -d "$DEST" ;;
  esac
done

if [ "$DRY_RUN" = 1 ]; then
  echo
  echo "then: unzip the archives into $DEST/ and run features/calms21_to_npy.py"
  exit 0
fi

train_json="$(find "$DEST" -name 'calms21_task1_train.json' -print -quit)"
echo
echo "extracted to $DEST"
echo "  task1 train json : ${train_json:-MISSING}"
if [ "$WITH_VIDEOS" = 1 ]; then
  n_mp4=$(find "$DEST" -name 'mouse*_task1_annotator1.mp4' | wc -l)
  echo "  videos           : $n_mp4 (expected 70)"
fi
