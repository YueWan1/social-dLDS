#!/usr/bin/env python3
"""Split the CalMS21 task 1 training JSON into per-session arrays (dlds_release.data.calms21.convert).

Writes <results_root>/calms21_raw/mouseNNN_{keypoints,scores,annotations}.npy: keypoints (T, mouse, xy, keypoint) and scores
(T, mouse, keypoint) as float32, labels (T,) as int8, values unchanged.  Existing files are kept unless --overwrite is given.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from dlds_release.data import calms21


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", type=Path, help="calms21_task1_train.json (default: found under <raw_data_root>/calms21)")
    parser.add_argument("--out-dir", type=Path, help="Default: <results_root>/calms21_raw")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    json_path = args.json or calms21.find_json()
    if json_path is None or not json_path.exists():
        raise SystemExit("calms21_task1_train.json not found under <raw_data_root>/calms21; run 'bash features/fetch_calms21.sh' "
                         "or pass --json.")
    out_dir = args.out_dir or calms21.raw_dir()
    print(f"Reading {json_path} (about 1.2 GB; needs several GB of memory)", flush=True)
    frames = calms21.convert(json_path, out_dir, overwrite=args.overwrite)
    print(f"{len(frames)} sessions, {sum(frames.values()):,} frames -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
