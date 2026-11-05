#!/usr/bin/env python3
"""Split the CalMS21 task 1 training JSON into per-session arrays (results_root/calms21_raw/mouseNNN_<field>.npy)."""

from __future__ import annotations

import argparse
from pathlib import Path

from dlds_release.data import calms21, paths


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", type=Path, help="calms21_task1_train.json (default: found under <raw_data_root>/calms21)")
    parser.add_argument("--out-dir", type=Path, help="Default: <results_root>/calms21_raw")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    out_dir = args.out_dir or calms21.RAW_DIR
    if not args.overwrite and len(list(out_dir.glob("mouse*_*.npy"))) == 70 * len(calms21.FIELDS):
        print(f"CalMS21 arrays already in {out_dir}")
        return 0
    json_path = args.json or next(iter(sorted((paths.RAW_ROOT / "calms21").rglob("calms21_task1_train.json"))), None)
    if json_path is None or not json_path.exists():
        raise SystemExit("calms21_task1_train.json not found under <raw_data_root>/calms21; run 'bash reproduce.sh data' or pass --json.")
    print(f"Reading {json_path} (1.2 GB; about 5 s and 2.5 GB of memory)", flush=True)
    frames = calms21.convert(json_path, out_dir, overwrite=args.overwrite)
    print(f"{len(frames)} sessions, {sum(frames.values()):,} frames -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
