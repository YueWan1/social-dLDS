#!/usr/bin/env python3
"""Return success when an optional paper artifact is available."""

from __future__ import annotations

import sys

from dlds_release.data.paths import RAW_ROOT, moseq_results, preprocessed_dir


KNOWN_ARTIFACTS = {
    "moseq_single",
    "moseq_dyadic",
    "preprocessed_res_kp",
    "preprocessed_kp_clean",
    "calms21_videos",
}


def available(name: str) -> bool:
    if name not in KNOWN_ARTIFACTS:
        choices = ", ".join(sorted(KNOWN_ARTIFACTS))
        raise ValueError(f"unknown optional artifact {name!r}; choose one of: {choices}")

    try:
        if name == "moseq_single":
            return moseq_results("single").is_file()
        if name == "moseq_dyadic":
            return moseq_results("dyadic").is_file()
        if name == "calms21_videos":
            return any((RAW_ROOT / "calms21" / "task1_videos_mp4" / "train").glob("mouse*_task1_annotator1.mp4"))

        root = preprocessed_dir()
        if name == "preprocessed_res_kp":
            return any(root.glob("mouse*/res_kp.npy"))
        if name == "preprocessed_kp_clean":
            return any(root.glob("mouse*/kp_clean.npy"))
    except FileNotFoundError:
        return False

    raise ValueError(f"unknown optional input: {name}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: check_optional_input.py ARTIFACT")
    try:
        present = available(sys.argv[1])
    except ValueError as exc:
        print(exc, file=sys.stderr)
        raise SystemExit(2)
    raise SystemExit(0 if present else 1)
