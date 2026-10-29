#!/usr/bin/env python3
"""Return success when an optional input is available.  The one optional input is the CalMS21 videos (a separate download from
the CalMS21 record); only the video-frame figure needs them."""

from __future__ import annotations

import sys

from dlds_release.data.paths import RAW_ROOT

KNOWN_ARTIFACTS = {"calms21_videos"}


def available(name: str) -> bool:
    if name not in KNOWN_ARTIFACTS:
        choices = ", ".join(sorted(KNOWN_ARTIFACTS))
        raise ValueError(f"unknown optional artifact {name!r}; choose one of: {choices}")
    return any((RAW_ROOT / "calms21" / "task1_videos_mp4" / "train").glob("mouse*_task1_annotator1.mp4"))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: check_optional_input.py ARTIFACT")
    try:
        present = available(sys.argv[1])
    except ValueError as exc:
        print(exc, file=sys.stderr)
        raise SystemExit(2)
    raise SystemExit(0 if present else 1)
