#!/usr/bin/env python3
"""The fits that bash reproduce.sh data puts into results_root: the coefficients of both datasets from derived/, the keypoint-MoSeq
fit and the re-fit coefficients from the GitHub release (each checked against its SHA-256; a missing one is reported, not fatal)."""

import hashlib
import os
import sys
import tarfile
import urllib.request
from pathlib import Path

from dlds_release.data import paths

RELEASE = os.environ.get("SOCIAL_DLDS_RELEASE_URL", "https://github.com/YueWan1/social-dLDS/releases/download/v0.2.0")
# archive: (SHA-256, a file it puts into results_root, what needs it)
ARCHIVES = {
    "coefficients_F30.tar.xz": ("099201a870c7dcf8b21e9c965020d955c619ff590f9545cdfb80f91795ecbb78",
                                "fits/calms21/coefficients/cs_mouse070.npy", "every dyadic analysis"),
    "coefficients.tar.xz": ("4e8a72e5db3572a245e09f30944f061b3d4987c26952ded7042f3cf191adce41",
                            "fits/open_field/coefficients/cs_22_04_26_cage4_1_1.npy", "every single-mouse analysis"),
    "keypoint_moseq_fit.tar.xz": ("16c4fcb20b5582f6be4cde001393a8f667fec11207bc2ec19a62f3762abf4454",
                                  paths.INPUTS["moseq_dyadic"], "the keypoint-MoSeq comparison (kpms/, Fig 4b, Fig 7e, f)"),
    "refit_coefficients.tar.xz": ("76cc59017533468afdc536d841f7f426f6bbb0d00edcd8304d1921a1a14befd6",
                                  "fits/calms21/refits/snippets_seed15/cs_mouse070.npy", "the 14 re-fits (Supp. Table S7, Fig S1c)"),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(name: str) -> Path:
    for shipped in (paths.DERIVED / "dyadic" / name, paths.DERIVED / "single" / name):
        if shipped.exists():
            return shipped
    path = paths.RAW_ROOT / "release" / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"  downloading {RELEASE}/{name}", flush=True)
        urllib.request.urlretrieve(f"{RELEASE}/{name}", path.with_suffix(".part"))
        path.with_suffix(".part").rename(path)
    return path


def main() -> int:
    missing = []
    for name, (digest, marker, needed_by) in ARCHIVES.items():
        if (paths.RESULTS_ROOT / marker).exists():
            print(f"  present  {name}")
            continue
        try:
            path = fetch(name)
            if sha256(path) != digest:
                raise ValueError(f"SHA-256 of {path} is not {digest}; delete it and run again")
            with tarfile.open(path, "r:xz") as tar:
                tar.extractall(paths.RESULTS_ROOT, **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
            print(f"  unpacked {name} -> {paths.RESULTS_ROOT}")
        except Exception as e:  # a download that fails leaves the other inputs usable
            missing.append(name)
            print(f"  absent   {name}: {e}\n           needed by {needed_by}; download it from {RELEASE}/{name} into "
                  f"{paths.RAW_ROOT / 'release'} and run again")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
