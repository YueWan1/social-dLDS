#!/usr/bin/env python3
import argparse
import hashlib
import os
import sys
import tarfile
import urllib.request
from pathlib import Path

from social_dlds.data import dyadic, paths

RELEASE = os.environ.get("SOCIAL_DLDS_RELEASE_URL", "https://github.com/YueWan1/social-dLDS/releases/download/v0.2.0")
CORE_ARCHIVES = {
    "coefficients_F30.tar.xz": ("099201a870c7dcf8b21e9c965020d955c619ff590f9545cdfb80f91795ecbb78",
                                "fits/calms21/coefficients/cs_mouse070.npy", "every dyadic analysis"),
    "coefficients.tar.xz": ("4e8a72e5db3572a245e09f30944f061b3d4987c26952ded7042f3cf191adce41",
                            "fits/open_field/coefficients/cs_22_04_26_cage4_1_1.npy", "every single-mouse analysis"),
    "keypoint_moseq_fit.tar.xz": ("16c4fcb20b5582f6be4cde001393a8f667fec11207bc2ec19a62f3762abf4454",
                                  paths.INPUTS["moseq_dyadic"], "the keypoint-MoSeq comparisons in Fig 7e and 7f"),
}
REFIT_ARCHIVE = "refit_coefficients.tar.xz"
REFIT_SHA256 = "76cc59017533468afdc536d841f7f426f6bbb0d00edcd8304d1921a1a14befd6"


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


def unpack(name: str, digest: str, needed_by: str, keep_dirs=()) -> bool:
    try:
        path = fetch(name)
        if sha256(path) != digest:
            raise ValueError(f"SHA-256 of {path} is not {digest}; delete it and run again")
        with tarfile.open(path, "r:xz") as tar:
            # Keep any completed Julia fits when filling in the remaining refits.
            keep = {directory.relative_to(paths.RESULTS_ROOT).as_posix() for directory in keep_dirs}
            members = (m for m in tar if m.name not in keep and m.name.rpartition("/")[0] not in keep)
            tar.extractall(paths.RESULTS_ROOT, members=members,
                           **({"filter": "data"} if hasattr(tarfile, "data_filter") else {}))
        print(f"  unpacked {name} -> {paths.RESULTS_ROOT}")
        return True
    except Exception as e:
        print(f"  absent   {name}: {e}\n           needed by {needed_by}; download it from {RELEASE}/{name} into "
              f"{paths.RAW_ROOT / 'release'} and run again")
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Unpack published fits for reproduction.")
    parser.add_argument("--refits", action="store_true", help="prepare only the 14 optional re-fits")
    args = parser.parse_args()
    if args.refits:
        complete = dyadic.complete_refit_dirs()
        if len(complete) == len(dyadic.REFITS):
            print(f"  present  {REFIT_ARCHIVE}")
            return 0
        return 0 if unpack(REFIT_ARCHIVE, REFIT_SHA256, "Supp. Table S7 and Fig S1c", complete) else 1

    success = True
    for name, (digest, marker, needed_by) in CORE_ARCHIVES.items():
        if (paths.RESULTS_ROOT / marker).exists():
            print(f"  present  {name}")
        elif not unpack(name, digest, needed_by):
            success = False
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
