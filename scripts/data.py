#!/usr/bin/env python3
"""The fits that bash reproduce.sh data puts into results_root: F_30's coefficients from derived/, the keypoint-MoSeq fit and the
re-fit coefficients from the GitHub release (each checked against its SHA-256; a missing one is reported, not fatal)."""

import hashlib
import os
import sys
import tarfile
import urllib.request
from pathlib import Path

from dlds_release.data import dyadic, paths

RELEASE = os.environ.get("SOCIAL_DLDS_RELEASE_URL", "https://github.com/YueWan1/social-dLDS/releases/download/v0.2.0")
# archive: (SHA-256, a file it puts into results_root, what needs it)
ARCHIVES = {
    "coefficients_F30.tar.xz": ("2b2b391eb53f5b89889ccab38be0f5f10a412f2939302e882b2017080c9779bb",
                                paths._REL["dyadic_cs"] + "/cs_mouse070.npy", "every analysis"),
    "keypoint_moseq_fit.tar.xz": ("0be08b17ce0345798423039a5134ba4c837639c4ba62892f8452dbe11bf1ac3c",
                                  paths._REL["moseq_dyadic"], "the keypoint-MoSeq comparison (kpms/, Fig 4b, Fig 7e, f)"),
    "refit_coefficients.tar.xz": ("c959cd45028d4f31662e61e05b692993310b845fbbddd1b828f6923e1dd11c8a",
                                  f"{dyadic.REFITS[-1][2]}/{dyadic._STAMP}/cs_mouse070.npy", "the 14 re-fits (Supp. Table S7, Fig S1c)"),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(name: str) -> Path:
    """the archive from derived/dyadic/ or, else, downloaded from the release into raw_data_root/release/"""
    shipped = paths.DERIVED / "dyadic" / name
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
