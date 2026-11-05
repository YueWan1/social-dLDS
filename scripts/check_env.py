#!/usr/bin/env python3
"""Check the packages, the four roots and the inputs (bash reproduce.sh check)."""

import importlib
import importlib.util
import shutil
import sys

import numpy as np

from dlds_release.data import calms21, dyadic, paths

ok = True
print("python", sys.version.split()[0], sys.executable)
for mod in ("numpy", "scipy", "matplotlib", "sklearn", "h5py", "cv2"):
    try:
        print(f"  OK      {mod} {getattr(importlib.import_module(mod), '__version__', '')}")
    except ImportError as e:
        ok = False
        print(f"  MISSING {mod} ({e})")
kpms = importlib.util.find_spec("keypoint_moseq") is not None  # not imported: that would start JAX
print("  " + ("OK      keypoint_moseq" if kpms else "absent  keypoint_moseq (optional: Fig 4b, bash fit.sh kpms; pip install -e '.[moseq]')"))
print("  " + (f"OK      julia {shutil.which('julia')}" if shutil.which("julia") else "absent  julia (optional: bash fit.sh)"))

print("\nroots")
for name in ("REPO", "ROOT", "RAW_ROOT", "RESULTS_ROOT", "OUT"):
    print(f"  {name:13s} {getattr(paths, name)}")

print("\ndata")
for name, find in (("CalMS21 arrays", lambda: paths.require(calms21.RAW_DIR / "mouse001_annotations.npy")),
                   ("FEATURE27", lambda: paths.need("feature27")), ("dLDS coefficients", lambda: paths.need("dyadic_cs")),
                   ("re-fit coefficients", lambda: paths.require(dyadic.refit(*dyadic.REFITS[0])[1], "refits")),
                   ("keypoint-MoSeq fit", lambda: paths.need("moseq_dyadic"))):
    try:
        print(f"  OK      {name:20s} {find()}")
    except paths.MissingInput as e:
        print(f"  absent  {name:20s} {str(e).splitlines()[-1].strip()}")

shape = np.load(paths.DICTIONARY).shape
refits = sum(dyadic.refit(*r)[0].exists() for r in dyadic.REFITS)
ok = ok and shape == (15, 27, 27) and refits == len(dyadic.REFITS) and (paths.DERIVED / "dyadic" / "absent_segments.tsv").exists()
print(f"\nderived/: F_30 {shape}, {refits} of {len(dyadic.REFITS)} re-fitted dictionaries, absent_segments.tsv")
print("check:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
