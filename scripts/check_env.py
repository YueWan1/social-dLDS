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
for name, find in (("CalMS21 arrays", lambda: paths.require(calms21.raw_dir() / "mouse001_annotations.npy", "calms21_raw")),
                   ("FEATURE27", paths.feature27_dir), ("dLDS coefficients", paths.dyadic_cs_dir),
                   ("re-fit coefficients", lambda: dyadic.refit_dir(dyadic.REFITS[0][2])),
                   ("keypoint-MoSeq fit", paths.moseq_results)):
    try:
        print(f"  OK      {name:20s} {find()}")
    except paths.MissingInput as e:
        print(f"  absent  {name:20s} {str(e).splitlines()[-1].strip()}")

shape = np.load(paths.dyadic_dictionary()).shape
refits = sum(dyadic.refit_dictionary(k, s).exists() for k, s, _ in dyadic.REFITS)
ok = ok and shape == (15, 27, 27) and refits == len(dyadic.REFITS) and (paths.DERIVED / "dyadic" / "absent_segments.tsv").exists()
print(f"\nderived/: F_30 {shape}, {refits} of {len(dyadic.REFITS)} re-fitted dictionaries, absent_segments.tsv")
print("check:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
