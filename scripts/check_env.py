#!/usr/bin/env python3
"""Check the packages, the four roots and the inputs (bash reproduce.sh check)."""

import importlib
import shutil
import sys

import numpy as np

from social_dlds.data import calms21, dyadic, open_field, paths

ok = True
print("python", sys.version.split()[0], sys.executable)
for mod in ("numpy", "scipy", "matplotlib", "sklearn", "h5py", "cv2"):
    try:
        print(f"  OK      {mod} {getattr(importlib.import_module(mod), '__version__', '')}")
    except ImportError as e:
        ok = False
        print(f"  MISSING {mod} ({e})")
print("  " + (f"OK      julia {shutil.which('julia')}" if shutil.which("julia") else "absent  julia (optional: bash fit.sh)"))

print("\nroots")
for name in ("REPO", "ROOT", "RAW_ROOT", "RESULTS_ROOT", "OUT"):
    print(f"  {name:13s} {getattr(paths, name)}")

print("\ndata")
for name, find in (("CalMS21 arrays", lambda: paths.require(calms21.RAW_DIR / "mouse001_annotations.npy")),
                   ("open-field tracking", lambda: open_field.files()[0]),
                   ("features, CalMS21", lambda: paths.need("features_calms21")), ("features, open field", lambda: paths.need("features_open_field")),
                   ("coefficients, dyadic", lambda: paths.need("dyadic_cs")), ("coefficients, single", lambda: paths.need("single_cs")),
                   ("keypoint-MoSeq fit", lambda: paths.need("moseq_dyadic"))):
    try:
        print(f"  OK      {name:22s} {find()}")
    except (paths.MissingInput, IndexError) as e:
        print(f"  absent  {name:22s} {str(e).splitlines()[-1].strip() if str(e) else 'bash reproduce.sh data'}")

print(f"  optional re-fit coefficients: {len(dyadic.complete_refit_dirs())}/{len(dyadic.REFITS)} sets available "
      "(bash reproduce.sh refits)")
shape = np.load(paths.DERIVED / "dyadic" / "F_universal.npy").shape
ok = ok and shape == (15, 27, 27) and (paths.DERIVED / "dyadic" / "absent_segments.tsv").exists() \
    and np.load(paths.DERIVED / "single" / "F.npy").shape == (15, 16, 16)
print(f"\nderived/: F_30 {shape}, absent_segments.tsv, the single-mouse F")
print("check:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
