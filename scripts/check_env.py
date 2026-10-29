#!/usr/bin/env python3
"""Check dependencies, configured paths, and tracked derived artifacts."""

import importlib
import importlib.util
import shutil
import sys
from pathlib import Path

ok = True
print("interpreter :", sys.executable)
print("python      :", sys.version.split()[0])
print()

# (module, distribution name, what breaks without it)
CORE = [
    ("numpy",        "numpy",        "everything"),
    ("scipy",        "scipy",        "statistics, signal, linalg"),
    ("matplotlib",   "matplotlib",   "every panel"),
    ("sklearn",      "scikit-learn", "the LOSO decoders (Fig 7f)"),
    ("h5py",         "h5py",         "the keypoint-MoSeq results.h5 (kpms/)"),
    ("cv2",          "opencv",       "video-frame panels"),
]
print("dependencies")
for mod, dist, why in CORE:
    try:
        m = importlib.import_module(mod)
        print("  OK      %-11s %s" % (mod, getattr(m, "__version__", "?")))
    except Exception as exc:
        ok = False
        print("  MISSING %-11s install %-13s (%s) [%s]" % (mod, dist, why, type(exc).__name__))

# Optional: three panels import the package. Other MoSeq-dependent panels read
# results.h5 directly and are covered by the artifact probes below.
if importlib.util.find_spec("keypoint_moseq") is not None:
    print("  present keypoint_moseq  (not imported; avoids initializing JAX)")
else:
    print("  absent  keypoint_moseq  -> Fig 4b skips, fit-kpms cannot run; pip install -e '.[moseq]'")
print()

print("package modules")
for mod in ("dlds_release.data.paths", "dlds_release.data.calms21", "dlds_release.data.keypoints", "dlds_release.data.features", "dlds_release.data.dyadic",
            "dlds_release.data.frames", "dlds_release.methods.operators", "dlds_release.methods.action_prediction",
            "dlds_release.methods.nulls", "dlds_release.methods.angles", "dlds_release.methods.configuration", "dlds_release.methods.timecourse", "kpms.syllables",
            "dlds_release.methods.decoding", "dlds_release.methods.refits", "dlds_release.plotting", "dlds_release.plotting.style",
            "dlds_release.plotting.labels", "dlds_release.plotting.panels", "dlds_release.plotting.skeleton"):
    try:
        importlib.import_module(mod)
        print("  OK      %s" % mod)
    except Exception as exc:
        print("  FAILED  %s  (%s: %s)" % (mod, type(exc).__name__, exc))
        ok = False
print()

from dlds_release.data import paths
print("roots")
print("  REPO :", paths.REPO)
print("  ROOT :", paths.ROOT, "" if paths.ROOT.exists() else " <- DOES NOT EXIST (see paths.yml)")
print("  RAW  :", paths.RAW_ROOT)
print("  RESULTS:", paths.RESULTS_ROOT)
print("  OUT  :", paths.OUT)
print()

print("data root contents")
from dlds_release.data import calms21, dyadic
PROBES = [("CalMS21 arrays", lambda: paths.require(calms21.raw_dir() / "mouse001_annotations.npy", "calms21_raw").parent),
          ("dyadic coefficients", paths.dyadic_cs_dir),
          ("re-fit coefficients", lambda: dyadic.refit_dir(dyadic.REFITS[0][2])),
          ("FEATURE27", paths.feature27_dir),
          ("keypoint-MoSeq fit", paths.moseq_results)]
for name, fn in PROBES:
    try:
        print("  OK      %-20s %s" % (name, fn()))
    except FileNotFoundError as exc:
        hint = [l.strip() for l in str(exc).splitlines() if "next step:" in l]
        print("  absent  %-20s %s" % (name, hint[0] if hint else "not downloaded"))
print()

print("derived/ artifacts (these ship in git and must load)")
import numpy as np
for name, getter, want in (("dyadic F_universal.npy", paths.dyadic_dictionary, (15, 27, 27)),):
    try:
        arr = np.load(getter())
        good = tuple(arr.shape) == want
        ok = ok and good
        print("  %s %-24s shape %s%s" % ("OK     " if good else "WRONG  ", name, arr.shape,
                                         "" if good else "  expected %s" % (want,)))
    except Exception as exc:
        ok = False
        print("  FAILED  %-24s %s" % (name, exc))
refits = [dyadic.refit_dictionary(k, s) for k, s, _ in dyadic.REFITS]
missing = [p.name for p in refits if not p.exists()]
ok = ok and not missing
print("  %s %-24s %d of %d%s" % ("OK     " if not missing else "MISSING", "re-fit dictionaries", len(refits) - len(missing), len(refits),
                                 "" if not missing else "  " + ", ".join(missing)))
for rel in ("dyadic/absent_segments.tsv",):
    p = paths.DERIVED / rel
    if p.exists():
        print("  OK      %-24s %d lines" % (Path(rel).name, len(p.read_text().splitlines())))
    else:
        ok = False
        print("  MISSING %-24s %s" % (Path(rel).name, p))
print()

print("external tools")
for tool, why in (("julia", "bash reproduce.sh fit-global"),):
    where = shutil.which(tool)
    print("  %s %-11s %s" % ("OK     " if where else "absent ", tool, where or "(" + why + ")"))
print()

print("check-env:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
