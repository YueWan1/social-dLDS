#!/usr/bin/env python3
"""Run release scripts one after another, each in its own process, and print how each ended:
ran, skipped (an optional input or package is absent), missing (an input is not there yet) or failed (traceback above).

    python3 scripts/run.py SCRIPT [SCRIPT ...]
"""

import os
import runpy
import subprocess
import sys
import time
import traceback
from pathlib import Path

from dlds_release.data import paths

RAN, FAILED, MISSING, SKIPPED = 0, 1, 3, 4
ENDED = {RAN: "ran", SKIPPED: "skipped", MISSING: "missing an input", FAILED: "failed"}
MOSEQ = {"kpms/figures/syllable_dictionary.py"}  # imports keypoint-MoSeq: run by $MOSEQ_PYTHON, on the CPU


def set_aside(script, started):
    # a failed analysis must not leave an earlier result behind for the conclusions and the figures (the ones it wrote stay)
    p = Path(script)
    if p.parent.name != "analyses" or p.stem == "conclusions":
        return
    for result in (paths.OUT / "analyses").glob(f"*/{p.stem}.json"):
        if result.stat().st_mtime < started:
            result.replace(result.with_name(result.name + ".stale"))
            print(f"    renamed the earlier {result} to {result.name}.stale", file=sys.stderr)


def one(script):
    started = time.time()
    sys.argv = [script]
    sys.path.insert(0, str(Path(script).resolve().parent))
    try:
        runpy.run_path(script, run_name="__main__")
    except paths.Skip as e:
        print(f"--- SKIP {script}: {e}")
        return SKIPPED
    except ModuleNotFoundError as e:
        if e.name != "keypoint_moseq":
            raise
        print(f"--- SKIP {script}: needs keypoint-MoSeq (pip install -e '.[moseq]')")
        return SKIPPED
    except paths.MissingInput as e:
        print(f"--- MISSING INPUT ({script}): {e}", file=sys.stderr)
        set_aside(script, started)
        return MISSING
    except SystemExit as e:
        if e.code in (0, None):
            return RAN
        set_aside(script, started)
        return FAILED
    except Exception:
        traceback.print_exc()
        set_aside(script, started)
        return FAILED
    return RAN


def main(scripts):
    if scripts[:1] == ["--one"]:
        return one(scripts[1])
    ended = {}
    for script in scripts:
        print(f"--> {script}", flush=True)
        python, env = sys.executable, dict(os.environ)
        if script in MOSEQ:
            python = os.environ.get("MOSEQ_PYTHON", python)
            env.setdefault("JAX_PLATFORMS", "cpu")
            env["JAX_SKIP_CUDA_CONSTRAINTS_CHECK"] = "1"
        ended[script] = ENDED.get(subprocess.call([python, __file__, "--one", script], env=env), "failed")
    counts = ", ".join(f"{sum(e == v for e in ended.values())} {v}" for v in ENDED.values())
    print(f"\n===== {counts} =====")
    for v in ("missing an input", "failed", "skipped"):
        if names := [s for s, e in ended.items() if e == v]:
            print(f"{v}: {' '.join(names)}")
    return 1 if {"missing an input", "failed"} & set(ended.values()) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
