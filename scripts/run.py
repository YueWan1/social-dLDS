#!/usr/bin/env python3
"""Run one release script as `python3 <script> [args]` would, and record how it ended.  reproduce.sh, run_figures.sh and
tests/test_regression.py run every script through it, so a batch goes on after a script that cannot run and ends with one summary.

    PYTHONPATH=$PWD python3 scripts/run.py [--requires A,B] [--module M] SCRIPT [ARGS...]
    PYTHONPATH=$PWD python3 scripts/run.py --summary TITLE

How a script ends (exit status):
  0  ran
  4  skipped: an optional input is absent (the CalMS21 videos: the script's '# requires: <artifact>' line or --requires, checked
     by check_optional_input.py; --module, a package that is not installed).  Expected without that input
  3  missing input: a file the script reads is not there yet (paths.MissingInput: data not downloaded or converted, the published
     fit not extracted, the re-fits not inferred, an analysis it reads not run).  The message names the file and the step that
     makes it; no traceback, since nothing is wrong with the code
  1  error: anything else (a bug, a broken environment, a corrupt file); the traceback is printed
An analysis (analyses/<topic>.py) that does not run leaves no result behind: an earlier out/analyses/<topic>.json is renamed
<topic>.json.stale, so that nothing downstream (the table of conclusions, the figures) reads it as if it were current.

Every run appends one tab-separated line (status, script, detail) to the report file $SOCIAL_DLDS_RUN_REPORT; --summary prints the
report grouped by status and exits 1 after a missing input or an error.
"""

from __future__ import annotations

import importlib.util
import os
import runpy
import sys
import traceback
from pathlib import Path

import check_optional_input

from dlds_release.data import paths

RAN, ERROR, MISSING, SKIPPED = 0, 1, 3, 4


def report(status, script, detail=""):
    if rep := os.environ.get("SOCIAL_DLDS_RUN_REPORT"):
        with open(rep, "a") as f:
            f.write(f"{status}\t{script}\t{' '.join(str(detail).split())}\n")


def missing_summary(message):
    """'file -> next step' from the message of a MissingInput"""
    lines = [l.strip() for l in str(message).splitlines()]
    what = next((l.split(":", 1)[1].strip() for l in lines if l.startswith("Required input not found:")), lines[0] if lines else "")
    step = next((l.split(":", 1)[1].strip() for l in lines if l.startswith("next step:")), "")
    return f"{what} -> {step}" if step else what


def skip_reason(script, requires, module):
    """why the script is skipped (an absent optional artifact or package), or None"""
    head = Path(script).read_text().splitlines()[:30]
    listed = [l.split(":", 1)[1] for l in head if l.startswith("# requires:")]
    for artifact in [a.strip() for a in ",".join(listed + ([requires] if requires else [])).split(",") if a.strip()]:
        if not check_optional_input.available(artifact):
            return f"optional input '{artifact}' is absent; see README.md, Data"
    if module and importlib.util.find_spec(module) is None:
        return f"needs the package {module} (pip install -e '.[moseq]')"
    return None


def set_aside(script):
    """rename the earlier result of an analysis that did not run"""
    p = Path(script)
    if p.parent.name == "analyses" and p.stem != "conclusions":
        result = paths.result_path(p.stem)
        if result.exists():
            result.replace(result.with_name(result.name + ".stale"))
            print(f"    (renamed the earlier {result} to {result.name}.stale)", file=sys.stderr)
            report("stale", script, result)


def run(script, args, requires=None, module=None):
    try:
        reason = skip_reason(script, requires, module)
    except ValueError as e:  # an artifact name check_optional_input.py does not know
        print(f"    ERROR ({script}): {e}", file=sys.stderr)
        report("error", script, f"invalid '# requires:' line: {e}")
        return ERROR
    if reason:
        print(f"--- SKIP {script}: {reason}")
        report("skipped", script, reason)
        return SKIPPED
    sys.argv = [script] + list(args)
    sys.path.insert(0, str(Path(script).resolve().parent))
    try:
        runpy.run_path(script, run_name="__main__")
    except paths.MissingInput as e:
        print(f"--- MISSING INPUT ({script}): " + "\n      ".join(l.strip() for l in str(e).splitlines()), file=sys.stderr)
        report("missing", script, missing_summary(e))
        set_aside(script)
        return MISSING
    except BaseException as e:  # noqa: BLE001  (every other way a script can end is an error)
        if isinstance(e, SystemExit) and e.code in (0, None):
            report("ran", script)
            return RAN
        traceback.print_exc()
        report("error", script, f"exited with {e.code}" if isinstance(e, SystemExit) else f"{type(e).__name__}: {e}".splitlines()[0])
        set_aside(script)
        return ERROR
    report("ran", script)
    return RAN


GROUPS = (("missing", "not run, an input is missing (make it, then run the target again)"),
          ("error", "failed with an error (not expected: a bug or a broken environment; the traceback is above)"),
          ("skipped", "skipped, an optional input is absent (expected without it)"),
          ("stale", "earlier results renamed *.stale, so that nothing reads them as current"))


def summary(title):
    rep = os.environ.get("SOCIAL_DLDS_RUN_REPORT")
    rows = [l.rstrip("\n").split("\t") for l in open(rep)] if rep and os.path.exists(rep) else []
    count = {s: sum(r[0] == s for r in rows) for s in ("ran", "skipped", "missing", "error")}
    print(f"\n===== {title}: {count['ran']} ran, {count['skipped']} skipped, {count['missing']} missing an input, "
          f"{count['error']} failed =====")
    for status, heading in GROUPS:
        group = [r for r in rows if r[0] == status]
        if group:
            print(heading + ":")
            for _, script, detail in group:
                print(f"  {script}" + (f"\n      {detail}" if detail else ""))
    return 1 if count["missing"] or count["error"] else 0


def main(argv):
    if argv[:1] == ["--summary"]:
        return summary(" ".join(argv[1:]) or "run")
    requires = module = None
    while argv[:1] in (["--requires"], ["--module"]):
        if argv[0] == "--requires":
            requires = argv[1]
        else:
            module = argv[1]
        argv = argv[2:]
    if not argv:
        raise SystemExit(__doc__.split("\n\n")[1])
    return run(argv[0], argv[1:], requires, module)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
