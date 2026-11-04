"""Every analysis and its keypoint-MoSeq side rerun from the data and compared with tests/reference/ (numbers to 1e-9).
When a change of method is intended, rerun the script and copy its json into tests/reference/.  Scripts marked
'# regression: slow' run only with SOCIAL_DLDS_SLOW_TESTS=1."""

import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
REFERENCE = REPO / "tests" / "reference"
RTOL = 1e-9


def compare(a, b, path=""):
    """differences between two json values, as (path, a, b)"""
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return [(path, sorted(set(a) - set(b)), sorted(set(b) - set(a)))]
        return [d for k in a for d in compare(a[k], b[k], f"{path}.{k}")]
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [(path, len(a), len(b))]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in compare(x, y, f"{path}[{i}]")]
    if isinstance(a, float) or isinstance(b, float):
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) and (
                math.isclose(a, b, rel_tol=RTOL, abs_tol=1e-12) or (math.isnan(a) and math.isnan(b))):
            return []
        return [(path, a, b)]
    return [] if a == b else [(path, a, b)]


def run_all():
    results = {}
    with tempfile.TemporaryDirectory() as out:
        env = dict(os.environ) | {"SOCIAL_DLDS_OUT": out, "PYTHONPATH": str(REPO)}
        analyses = sorted((REPO / "analyses").glob("*.py"), key=lambda p: (p.stem == "conclusions", p.stem))  # conclusions reads the others
        for script in analyses + sorted((REPO / "kpms" / "analyses").glob("*.py")):
            if "# regression: slow" in script.read_text() and os.environ.get("SOCIAL_DLDS_SLOW_TESTS") != "1":
                results[script.name] = ("skipped", ["slow; set SOCIAL_DLDS_SLOW_TESTS=1 to include it"])
                continue
            p = subprocess.run([sys.executable, str(REPO / "scripts" / "run.py"), "--one", str(script.relative_to(REPO))], env=env, cwd=REPO,
                               capture_output=True, text=True)
            status = {0: "ran", 3: "missing", 4: "skipped"}.get(p.returncode, "failed")
            results[script.name] = (status, [] if status == "ran" else (p.stdout + p.stderr).strip().splitlines()[-1:] or [""])
        diffs = {}
        for ref in sorted(REFERENCE.rglob("*.json")):
            rel = ref.relative_to(REFERENCE)
            new = Path(out) / rel if rel.parts[0] == "analyses" else Path(out) / "statistics" / rel
            if new.exists():
                diffs[str(ref.relative_to(REFERENCE))] = compare(json.loads(ref.read_text()), json.loads(new.read_text()))
    return results, diffs


def test_statistics_reproduce_reference():
    results, diffs = run_all()
    failed = {k: v for k, v in results.items() if v[0] == "failed"}
    assert not failed, failed
    bad = {k: d[:5] for k, d in diffs.items() if d}
    assert not bad, bad


if __name__ == "__main__":
    results, diffs = run_all()
    for name, (status, msg) in results.items():
        print(f"{status:<8} {name} {msg[0] if msg else ''}")
    for name, d in diffs.items():
        print(f"{'same' if not d else f'{len(d)} differences':<16} {name} {d[:3] if d else ''}")
    sys.exit(1 if any(v[0] == "failed" for v in results.values()) or any(diffs.values()) else 0)
