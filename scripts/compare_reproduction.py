#!/usr/bin/env python3
"""Compare the results of bash reproduce.sh all (out/analyses/, out/statistics/kpms/) with the published ones in reproduction/
(numbers to a relative 1e-9)."""

import json
import math
import sys
from pathlib import Path

from dlds_release.data import paths

REPRODUCTION = paths.REPO / "reproduction"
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


def main() -> int:
    counts = {"same": 0, "different": 0, "not produced": 0}
    print(f"\ncompared with the published results ({REPRODUCTION.relative_to(paths.REPO)}/):")
    for ref in sorted(REPRODUCTION.rglob("*.json")):
        rel = ref.relative_to(REPRODUCTION)
        new = paths.OUT / (rel if rel.parts[0] == "analyses" else Path("statistics") / rel)
        if not new.exists():
            state = "not produced"
        else:
            diffs = compare(json.loads(ref.read_text()), json.loads(new.read_text()))
            state = "different" if diffs else "same"
        counts[state] += 1
        print(f"  {state:13s} {rel}" + (f"  e.g. {diffs[0]}" if state == "different" else ""))
    print("===== " + ", ".join(f"{n} {k}" for k, n in counts.items()) + " =====")
    return 1 if counts["different"] else 0


if __name__ == "__main__":
    sys.exit(main())
