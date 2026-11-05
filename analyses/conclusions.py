"""The claims of every analysis in one table (conclusions.md); an analysis without its json (not run or failed) is named first."""

from pathlib import Path

from dlds_release.data import paths

ANALYSES = sorted(p.stem for p in Path(__file__).resolve().parent.glob("*.py") if p.stem != "conclusions")


def main():
    rows, missing = [], []
    for name in ANALYSES:
        if (paths.OUT / "analyses" / f"{name}.json").exists():
            rows += paths.read_result(name).get("claims", [])
        else:
            missing.append(name)
    lines = ["| id | claim | value | test |", "|---|---|---|---|"] + [f"| {c['id']} | {c['claim']} | {c['value']} | {c['test']} |" for c in rows]
    if missing:
        note = "Not included, no out/analyses/<topic>.json (run analyses/<topic>.py): " + ", ".join(missing)
        lines = [note, ""] + lines
    (paths.out_dir("analyses") / "conclusions.md").write_text("\n".join(lines) + "\n")
    for c in rows:
        print(f"{c['id']}\n    {c['claim']}\n    {c['value']}\n    test: {c['test']}")
    print(f"{len(rows)} claims -> {paths.out_dir('analyses') / 'conclusions.md'}" + (f"; {note}" if missing else ""))


if __name__ == "__main__":
    main()
