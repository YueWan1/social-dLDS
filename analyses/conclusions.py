"""The claims of every analysis of both datasets in one table (conclusions.md); an analysis without any json (not run or failed) is
named first."""

from pathlib import Path

from dlds_release.data import paths

ANALYSES = sorted(p.stem for p in Path(__file__).resolve().parent.glob("*.py") if p.stem != "conclusions")
DATASETS = ("dyadic", "single")


def main():
    rows, found = [], set()
    for ds in DATASETS:
        for name in ANALYSES:
            if (paths.OUT / "analyses" / ds / f"{name}.json").exists():
                found.add(name)
                rows += [dict(c, dataset=ds) for c in paths.read_result(f"{ds}/{name}").get("claims", [])]
    lines = ["| dataset | id | claim | value | test |", "|---|---|---|---|---|"] + [
        f"| {c['dataset']} | {c['id']} | {c['claim']} | {c['value']} | {c['test']} |" for c in rows]
    missing = [a for a in ANALYSES if a not in found]
    note = "Not included, no out/analyses/<dataset>/<topic>.json (run analyses/<topic>.py): " + ", ".join(missing) if missing else ""
    if missing:
        lines = [note, ""] + lines
    (paths.out_dir("analyses") / "conclusions.md").write_text("\n".join(lines) + "\n")
    for c in rows:
        print(f"{c['dataset']} {c['id']}\n    {c['claim']}\n    {c['value']}\n    test: {c['test']}")
    print(f"{len(rows)} claims -> {paths.out_dir('analyses') / 'conclusions.md'}" + (f"; {note}" if missing else ""))


if __name__ == "__main__":
    main()
