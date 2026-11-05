from pathlib import Path
from dlds_release.data import paths

ANALYSES = sorted(p.stem for p in Path(__file__).resolve().parent.glob("*.py") if p.stem != "conclusions")
DATASETS = ("dyadic", "single")


def main():
    rows, found_analyses = [], set()
    for dataset in DATASETS:
        for analysis in ANALYSES:
            if (paths.OUT / "analyses" / dataset / f"{analysis}.json").exists():
                found_analyses.add(analysis)
                rows += [dict(claim, dataset=dataset) for claim in paths.read_result(f"{dataset}/{analysis}").get("claims", [])]
    lines = ["| dataset | id | claim | value | test |", "|---|---|---|---|---|"] + [
        f"| {claim['dataset']} | {claim['id']} | {claim['claim']} | {claim['value']} | {claim['test']} |" for claim in rows]
    missing = [analysis for analysis in ANALYSES if analysis not in found_analyses]
    note = "Not included, no out/analyses/<dataset>/<topic>.json (run analyses/<topic>.py): " + ", ".join(missing) if missing else ""
    if missing:
        lines = [note, ""] + lines
    (paths.out_dir("analyses") / "conclusions.md").write_text("\n".join(lines) + "\n")
    for claim in rows:
        print(f"{claim['dataset']} {claim['id']}\n    {claim['claim']}\n    {claim['value']}\n    test: {claim['test']}")
    print(f"{len(rows)} claims -> {paths.out_dir('analyses') / 'conclusions.md'}" + (f"; {note}" if missing else ""))


if __name__ == "__main__":
    main()
