"""The numbers cited in the Results text, read from the results of every analysis, one list per Results section
(out/analyses/conclusions.md)."""

import json

from dlds_release.data import paths

SECTIONS = {
    "single_mouse": "dLDS identifies a 3-D space of single-mouse action dynamics",
    "signed_actions": "dLDS operators define signed action features",
    "action_space": "A shared three-dimensional action space organizes syllables",
    "operator_types": "Dyadic encoding sorts operators into three types",
    "intruder_geometry": "f_4 and f_10/f_11 represent the intruder geometry",
    "social_interactions": "f_9 and f_15 represent distinct, close-contact social interactions",
    "co_activation": "Co-active dLDS operators represent rich social behaviors",
}
RESULTS = ("analyses/single/dictionary", "analyses/single/action_prediction", "analyses/dyadic/dictionary", "analyses/dyadic/social",
           "analyses/dyadic/action_prediction", "analyses/dyadic/geometry", "analyses/dyadic/timecourse", "analyses/dyadic/decoding",
           "analyses/dyadic/robustness", "statistics/kpms/timecourse_syllables", "statistics/kpms/decoding_syllables")


def main():
    entries, missing = [], []
    for result in RESULTS:
        path = paths.OUT / f"{result}.json"
        if not path.exists():
            missing.append(result)
            continue
        entries += [dict(number, result=result) for number in json.loads(path.read_text())["numbers"]]
    lines = ["# The numbers of the Results", "",
             "Each number cited in the Results text, as `bash reproduce.sh all` computes it, with the result file and the field it comes from.", ""]
    if missing:
        lines += ["Not run yet (no json): " + ", ".join(missing), ""]
    for section, title in SECTIONS.items():
        lines += [f"## {title}", ""]
        for entry in entries:
            if entry["section"] == section:
                lines += [f"- {entry['text']}  ", f"  `{entry['result']}.json` {entry['source']}"]
        lines.append("")
    (paths.out_dir("analyses") / "conclusions.md").write_text("\n".join(lines))
    print(f"{len(entries)} numbers -> {paths.out_dir('analyses') / 'conclusions.md'}" + (f"; not run yet: {', '.join(missing)}" if missing else ""))


if __name__ == "__main__":
    main()
