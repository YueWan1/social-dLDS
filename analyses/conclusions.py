"""Write a reviewer-facing summary from the analyses in the configured output directory."""

import argparse
import json

from social_dlds.data import paths

# Paths are relative to the report, so the entire output directory can be moved.
SOURCES = {
    "Single-mouse usage": "single/dictionary.json",
    "Single-mouse phases": "single/action_prediction.json",
    "Dyadic usage": "dyadic/dictionary.json",
    "Dyadic phases": "dyadic/action_prediction.json",
    "Geometry": "dyadic/geometry.json",
    "Social behaviour": "dyadic/social.json",
    "Bout timing": "dyadic/timecourse.json",
    "Investigation syllables": "../statistics/kpms/timecourse_syllables.json",
    "dLDS decoding": "dyadic/decoding.json",
    "Syllable decoding": "../statistics/kpms/decoding_syllables.json",
    "Refit statistics": "dyadic/robustness.json",
}


def main(include_refits=False):
    directory = paths.OUT / "analyses"
    data, missing = {}, []
    for name, relative in SOURCES.items():
        if name == "Refit statistics" and not include_refits:
            continue
        path = directory / relative
        if path.is_file():
            data[name] = json.loads(path.read_text())
        elif name == "Refit statistics":
            raise SystemExit(f"Missing {path}. Run `bash reproduce.sh refits` to compute the robustness results.")
        else:
            missing.append(relative)

    sections = {}

    def finding(section, text, sources, figures):
        # In a fresh "all" run the plots are written just after this report.
        # For a partial run link only to panels already on disk.
        links = [
            f"[{label} (PDF)](../figures/{panel}.pdf)" for label, panel in figures
            if not missing or (directory.parent / "figures" / f"{panel}.pdf").is_file()
        ]
        links.extend(f"[{name} (JSON)]({SOURCES[name]})" for name in sources)
        sections.setdefault(section, []).extend([text, "", " · ".join(links), ""])

    single = "Single-mouse movement"
    if report := data.get("Single-mouse usage"):
        usage = report["results"]["activation"]["usage"]
        finding(single,
                f"Operators f₁₄, f₂ and f₆ accounted for {sum(usage[m] for m in (14, 2, 6)):.1%} of the total absolute "
                f"coefficient mass across the open-field recordings. Operator f₁₄ alone accounted for {usage[14]:.1%}.",
                ["Single-mouse usage"], [("Operator usage", "operator_usage/single/usage")])

    if report := data.get("Single-mouse phases"):
        operators = report["results"]["operators"]
        phases = operators["f_6"]["phases"]
        dominant = operators["f_14"]["eigenvalues"][0][0]
        finding(single,
                f"The dominant eigenvalue of f₁₄ was {dominant:+.2f}. Mean turning direction changed with the sign "
                f"of the f₆ coefficient. Angular velocity averaged {phases['+']['omega']:+.0f}°/s in the positive phase "
                f"and {phases['-']['omega']:+.0f}°/s in the negative phase.",
                ["Single-mouse phases"], [("Operator spectra", "action_prediction_tests/single/spectra"),
                                         ("Phase-specific poses", "action_prediction_skeletons/single/phases")])

    geometry = "Operator activity and the position of the other mouse"
    if report := data.get("Dyadic usage"):
        activation = report["results"]["activation"]
        n = len(report["settings"]["engaged"])
        finding(geometry,
                f"In CalMS21, activity dropped sharply after the first {n} operators ranked by activation "
                f"frequency. The operator at rank {n} was active in {activation['gap']:.1f} times as many "
                f"frames as the operator at rank {n + 1}.",
                ["Dyadic usage"], [("Activation by operator", "operator_selection/activation")])

    if report := data.get("Geometry"):
        gate, compass = report["results"]["gate"], report["results"]["compass"]
        side = compass["alone_side"]
        finding(geometry,
                f"Operator f₄ was active on only {gate['on_within_near']:.1%} of frames with the mice within "
                f"{report['settings']['near_px']} pixels of one another. The signs of the f₁₁ and f₁₀ coefficients tracked the "
                f"intruder’s position. When only one of the pair was active, the intruder was on the predicted "
                f"side in {side['11']:.1%} and {side['10']:.1%} of frames, respectively. When both were active, "
                f"the intruder was in the predicted quadrant in {compass['both_quadrant']:.1%} of frames.",
                ["Geometry"], [("Distance and f₄", "geometry_operators/intruder_position_f4"),
                               ("Intruder position", "geometry_operators/intruder_position_f11_f10")])

    social = "Mounting, attack and investigation"
    if report := data.get("Social behaviour"):
        enrichment = report["results"]["enrichment"]
        labels = report["settings"]["labels"]
        mount = enrichment["f_9+"]["near"]["enrichment"][labels.index("mount")]
        attack = enrichment["f_15+"]["near"]["enrichment"][labels.index("attack")]
        finding(social,
                f"During close interactions (c₄ = 0), mounting was {mount:.1f} times as frequent in the positive "
                f"phase of f₉ as across all frames with c₄ = 0. Attack was {attack:.1f} times as frequent in the "
                "positive phase of f₁₅ relative to that same baseline.",
                ["Social behaviour"], [("Mounting during f₉⁺", "social_operators/f9_plus_near_frames"),
                                       ("Attack during f₁₅⁺", "social_operators/f15_plus_near_frames")])

    if report := data.get("Dyadic phases"):
        operators = report["results"]["operators"]
        f9, f15 = (operators[key]["phases"]["+"]["d_px_body"] for key in ("f_9", "f_15"))
        finding(social,
                f"The resident’s pose deviated further from its mean during f₁₅⁺ than during f₉⁺ "
                f"({f15:.0f} vs. {f9:.0f} pixels across body keypoints).",
                ["Dyadic phases"], [("Resident poses by phase", "action_prediction_skeletons/dyadic/phases")])

    if report := data.get("Bout timing"):
        mount = report["results"]["bouts"]["mount"]
        close = mount["gate"]["close"]
        events = report["results"]["events"]
        finding(social,
                f"Across {mount['n']} mounting bouts, the distance gate (c₄) stayed closed throughout "
                f"{mount['gate']['closed_all']:.0%} of bouts. In the {close['n']} bouts with a measured closure, "
                f"the median closure time was {close['median']:+.2f} s relative to mounting onset. "
                f"During attack bouts, the intruder moved away after {events['flees_after']:.0%} of "
                f"{events['n']} positive f₁₅ peaks across {events['sessions']} recordings.",
                ["Bout timing"], [("Gate around mounting", "temporal_dynamics/gate_around_mount"),
                                  ("Chase and flight around f₁₅", "temporal_dynamics/chase_flee_around_f15")])

    if report := data.get("Investigation syllables"):
        coverage, best = report["coverage"], report["best_syllable"]
        text = (f"The keypoint-MoSeq syllable most enriched during investigation accounted for only "
                f"{best['share_of_behaviour']:.1%} of investigation frames. ")
        if coverage["syllables_95"] is not None:
            text += f"Covering 95% of those frames took {coverage['syllables_95']} syllables. "
        text += f"At least one of f₂, f₃ and f₆ was active in {coverage['substrate']:.2%} of investigation frames."
        finding(social, text, ["Investigation syllables"],
                [("Investigation bouts by side", "temporal_dynamics/investigation_by_side")])

    decoding = data.get("dLDS decoding")
    syllables = data.get("Syllable decoding")
    if decoding:
        behaviours = ("mount", "investigation", "attack")
        scores = decoding["results"]
        n = len(decoding["settings"]["candidates"])
        sources = ["dLDS decoding"]
        if syllables:
            sources.append("Syllable decoding")
            k = len(syllables["substantive"])
            rows = [f"| {b.capitalize()} | {scores[b]['n_sessions']} | {scores[b]['rungs'][-1]['auc']:.2f} | "
                    f"{syllables['behaviours'][b]['references']['substantive']['auc']:.2f} |" for b in behaviours]
            differences = {b: syllables["behaviours"][b]["syllables_vs_all"]["substantive"] for b in behaviours}
            text = (f"On held-out recordings, the AUC differences between dLDS and keypoint-MoSeq "
                    f"(dLDS minus MoSeq) were {-differences['mount']['diff']:+.2f} for mounting and "
                    f"{-differences['investigation']['diff']:+.2f} for investigation. For attack the difference "
                    f"was {-differences['attack']['diff']:+.2f} (paired 95% interval "
                    f"{-differences['attack']['hi']:+.2f} to {-differences['attack']['lo']:+.2f}).\n\n"
                    f"| Behaviour | Held-out sessions | {n} dLDS operators (AUC) | {k} MoSeq syllables (AUC) |\n"
                    "| --- | ---: | ---: | ---: |\n" + "\n".join(rows))
        else:
            scores_text = ", ".join(f"{b} {scores[b]['rungs'][-1]['auc']:.2f}" for b in behaviours)
            text = f"Held-out AUCs for the {n} dLDS operators were {scores_text}."
        finding("Decoding behaviour across recordings", text, sources,
                [("Decoding by behaviour", "temporal_dynamics/decoding_ladders")])
    elif syllables:
        references = syllables["behaviours"]
        scores_text = ", ".join(f"{b} {references[b]['references']['substantive']['auc']:.2f}"
                                for b in ("mount", "investigation", "attack"))
        finding("Decoding behaviour across recordings",
                f"Held-out AUCs for the {len(syllables['substantive'])} keypoint-MoSeq syllables were {scores_text}.",
                ["Syllable decoding"], [])

    if include_refits:
        result = data["Refit statistics"]["results"]
        refits = result["f8_in_f15"]
        n = len(refits)
        improved = sum(row["r15_8"] > row["r15"] for row in refits)
        finding("Robustness across CalMS21 refits",
                f"All six operator functions recurred together in {result['counts']['all']} of {n} refits "
                f"(Supplementary Table S7). On near frames, the largest investigation enrichment of any phase "
                f"across refits was {result['investigation_max']['enrichment']:.2f}×. In the time-course comparison "
                f"(Fig. S1c), adding |c₈| to |c₁₅| improved the correlation with the matched refit operator "
                f"in {improved} of {n} refits.",
                ["Refit statistics"], [("Refit time-course correlations", "operator_selection/f8_in_f15")])

    lines = ["# Reproduced findings", ""]
    if missing:
        lines.extend(["Missing analysis outputs: " + ", ".join(f"`{p}`" for p in missing) + ".", ""])
    for heading, paragraphs in sections.items():
        lines.extend([f"## {heading}", "", *paragraphs])
    output = paths.out_dir("analyses") / "conclusions.md"
    output.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refits", action="store_true", help="include the robustness analysis")
    main(include_refits=parser.parse_args().refits)
