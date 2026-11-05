import numpy as np
from dlds_release.data import calms21, dyadic, frames, paths
from dlds_release.methods import angles, configuration, curves, nulls, operators

PHASES = (("f_9+", 9, 1), ("f_9-", 9, -1), ("f_15+", 15, 1), ("f_15-", 15, -1))
TESTED_GROUP_LABEL = {"f_9+": dyadic.MOUNT, "f_15+": dyadic.ATTACK}  
SCALAR_ROWS = ((9, "SELF", dyadic.SELF), (9, "DIRC", dyadic.DIRC), (15, "SELF", dyadic.SELF), (15, "DIRC", dyadic.DIRC))
ATTACK_DISTANCE_OPERATORS = (15, 9, 6, 3, 2)  
N_DISPLAY_DOTS, MIN_BIN_FRAMES = 3000, 100
DISTANCE_EDGES, FOLD_DISTANCE_EDGES = np.arange(0, 701, 10), np.arange(50, 201, 25)


def phase_enrichment(transitions, all_coefficients, near):
    mask = transitions.mask
    n_labels = len(dyadic.LABELS)
    results, tests = {}, {}
    for key, operator_number, sign in PHASES:
        in_phase = mask & (sign * all_coefficients[dyadic.index(operator_number)] > 0)
        results[key], tests[key] = dict(op=operator_number, sign=sign, n=int(in_phase.sum()), n_near=int((in_phase & near).sum())), {}
        for reference_name, reference in (("all", mask), ("near", near)):
            enrichment_test = nulls.circular_shift_enrichment(in_phase & reference, transitions.labels, reference, transitions.bounds)
            results[key][reference_name] = {name: value.tolist() for name, value in enrichment_test.items() if name != "null"}
            tests[key][reference_name] = {
                label_name: nulls.report(enrichment_test["enrichment"][label], enrichment_test["null"][label], f"enrichment of {label_name}",
                                         "the phase indicator, per session",
                                         tail="upper" if enrichment_test["enrichment"][label] >= enrichment_test["null_mean"][label] else "lower")
                for label, label_name in enumerate(dyadic.LABELS)}
        print(f"{key}: " + "; ".join(f"{reference_name} " + ", ".join(f"{dyadic.LABELS[label]} {results[key][reference_name]['enrichment'][label]:.2f}x"
                                                                       for label in range(n_labels))
                                     for reference_name in ("all", "near")))
    label_shares = dict(all=[float(np.mean(transitions.labels[mask] == label)) for label in range(n_labels)],
                        near=[float(np.mean(transitions.labels[near] == label)) for label in range(n_labels)])
    return label_shares, results, tests


def bearing(transitions, dictionary, all_coefficients):
    bearings = {}
    for operator_number in (9, 15):
        prediction = operators.bearing_prediction(dictionary[dyadic.index(operator_number)][dyadic.DIRC, dyadic.INPUT],
                                                  all_coefficients[dyadic.index(operator_number)], transitions.X[dyadic.INPUT], transitions.mask,
                                                  dyadic.intruder_bearing("next"), transitions.X_next[dyadic.DIRC])
        for phase in ("+", "-"):
            phase_result = bearings[f"f_{operator_number}{phase}"] = dict(axis=prediction["axis"], **prediction[phase])
            print(f"f_{operator_number}{phase}: bearing predicted {phase_result['dirc_pred_deg']:+.1f}, measured {phase_result['dirc_emp_deg']:+.1f}, "
                  f"Delta {phase_result['dirc_delta_deg']:.1f} deg, predicted side {phase_result['dirc_side']:.3f}")
    return bearings


def scalars(transitions, dictionary, all_coefficients):
    mean_pose_direction = dyadic.mean_pose_direction()
    out = {}
    for operator_number, row_name, row_slice in SCALAR_ROWS:
        input_direction = operators.output_row_svd(dictionary[dyadic.index(operator_number)][row_slice, dyadic.INPUT], mean_pose_direction)[2]
        out[f"f_{operator_number} {row_name}"] = dict(op=operator_number, rows=row_name,
                                                      **operators.scalar_signs(input_direction, all_coefficients[dyadic.index(operator_number)],
                                                                               transitions.X[dyadic.INPUT], transitions.mask, dyadic.SELF.stop))
    return out


def headings(transitions, all_coefficients, near):
    geometry = configuration.two_animals(*dyadic.animals_next(), calms21.NECK)
    mean_resident_shape = geometry.resident[transitions.mask].mean(0)
    results, tests, dots = {}, {}, {}
    for key, operator_number, sign in PHASES:
        in_phase = near & (sign * all_coefficients[dyadic.index(operator_number)] > 0)
        heading_resultant_length = angles.resultant(geometry.heading[in_phase])[0]
        rng = np.random.default_rng(0)
        groups, group_dots = [], []
        for group, group_name in enumerate(configuration.HEADING_GROUPS):
            in_group = in_phase & (geometry.group == group)
            group_frames = np.flatnonzero(in_group)
            summary = configuration.group_summary(geometry, group_frames)
            groups.append(dict(name=group_name, n=int(group_frames.size), share=float(group_frames.size / in_phase.sum()),
                               share_near=float(np.mean(geometry.group[near] == group)), position_R=summary["position_R"],
                               folds=nulls.enrichment(in_group, transitions.labels, near).tolist(), intruder=summary["intruder"].tolist(),
                               resident=summary["resident"].tolist(), deviation=(summary["resident"] - mean_resident_shape).tolist()))
            if sign > 0:
                shown = np.sort(rng.choice(group_frames.size, min(N_DISPLAY_DOTS, group_frames.size), replace=False))
                group_dots.append(summary["dots"][shown].round(1).tolist())
        results[key] = dict(op=operator_number, sign=sign, n=int(in_phase.sum()), heading_R=heading_resultant_length, groups=groups,
                            resident_phase=configuration.group_summary(geometry, np.flatnonzero(in_phase))["resident"].tolist())
        if key in TESTED_GROUP_LABEL:  # same heading for f_9+ (tested), the most attack-enriched one for f_15+
            label = TESTED_GROUP_LABEL[key]
            drawn_group = 0 if operator_number == 9 else int(np.argmax([group_result["folds"][label] for group_result in groups]))
            results[key].update(drawn=drawn_group, drawn_label=label)
            if operator_number == 9:
                enrichment_test = nulls.circular_shift_enrichment(in_phase & (geometry.group == drawn_group), transitions.labels, near,
                                                                  transitions.bounds)
                tests[key] = nulls.report(enrichment_test["enrichment"][label], enrichment_test["null"][label],
                                          f"enrichment of {dyadic.LABELS[label]} in the {configuration.HEADING_GROUPS[drawn_group]} group",
                                          "the group's indicator, per session")
            dots[key] = group_dots
        print(f"{key} near: n {in_phase.sum():,}, heading R {heading_resultant_length:.2f}; " + ", ".join(
            f"{group_result['name']} {group_result['share']:.3f} (near {group_result['share_near']:.3f}; "
            f"attack {group_result['folds'][dyadic.ATTACK]:.2f}x, mount {group_result['folds'][dyadic.MOUNT]:.2f}x)" for group_result in groups)
              + (f"; tested {configuration.HEADING_GROUPS[results[key]['drawn']]} {tests[key]['obs']:.2f}x p {tests[key]['p']:.3f}"
                 if key in tests else ""))
    return results, tests, dots


def attack_distance(transitions, all_coefficients):
    mask, attack = transitions.mask, transitions.labels == dyadic.ATTACK
    distance = np.hypot(*dyadic.intruder_position("next").T)
    positive_phase = {operator_number: mask & (all_coefficients[dyadic.index(operator_number)] > 0) for operator_number in ATTACK_DISTANCE_OPERATORS}
    p_attack_all = curves.binned(attack, distance, FOLD_DISTANCE_EDGES, mask)
    folds = {str(operator_number): [float(p_attack_phase / p_attack) for p_attack_phase, p_attack in
                                    zip(curves.binned(attack, distance, FOLD_DISTANCE_EDGES, positive_phase[operator_number], np.mean, MIN_BIN_FRAMES),
                                        p_attack_all) if p_attack_phase is not None]
             for operator_number in ATTACK_DISTANCE_OPERATORS}
    out = dict(edges=DISTANCE_EDGES.tolist(), all=curves.binomial(attack, distance, DISTANCE_EDGES, mask),
               phases={str(operator_number): curves.binomial(attack, distance, DISTANCE_EDGES, positive_phase[operator_number])
                       for operator_number in ATTACK_DISTANCE_OPERATORS},
               share_below_200=float(np.mean(distance[mask & attack] < 200)), folds_50_200=folds)
    print(f"attack vs distance: {out['share_below_200']:.3f} of attack frames below 200 px; f_15+ / all "
          f"{min(folds['15']):.1f}-{max(folds['15']):.1f}x")
    return out


def claims(results, tests):
    enrichment_results, heading_results = results["enrichment"], results["headings"]
    bearing_results, attack_results = results["bearing"], results["attack_distance"]
    format_p_of = lambda test: nulls.format_p(test["p"], test["n_shift"])

    def most_enriched(key, reference_name):
        label = int(np.argmax(enrichment_results[key][reference_name]["enrichment"]))
        test = tests["enrichment"][key][reference_name][dyadic.LABELS[label]]
        return f"{key} {dyadic.LABELS[label]} {test['obs']:.2f}x (null {test['null_mean']:.2f}, p {format_p_of(test)})"

    drawn_group_text = lambda key: (f"{key} {configuration.HEADING_GROUPS[heading_results[key]['drawn']]} group {tests['headings'][key]['obs']:.2f}x "
                                    f"{dyadic.LABELS[heading_results[key]['drawn_label']]} (null {tests['headings'][key]['null_mean']:.2f}, "
                                    f"p {format_p_of(tests['headings'][key])})")
    group_shares = lambda key: [group["share"] for group in heading_results[key]["groups"]]
    near_shares = [group["share_near"] for group in heading_results["f_15+"]["groups"]]
    f9_drawn_group = heading_results["f_9+"]["groups"][heading_results["f_9+"]["drawn"]]
    return [
        dict(id="social.enrichment_near", claim="the label each social phase is most enriched in, on the near frames (c_4 = 0)",
             value="; ".join(most_enriched(key, "near") for key, _, _ in PHASES), test=f"circular-shift null of the phase indicator, N {nulls.N_SHIFTS}"),
        dict(id="social.enrichment_all", claim="the label each social phase is most enriched in, over all transitions",
             value="; ".join(most_enriched(key, "all") for key, _, _ in PHASES), test=f"circular-shift null of the phase indicator, N {nulls.N_SHIFTS}"),
        dict(id="social.bearing", claim="the DIRC row of each social phase predicts the side the intruder is on",
             value="; ".join(f"{key} {100 * bearing_results[key]['dirc_side']:.1f}% on the predicted side (Delta {bearing_results[key]['dirc_delta_deg']:.0f} deg)"
                             for key, _, _ in PHASES),
             test="descriptive"),
        dict(id="social.headings_f9", claim="f_9+ sits in one relative heading of the two animals, where mount is enriched",
             value=f"{f9_drawn_group['name']} {100 * f9_drawn_group['share']:.0f}% of the f_9+ near frames (all near frames "
                   f"{100 * f9_drawn_group['share_near']:.0f}%); {drawn_group_text('f_9+')}",
             test=f"circular-shift null of the group indicator, N {nulls.N_SHIFTS}"),
        dict(id="social.headings_f15", claim="f_15+ has no dominant relative heading",
             value=f"groups {100 * min(group_shares('f_15+')):.0f}-{100 * max(group_shares('f_15+')):.0f}% of the f_15+ near frames (all near frames "
                   f"{100 * min(near_shares):.0f}-{100 * max(near_shares):.0f}%, largest difference "
                   f"{100 * max(abs(phase_share - near_share) for phase_share, near_share in zip(group_shares('f_15+'), near_shares)):.1f} "
                   f"points), heading R {heading_results['f_15+']['heading_R']:.2f}", test="descriptive"),
        dict(id="social.attack_distance", claim="f_15+ raises P(attack) at every close distance",
             value=f"P(attack | f_15+) / P(attack) {min(attack_results['folds_50_200']['15']):.1f}-{max(attack_results['folds_50_200']['15']):.1f}x "
                   f"at 50-200 px; {100 * attack_results['share_below_200']:.0f}% of attack frames are below 200 px", test="descriptive"),
        dict(id="social.sign", claim="z_k + s_k > 0 on the active frames of the social rows",
             value="; ".join(f"{key} {100 * scalar_result['zs_pos']:.2f}% ({scalar_result['zs_nonpos']} exceptions)"
                             for key, scalar_result in results["scalars"].items()), test="descriptive"),
    ]


def compute():
    transitions = dyadic.transitions()
    dictionary, all_coefficients = dyadic.dictionary(), dyadic.pooled_coefficients()
    near = dyadic.near(all_coefficients)
    label_shares, enrichment_results, enrichment_tests = phase_enrichment(transitions, all_coefficients, near)
    heading_results, heading_tests, dots = headings(transitions, all_coefficients, near)
    results = dict(labels=label_shares, enrichment=enrichment_results, bearing=bearing(transitions, dictionary, all_coefficients),
                   scalars=scalars(transitions, dictionary, all_coefficients), headings=heading_results,
                   attack_distance=attack_distance(transitions, all_coefficients))
    tests = dict(enrichment=enrichment_tests, headings=heading_tests)
    return dict(
        settings=dict(frames="near: c_4 = 0; labels and geometry on x_{t+1}, scalars on x_t", threshold=frames.THRESHOLD,
                      n_transitions=int(transitions.mask.sum()), n_near=int(near.sum()), n_shift=nulls.N_SHIFTS, seed=nulls.SHIFT_SEED,
                      labels=list(dyadic.LABELS), groups=list(configuration.HEADING_GROUPS), behind=list(ATTACK_DISTANCE_OPERATORS),
                      n_dots=N_DISPLAY_DOTS, min_bin=MIN_BIN_FRAMES),
        results=results, tests=tests, claims=claims(results, tests), display=dict(dots=dots))


def main():
    paths.write_result("dyadic/social", compute())


if __name__ == "__main__":
    main()
