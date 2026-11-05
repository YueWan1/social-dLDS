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


def numbers(results, tests):
    label_shares, enrichment, headings, bearings, attack = (results[name] for name in ("labels", "enrichment", "headings", "bearing", "attack_distance"))
    share = lambda label: 100 * label_shares["all"][label]
    fold = lambda key, reference, label: enrichment[key][reference]["enrichment"][label]
    p_of = lambda key, reference, label: nulls.format_p(tests["enrichment"][key][reference][dyadic.LABELS[label]]["p"], nulls.N_SHIFTS)
    entry = lambda text, source: dict(section="social_interactions", text=text, source=source)
    same_heading = headings["f_9+"]["groups"][0]
    other_groups_R = [group["position_R"] for group in headings["f_9+"]["groups"][1:]]
    attack_shares = [group["share"] for group in headings["f_15+"]["groups"]]
    largest_group = lambda key: 100 * max(group["share"] for group in headings[key]["groups"])
    attack_folds = attack["folds_50_200"]
    other_folds = [value for operator_number in ATTACK_DISTANCE_OPERATORS if operator_number != 15 for value in attack_folds[str(operator_number)]]
    bearing_text = lambda key: (f"{key} {bearings[key]['dirc_pred_deg']:+.0f} / {bearings[key]['dirc_emp_deg']:+.0f} deg "
                                f"({100 * bearings[key]['dirc_side']:.0f}% on the predicted side)")
    return [
        entry(f"mount is {share(dyadic.MOUNT):.1f}% and attack {share(dyadic.ATTACK):.1f}% of all frames", "results.labels.all"),
        entry(f"over all frames mount is enriched {fold('f_9+', 'all', dyadic.MOUNT):.2f}x during f_9+ (p {p_of('f_9+', 'all', dyadic.MOUNT)}) and attack "
              f"{fold('f_15+', 'all', dyadic.ATTACK):.2f}x during f_15+ (p {p_of('f_15+', 'all', dyadic.ATTACK)})",
              "results.enrichment.f_9+.all, .f_15+.all; tests.enrichment"),
        entry("the intruder bearing, predicted / measured: " + "; ".join(bearing_text(key) for key, _, _ in PHASES) + " (Fig 6a, c)",
              "results.bearing.*.dirc_pred_deg, .dirc_emp_deg, .dirc_side"),
        entry(f"the same-heading group holds {100 * same_heading['share']:.0f}% of the near frames of f_9+ (R = {same_heading['position_R']:.2f}, "
              f"mount {same_heading['folds'][dyadic.MOUNT]:.1f}x); the other groups have R = {min(other_groups_R):.2f} to {max(other_groups_R):.2f} "
              "(Fig 6b, Supp Fig S4)", "results.headings.f_9+.groups"),
        entry(f"on the near frames mount is {fold('f_9+', 'near', dyadic.MOUNT):.1f}x as frequent on f_9+ frames and attack "
              f"{fold('f_15+', 'near', dyadic.ATTACK):.1f}x on f_15+ frames", "results.enrichment.f_9+.near, .f_15+.near"),
        entry(f"{100 * attack['share_below_200']:.0f}% of the attack frames are below 200 px; at 50-200 px attack is {min(attack_folds['15']):.1f}x to "
              f"{max(attack_folds['15']):.1f}x as frequent on f_15+ frames as on all frames, and at most {max(other_folds):.2f}x on the other "
              "positive phases (Fig 6e)", "results.attack_distance.share_below_200, .folds_50_200"),
        entry(f"the heading groups of f_15+ hold {100 * min(attack_shares):.0f}% to {100 * max(attack_shares):.0f}% of its near frames (Supp Fig S4)",
              "results.headings.f_15+.groups"),
        entry(f"the largest heading group holds {largest_group('f_9-'):.0f}% of the near frames of f_9- and {largest_group('f_15-'):.0f}% of f_15- "
              f"(R = {headings['f_9-']['heading_R']:.2f} and {headings['f_15-']['heading_R']:.2f}; Fig 6b, d)", "results.headings.f_9-, .f_15-"),
        entry(f"on the near frames f_15- has attack {fold('f_15-', 'near', dyadic.ATTACK):.2f}x and other {fold('f_15-', 'near', dyadic.OTHER):.2f}x "
              f"(p {p_of('f_15-', 'near', dyadic.OTHER)}); f_9- has mount {fold('f_9-', 'near', dyadic.MOUNT):.2f}x (p {p_of('f_9-', 'near', dyadic.MOUNT)}) "
              f"and investigation {fold('f_9-', 'near', dyadic.INVESTIGATION):.2f}x", "results.enrichment.f_9-.near, .f_15-.near; tests.enrichment"),
        entry("z + s > 0 on " + ", ".join(f"{100 * scalar_result['zs_pos']:.2f}% ({key})" for key, scalar_result in results["scalars"].items())
              + " of the active frames (Supp Table S2)", "results.scalars.*.zs_pos"),
        dict(section="co_activation", text=f"investigation is {share(dyadic.INVESTIGATION):.0f}% of all frames", source="results.labels.all"),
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
        results=results, tests=tests, numbers=numbers(results, tests), display=dict(dots=dots))


def main():
    paths.write_result("dyadic/social", compute())


if __name__ == "__main__":
    main()
