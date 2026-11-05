import numpy as np
from dlds_release.data import calms21, dyadic, frames, paths
from dlds_release.methods import nulls, operators

# P_FLOOR: the smallest p of 1,000 circular shifts
P_FLOOR, MIN_NEAR_TRANSITIONS, MIN_FOLD, MIN_OTHER_LABEL_P = 1 / 1001, 500, 2.0, 0.01
MAX_P_WITHOUT_TOP_SESSION = 0.01
HOLD_MIN_ACTIVATION, HOLD_MIN_EIGENVALUE = 0.5, 0.9
GATE_CLOSE_PX, GATE_FAR_PX, GATE_MAX_CLOSE_ACTIVATION, GATE_MIN_FAR_ACTIVATION = 150, 400, 0.05, 0.8
BEND_MIN_PHASE_SHARE, BEND_THRESHOLD_FRACTION = 0.05, 0.5
COMPASS_MIN_BLOCK_SHARE, COMPASS_MIN_UNIFORMITY, COMPASS_MIN_ACTIVATION, COMPASS_LINE_SHARE, COMPASS_MIN_ANGLE_DEG = 0.08, 0.9, 0.01, 0.6, 45
NOSE_LEFT = 2 * calms21.NOSE + 1  # the SELF dimension of the nose's offset to the left
FUNCTIONS = ("hold", "bend", "gate", "compass", "attack", "mount")
F8_SLOT, F15_SLOT = dyadic.index(8), dyadic.index(15)


def forward_hold(dictionary, masked_coefficients, active, activation):
    """operators on >= 50% of frames whose leading SELF<-SELF eigenvalue is real and >= 0.9"""
    slots = range(len(dictionary))
    used_sign = np.array([1.0 if (masked_coefficients[slot][active[slot]] > 0).mean() >= 0.5 else -1.0 for slot in slots])
    leading_eigenvalues = []
    for slot in slots:
        eigenvalues = np.linalg.eigvals(dictionary[slot][dyadic.SELF, dyadic.SELF])
        leading_eigenvalues.append(used_sign[slot] * eigenvalues[np.argmax(np.abs(eigenvalues))])
    holding_slots = [slot for slot in slots if activation[slot] >= HOLD_MIN_ACTIVATION and abs(leading_eigenvalues[slot].imag) < 1e-9
                     and leading_eigenvalues[slot].real >= HOLD_MIN_EIGENVALUE]
    return dict(passed=bool(holding_slots), ops=[dyadic.NAMES[slot] for slot in holding_slots])


def distance_gate(active, separation):
    """(result, slot of the gate): operators with P(on | separation < 150 px) <= 0.05 and P(on | > 400 px) >= 0.8"""
    close_frames, far_frames = separation < GATE_CLOSE_PX, separation > GATE_FAR_PX
    slots = range(len(active))
    activation_rise = {slot: active[slot][far_frames].mean() - active[slot][close_frames].mean() for slot in slots}
    gate_slots = [slot for slot in slots if active[slot][close_frames].mean() <= GATE_MAX_CLOSE_ACTIVATION
                  and active[slot][far_frames].mean() >= GATE_MIN_FAR_ACTIVATION]
    gate_slot = max(gate_slots, key=activation_rise.get) if gate_slots else max(activation_rise, key=activation_rise.get)
    return dict(passed=bool(gate_slots), ops=[dyadic.NAMES[slot] for slot in sorted(gate_slots, key=lambda slot: -activation_rise[slot])],
                gate_op=dyadic.NAMES[gate_slot]), gate_slot


def bend_substrate(masked_coefficients, transitions, bend_thresholds):
    """(result, thresholds): phases on >= 5% of frames whose nose lateral offset from the mean input pose (px, + = left) reaches
    half of F_30's largest left / right offset"""
    pose_scale_px = dyadic.self_px()
    mean_state = transitions.X[dyadic.SELF][:, transitions.mask].mean(1)
    next_states = transitions.X_next[dyadic.SELF][:, transitions.mask]
    nose_offset = {}
    for slot in range(len(masked_coefficients)):
        for sign in (1, -1):
            in_phase = sign * masked_coefficients[slot] > 0
            if in_phase.mean() >= BEND_MIN_PHASE_SHARE:
                nose_offset[(slot, sign)] = float(pose_scale_px[NOSE_LEFT] * (next_states[:, in_phase].mean(1) - mean_state)[NOSE_LEFT])
    if bend_thresholds is None:
        bend_thresholds = (BEND_THRESHOLD_FRACTION * max(offset for offset in nose_offset.values() if offset > 0),
                           BEND_THRESHOLD_FRACTION * min(offset for offset in nose_offset.values() if offset < 0))
    left_phases = [phase for phase, offset in nose_offset.items() if offset >= bend_thresholds[0]]
    right_phases = [phase for phase, offset in nose_offset.items() if offset <= bend_thresholds[1]]
    return dict(passed=bool(left_phases and right_phases),
                left=[[dyadic.NAMES[slot], sign, nose_offset[(slot, sign)]] for slot, sign in left_phases],
                right=[[dyadic.NAMES[slot], sign, nose_offset[(slot, sign)]] for slot, sign in right_phases]), bend_thresholds


def bearing_compass(dictionary, masked_coefficients, active, activation):
    """two operators >= 45 deg apart whose DIRC<-DIST block holds > 8% of |F|^2, reads the distances uniformly (> 0.9)"""
    axes = []
    for slot in range(len(dictionary)):
        dirc_dist = dictionary[slot][dyadic.DIRC, dyadic.DIST]
        dirc_dist_share = float(np.sum(dirc_dist ** 2) / np.sum(dictionary[slot] ** 2))
        left_singular_vectors, _, right_singular_vectors = np.linalg.svd(dirc_dist)
        sign = 1 if right_singular_vectors[0].sum() > 0 else -1
        output_direction, input_direction = left_singular_vectors[:, 0] * sign, right_singular_vectors[0] * sign
        uniformity = float(input_direction.sum() / (np.sqrt(len(input_direction)) * np.linalg.norm(input_direction)))
        if dirc_dist_share > COMPASS_MIN_BLOCK_SHARE and uniformity > COMPASS_MIN_UNIFORMITY and activation[slot] > COMPASS_MIN_ACTIVATION:
            positive_share = float((masked_coefficients[slot][active[slot]] > 0).mean())
            axis_deg = float(np.degrees(np.arctan2(output_direction[1], output_direction[0])))
            axes.append(dict(op=dyadic.NAMES[slot], axis=axis_deg if positive_share >= 0.5 else (axis_deg + 180 + 180) % 360 - 180,
                             line=max(positive_share, 1 - positive_share) < COMPASS_LINE_SHARE))
    return dict(passed=any(abs((first["axis"] - second["axis"] + 90) % 180 - 90) >= COMPASS_MIN_ANGLE_DEG
                           for i, first in enumerate(axes) for second in axes[i + 1:]), axes=axes)


def specific_phases(all_coefficients, transitions, near, gate_slot):
    """Attack- / mount-specific phases on the near frames """
    specific, investigation = {dyadic.ATTACK: [], dyadic.MOUNT: []}, []
    for slot in range(len(all_coefficients)):
        if slot == gate_slot:
            continue
        for sign in (1, -1):
            in_phase = transitions.mask & (sign * all_coefficients[slot] > 0)
            if (in_phase & near).sum() < MIN_NEAR_TRANSITIONS:
                continue
            enrichment_test = nulls.circular_shift_enrichment(in_phase, transitions.labels, near, transitions.bounds)
            enrichment, null_mean, p_upper = enrichment_test["enrichment"], enrichment_test["null_mean"], enrichment_test["p_upper"]
            investigation.append(dict(op=dyadic.NAMES[slot], sign=sign, enrichment=float(enrichment[dyadic.INVESTIGATION]),
                                      null_mean=float(null_mean[dyadic.INVESTIGATION]), p=float(p_upper[dyadic.INVESTIGATION])))
            for behaviour in (dyadic.ATTACK, dyadic.MOUNT):
                if p_upper[behaviour] > P_FLOOR or enrichment[behaviour] < MIN_FOLD:
                    continue
                min_other_p = min(p_upper[other_label] for other_label in range(len(dyadic.LABELS)) if other_label != behaviour)
                top_session = int(np.bincount(transitions.session[in_phase & near & (transitions.labels == behaviour)],
                                              minlength=len(transitions.sids)).argmax())
                p_without_top_session = float(nulls.circular_shift_enrichment(in_phase, transitions.labels, near, transitions.bounds,
                                                                              left_out_session=top_session)["p_upper"][behaviour])
                test = nulls.report(enrichment[behaviour], enrichment_test["null"][behaviour],
                                    f"enrichment of {dyadic.LABELS[behaviour]} on the near frames", "the phase indicator, per session")
                specific[behaviour].append(dict(op=dyadic.NAMES[slot], sign=sign, n_near=int((in_phase & near).sum()), test=test,
                                                p_other_min=float(min_other_p), top_session=int(transitions.sids[top_session]),
                                                p_without_top_session=p_without_top_session,
                                                passed=bool(min_other_p >= MIN_OTHER_LABEL_P
                                                            and p_without_top_session <= MAX_P_WITHOUT_TOP_SESSION)))
    phases = {behaviour_name: dict(passed=any(candidate["passed"] for candidate in specific[behaviour]), phases=specific[behaviour])
              for behaviour, behaviour_name in ((dyadic.ATTACK, "attack"), (dyadic.MOUNT, "mount"))}
    return phases, max(investigation, key=lambda candidate: candidate["enrichment"])


def functions(dictionary, all_coefficients, transitions, bend_thresholds=None):
    """(results per function, bend thresholds (px), slot of the dictionary's gate, its near mask)"""
    masked_coefficients = all_coefficients[:, transitions.mask]
    active = masked_coefficients != 0
    activation = active.mean(1)
    gate, gate_slot = distance_gate(active, transitions.separation[transitions.mask])
    bend, bend_thresholds = bend_substrate(masked_coefficients, transitions, bend_thresholds)
    near = transitions.mask & (all_coefficients[gate_slot] == 0) 
    phases, investigation = specific_phases(all_coefficients, transitions, near, gate_slot)
    out = dict(hold=forward_hold(dictionary, masked_coefficients, active, activation), gate=gate, bend=bend,
               compass=bearing_compass(dictionary, masked_coefficients, active, activation), investigation_max=investigation, **phases)
    return out, bend_thresholds, gate_slot, near


def dictionary_name(kind, seed):
    return "F_30" if kind == "published" else f"{kind} seed {seed}"


def f8_in_f15(canonical_abs, canonical_unit_rows, refit_abs, mask):
    """the re-fit operator closest to |c_15|, and r of its |c| with |c_15| plus each other operator of F_30"""
    refit_unit_rows = operators.unit_rows(refit_abs, mask)
    correlations = canonical_unit_rows @ refit_unit_rows.T  
    closest_to_f15 = int(correlations[F15_SLOT].argmax())

    def correlation_with_closest(series):
        series = series - series.mean()
        return float(series @ refit_unit_rows[closest_to_f15] / np.linalg.norm(series))

    sum_correlations = {slot: correlation_with_closest(canonical_abs[F15_SLOT][mask] + canonical_abs[slot][mask])
                        for slot in range(len(canonical_abs)) if slot != F15_SLOT}
    best_other_slot = max((slot for slot in sum_correlations if slot != F8_SLOT), key=sum_correlations.get)
    return dict(j15=dyadic.NAMES[closest_to_f15], r15=float(correlations[F15_SLOT, closest_to_f15]), r8=float(correlations[F8_SLOT, closest_to_f15]),
                r15_8=sum_correlations[F8_SLOT], best_other=dyadic.NAMES[best_other_slot], r15_best_other=sum_correlations[best_other_slot],
                f8_rank=1 + sorted(sum_correlations, key=lambda slot: -sum_correlations[slot]).index(F8_SLOT))


def recurrence_row(kind, seed, function_results, gate_slot):
    return dict(kind=kind, seed=seed, passed={function: function_results[function]["passed"] for function in FUNCTIONS},
                gate_op=int(dyadic.NAMES[gate_slot]), hold=function_results["hold"]["ops"], gate=function_results["gate"]["ops"],
                bend={side: function_results["bend"][side] for side in ("left", "right")}, compass=function_results["compass"]["axes"],
                investigation_max=function_results["investigation_max"])


def claims(counts, investigation_max, f8_results):
    return [
        dict(id="robustness.recurrence", claim="how many of the 14 re-fits each function of F_30 recurs in",
             value=", ".join(f"{function} {counts[function]}" for function in FUNCTIONS) + f", all six {counts['all']} of 14; F_30 has all six",
             test="hold, bend, gate, compass: criteria on the matrix and the activation; attack, mount: circular shift of the phase "
                  f"indicator on the near frames, N {nulls.N_SHIFTS}, at the floor p, no other label at p < {MIN_OTHER_LABEL_P}, kept "
                  "with the top session left out"),
        dict(id="robustness.investigation", claim="the largest near-frame investigation enrichment of any phase in the 14 re-fits",
             value=f"{investigation_max['enrichment']:.2f}x (f_{investigation_max['op']}{'+' if investigation_max['sign'] > 0 else '-'}, "
                   f"{investigation_max['name']}; null mean {investigation_max['null_mean']:.2f}, "
                   f"p {nulls.format_p(investigation_max['p'], nulls.N_SHIFTS)}), under the {MIN_FOLD:g}-fold asked of an attack or mount phase",
             test=f"circular shift of the phase indicator, N {nulls.N_SHIFTS}"),
        dict(id="robustness.f8_in_f15", claim="whether f_8 is the operator that, added to |c_15|, best matches the re-fit operator closest to f_15",
             value=f"f_8 first of 14 additions in {sum(refit['f8_rank'] == 1 for refit in f8_results)} of 14 re-fits; |c_15| + |c_8| above |c_15| "
                   f"alone in {sum(refit['r15_8'] > refit['r15'] for refit in f8_results)} of 14", test="descriptive"),
    ]


def compute():
    transitions = dyadic.transitions()
    mask = transitions.mask
    recurrence, tests, f8_results = [], {behaviour_name: {} for behaviour_name in ("attack", "mount")}, []
    bend_thresholds = None
    for kind, seed in [("published", 0)] + dyadic.REFITS:
        is_published = kind == "published"
        coefficients_dir = None if is_published else paths.require(dyadic.refit(kind, seed)[1], "refits")
        dictionary, all_coefficients = dyadic.dictionary(coefficients_dir), dyadic.pooled_coefficients(coefficients_dir)
        function_results, bend_thresholds, gate_slot, _ = functions(dictionary, all_coefficients, transitions, bend_thresholds)
        key = dictionary_name(kind, seed)
        recurrence.append(recurrence_row(kind, seed, function_results, gate_slot))
        for behaviour_name in tests:
            tests[behaviour_name][key] = function_results[behaviour_name]["phases"]
        if is_published:  # F_30 
            canonical_abs = np.abs(all_coefficients)
            canonical_unit_rows = operators.unit_rows(canonical_abs, mask)
        else:
            f8_results.append(dict(kind=kind, seed=seed, **f8_in_f15(canonical_abs, canonical_unit_rows, np.abs(all_coefficients), mask)))
        print(f"{key:<18} " + " ".join(f"{function} {'Y' if function_results[function]['passed'] else '.'}" for function in FUNCTIONS)
              + ("" if is_published else f"   f_8 rank {f8_results[-1]['f8_rank']}/14"), flush=True)
    refits = recurrence[1:]
    counts = {function: sum(refit["passed"][function] for refit in refits) for function in FUNCTIONS}
    counts["all"] = sum(all(refit["passed"].values()) for refit in refits)
    investigation_max = max((dict(name=dictionary_name(refit["kind"], refit["seed"]), **refit["investigation_max"]) for refit in refits),
                            key=lambda candidate: candidate["enrichment"])
    print("counts over the 14 re-fits:", counts)
    return dict(
        settings=dict(threshold=frames.THRESHOLD, n_transitions=int(mask.sum()),
                      dictionaries=[["published", 0]] + [list(refit) for refit in dyadic.REFITS], diverged_seeds=[6, 12, 13, 16],
                      criteria=dict(p_floor=P_FLOOR, min_near=MIN_NEAR_TRANSITIONS, min_fold=MIN_FOLD, other_p=MIN_OTHER_LABEL_P),
                      n_shift=nulls.N_SHIFTS, seed=nulls.SHIFT_SEED),
        results=dict(bend_threshold_px=list(bend_thresholds), counts=counts, recurrence=recurrence, investigation_max=investigation_max,
                     f8_in_f15=f8_results),
        tests=tests, claims=claims(counts, investigation_max, f8_results))


def main():
    paths.write_result("dyadic/robustness", compute())


if __name__ == "__main__":
    main()
