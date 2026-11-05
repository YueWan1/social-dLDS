import numpy as np
from dlds_release.data import dyadic, frames, paths, single
from dlds_release.methods import angles, nulls, operators

BLOCK_DESCRIPTION = {"eig1": "SELF<-SELF, leading eigenvector", "eig2": "SELF<-SELF, two leading eigenvectors", "row": "SELF output row, u_1"}


def angular_velocities(dataset, transitions):
    """deg/s, one per transition, of the body axis dataset.HEADING"""
    start_keypoint, end_keypoint = dataset.HEADING
    velocities = []
    for session_id, n_transitions in zip(transitions.sids, transitions.n):
        keypoints = dataset.keypoints(session_id)[:n_transitions + 1]
        body_axis = keypoints[:, end_keypoint] - keypoints[:, start_keypoint]
        velocities.append(angles.angular_velocity(np.arctan2(body_axis[:, 1], body_axis[:, 0])))
    return np.concatenate(velocities)


def numbers(dataset, results):
    phase_result = lambda key, phase: results[key]["phases"][phase]
    if dataset is single:
        eigenvalues = lambda key: [complex(*value) for value in results[key]["eigenvalues"]]
        hold = eigenvalues("f_14")
        session_sd = lambda key, phase: np.std(phase_result(key, phase)["omega_sessions"], ddof=1)
        return [
            dict(section="signed_actions", text=f"f_14 has one dominant eigenvalue, {hold[0].real:+.2f}; all others have |lambda| <= "
                                                f"{max(abs(value) for value in hold[1:]):.2f} (Fig 2a)", source="results.operators.f_14.eigenvalues"),
            dict(section="signed_actions", text="the two dominant eigenvalues of f_2 and f_6 are real and of opposite sign, "
                                                + " and ".join(", ".join(f"{value.real:+.2f}" for value in eigenvalues(key)[:2]) for key in ("f_2", "f_6"))
                                                + " (Fig 2a)", source="results.operators.f_2.eigenvalues, results.operators.f_6.eigenvalues"),
            dict(section="signed_actions", text=f"the mean angular velocity on f_2+ frames is {phase_result('f_2', '+')['omega']:+.0f} ± "
                                                f"{session_sd('f_2', '+'):.0f} deg/s (s.d. over sessions; Fig 2b)",
                 source="results.operators.f_2.phases.+.omega, .omega_sessions"),
            dict(section="action_space", text=f"f_6+ and f_6- turn at {phase_result('f_6', '+')['omega']:+.0f} and {phase_result('f_6', '-')['omega']:+.0f} deg/s",
                 source="results.operators.f_6.phases.*.omega"),
        ]
    mount, attack = results["f_9"], results["f_15"]
    return [
        dict(section="social_interactions", text=f"a rank-one approximation carries {100 * mount['output_share']:.0f}% (SELF) and "
                                                 f"{100 * mount['output_share_dirc']:.0f}% (DIRC) of the output of f_9, {100 * attack['output_share']:.0f}% and "
                                                 f"{100 * attack['output_share_dirc']:.0f}% of f_15",
             source="results.operators.f_9.output_share, .output_share_dirc (and f_15)"),
        dict(section="social_interactions", text=f"the pose deviation of f_15+ is {phase_result('f_15', '+')['d_px_body'] / phase_result('f_9', '+')['d_px_body']:.1f}x "
                                                 f"that of f_9+ ({phase_result('f_15', '+')['d_px_body']:.0f} vs {phase_result('f_9', '+')['d_px_body']:.0f} px)",
             source="results.operators.f_15.phases.+.d_px_body, results.operators.f_9.phases.+.d_px_body"),
        dict(section="social_interactions", text=f"the head points {phase_result('f_9', '-')['head_deg']:+.0f} deg in f_9- against {phase_result('f_9', '+')['head_deg']:+.0f} "
                                                 f"in f_9+, and {phase_result('f_15', '-')['head_deg']:+.0f} in f_15- against {phase_result('f_15', '+')['head_deg']:+.0f} in f_15+",
             source="results.operators.f_9.phases.*.head_deg, results.operators.f_15.phases.*.head_deg"),
    ]


def compute(dataset):
    transitions = dataset.transitions()
    dictionary, all_coefficients = dataset.dictionary(), dataset.pooled_coefficients()
    mask, n_transitions, pose_scale_px = transitions.mask, int(transitions.mask.sum()), dataset.self_px()
    states, next_states = transitions.X[dataset.SELF], transitions.X_next[dataset.SELF]
    angular_velocity = angular_velocities(dataset, transitions) if hasattr(dataset, "HEADING") else None
    results, tests, null_display = {}, {}, {}
    for operator_number, kind in dataset.PREDICTION_KIND.items():
        key, operator = f"f_{operator_number}", dictionary[dataset.index(operator_number)]
        coefficients = all_coefficients[dataset.index(operator_number)]
        block = operator[dataset.SELF, dataset.INPUT] if kind == "row" else operator[dataset.SELF, dataset.SELF] 
        phase_summary = operators.phases(block, kind, coefficients, states, next_states, mask)
        tested_phases = operators.testable_phases(phase_summary, n_transitions)
        shift_tests = operators.prediction_test(block, kind, coefficients, states, next_states, mask, transitions.bounds) if tested_phases else {}
        operator_result = dict(op=operator_number, kind=kind, block=BLOCK_DESCRIPTION[kind], d_pred=phase_summary["d_pred"].tolist(),
                               n={phase: phase_summary[phase]["n"] for phase in ("+", "-")},
                               frac={phase: phase_summary[phase]["n"] / n_transitions for phase in ("+", "-")}, phases={},
                               **operators.spectrum(block, kind, phase_summary, coefficients,
                                                    transitions.X[dataset.INPUT] if kind == "row" else None, mask))
        if kind == "row" and "DIRC" in dataset.BLOCKS:
            operator_result["output_share_dirc"] = operators.output_share(operator[dataset.BLOCKS["DIRC"], dataset.INPUT], coefficients,
                                                                          transitions.X[dataset.INPUT], mask)
        tests[key], null_display[key] = {}, {}
        for phase, sign in (("+", 1), ("-", -1)):
            phase_result = phase_summary[phase]
            if phase_result["n"] == 0:
                continue
            operator_result["phases"][phase] = dict(n=phase_result["n"], pose=phase_result["mean"].tolist(),
                                                    d_emp=phase_result["d_emp"].tolist(), u_row=(sign * phase_summary["d_pred"]).tolist(),
                                                    cos=phase_result["cos"], tested=phase in tested_phases)
            if hasattr(dataset, "HEAD"):
                mean_pose_px = (pose_scale_px * phase_result["mean"]).reshape(-1, 2)  # (forward, left) per keypoint
                operator_result["phases"][phase].update(
                    head_deg=float(angles.direction_deg(mean_pose_px[dataset.HEAD[1]] - mean_pose_px[dataset.HEAD[0]])),
                    d_px_body=float(np.linalg.norm((pose_scale_px * phase_result["d_emp"])[dataset.BODY])))
            if angular_velocity is not None:
                other_slots = [dataset.index(other) for other in dataset.PREDICTION_KIND if other != operator_number]
                averaged = mask & (np.all(all_coefficients[other_slots] == 0, 0) if phase_result["n"] / n_transitions > operators.MAX_PHASE_FRACTION
                                   else sign * coefficients > 0)
                operator_result["phases"][phase].update(
                    share=phase_result["n"] / (phase_summary["+"]["n"] + phase_summary["-"]["n"]), omega=float(angular_velocity[averaged].mean()),
                    omega_n=int(averaged.sum()),
                    omega_sessions=[float(angular_velocity[averaged & (transitions.session == session_index)].mean())
                                    for session_index in range(len(transitions.sids))])
            if phase in tested_phases:
                test = shift_tests[phase]
                tests[key][phase] = nulls.report(test["obs"], test["null"], "alignment |cos(d_pred, d_emp)|",
                                                 "c_m, per session (d_emp and the signs of d_pred recomputed)", n=test["n"])
                null_display[key][phase] = np.round(test["null"], 5).tolist()
        results[key] = operator_result
        cells = []
        for phase in ("+", "-"):
            if phase in tests[key]:
                test = tests[key][phase]
                cells.append(f"{key}{phase} |cos| {test['obs']:.3f} (null {test['null_mean']:.3f}, p {nulls.format_p(test['p'], test['n_shift'])}, "
                             f"n {test['n']:,})")
            elif phase in operator_result["phases"]:
                cells.append(f"{key}{phase} |cos| {operator_result['phases'][phase]['cos']:.3f}, not tested "
                             f"({operator_result['phases'][phase]['n']:,} transitions)")
        print(f"{dataset.NAME}: " + "; ".join(cells))
    return dict(
        settings=dict(frames="the pose on the produced frame x_{t+1}", threshold=frames.THRESHOLD, n_transitions=n_transitions,
                      n_shift=nulls.N_SHIFTS, seed=nulls.SHIFT_SEED, min_frames=operators.MIN_PHASE_TRANSITIONS,
                      max_frac=operators.MAX_PHASE_FRACTION),
        results=dict(operators=results), tests=dict(circular_shift=tests), numbers=numbers(dataset, results),
        display=dict(xbar=states[:, mask].mean(1).tolist(), self_px=pose_scale_px.tolist(), null=null_display))


def main():
    for dataset in (dyadic, single):
        paths.write_result(f"{dataset.NAME}/action_prediction", compute(dataset))


if __name__ == "__main__":
    main()
