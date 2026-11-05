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


def compute(dataset):
    transitions = dataset.transitions()
    dictionary, all_coefficients = dataset.dictionary(), dataset.pooled_coefficients()
    mask, n_transitions, pose_scale_px = transitions.mask, int(transitions.mask.sum()), dataset.self_px()
    states, next_states = transitions.X[dataset.SELF], transitions.X_next[dataset.SELF]
    angular_velocity = angular_velocities(dataset, transitions) if hasattr(dataset, "HEADING") else None
    results, tests, null_display, claims = {}, {}, {}, []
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
        claims.append(dict(id=f"action_prediction.{key}", claim=f"the {BLOCK_DESCRIPTION[kind]} of {key} predicts how the pose differs in each of its phases",
                           value="; ".join(cells), test=f"circular-shift null of c_m, N {nulls.N_SHIFTS}"))
        print(f"{dataset.NAME}: " + "; ".join(cells))
    if angular_velocity is not None:
        phase_omegas = {f"{key}{phase}": phase_result for key, operator_result in results.items()
                        for phase, phase_result in operator_result["phases"].items()}
        claims.append(dict(id="action_prediction.omega", claim="the mean angular velocity of each phase (deg/s, > 0 a left turn)",
                           value="; ".join(f"{key} {phase_result['omega']:+.0f} (sessions {np.mean(phase_result['omega_sessions']):+.0f} ± "
                                           f"{np.std(phase_result['omega_sessions'], ddof=1):.0f})" for key, phase_result in phase_omegas.items()),
                           test="descriptive"))
    return dict(
        settings=dict(frames="the pose on the produced frame x_{t+1}", threshold=frames.THRESHOLD, n_transitions=n_transitions,
                      n_shift=nulls.N_SHIFTS, seed=nulls.SHIFT_SEED, min_frames=operators.MIN_PHASE_TRANSITIONS,
                      max_frac=operators.MAX_PHASE_FRACTION),
        results=dict(operators=results), tests=dict(circular_shift=tests), claims=claims,
        display=dict(xbar=states[:, mask].mean(1).tolist(), self_px=pose_scale_px.tolist(), null=null_display))


def main():
    for dataset in (dyadic, single):
        paths.write_result(f"{dataset.NAME}/action_prediction", compute(dataset))


if __name__ == "__main__":
    main()
