from __future__ import annotations
import numpy as np
from . import nulls
from .angles import resultant, unit_vector, wrap_angle

MIN_ACTIVE_FRAMES_PER_SESSION = 50
MIN_PHASE_TRANSITIONS, MAX_PHASE_FRACTION = 500, 0.95


def usage(all_coefficients):
    coefficient_mass = np.abs(np.asarray(all_coefficients, float)).sum(1)
    return coefficient_mass / coefficient_mass.sum()


def block_profile(operator, blocks):
    mean_abs_entry = np.array([np.abs(operator[blocks[target], blocks[source]]).mean() for target in blocks for source in blocks])
    return mean_abs_entry / mean_abs_entry.sum()


def concentration_test(operator, blocks, block_pairs, rng, n_shuffles=nulls.N_SHUFFLES): # shuffle test
    all_pairs = [(target, source) for target in blocks for source in blocks]
    pair_positions = [all_pairs.index(pair) for pair in block_pairs]
    return nulls.shuffle(lambda matrix: block_profile(matrix, blocks)[pair_positions].sum(), operator, rng, n_shuffles)


def leading_directions(block, kind):
    if kind == "row":
        left_singular_vectors, singular_values, _ = np.linalg.svd(block)
        return [left_singular_vectors[:, 0]], singular_values
    eigenvalues, eigenvectors = np.linalg.eig(block)
    order = np.argsort(-np.abs(eigenvalues))
    n_directions = 2 if kind == "eig2" else 1
    return [unit_vector(np.real(eigenvectors[:, order[i]])) for i in range(n_directions)], eigenvalues[order]


def output_row_svd(output_rows, mean_pose_direction):
    left_singular_vectors, singular_values, right_singular_vectors = np.linalg.svd(output_rows)
    output_direction, input_direction = left_singular_vectors[:, 0], right_singular_vectors[0]
    if input_direction[:len(mean_pose_direction)] @ mean_pose_direction < 0:
        output_direction, input_direction = -output_direction, -input_direction
    return output_direction, singular_values, input_direction


def pose_distance_scalars(input_direction, states, n_pose_columns):
    """z = v_s . x_s and s = v_d . x_d"""
    return input_direction[:n_pose_columns] @ states[:n_pose_columns], input_direction[n_pose_columns:] @ states[n_pose_columns:]


def scalar_signs(input_direction, coefficients, states, mask, n_pose_columns):
    pose_scalar, distance_scalar = pose_distance_scalars(input_direction, states, n_pose_columns)
    active = mask & (coefficients != 0)
    return dict(n_active=int(active.sum()), z_pos=float(np.mean(pose_scalar[active] > 0)),
                zs_pos=float(np.mean((pose_scalar + distance_scalar)[active] > 0)),
                zs_nonpos=int((active & (pose_scalar + distance_scalar <= 0)).sum()))


def output_axis(block, coefficients, states, mask):
    axis = np.linalg.svd(block)[0][:, 0]
    positive_phase = mask & (coefficients > 0)
    return axis if (coefficients[positive_phase] * (block @ states[:, positive_phase])).mean(1) @ axis >= 0 else -axis


def output_share(block, coefficients, states, mask):
    axis = np.linalg.svd(block)[0][:, 0]
    active = mask & (coefficients != 0)
    outputs = (block @ states[:, active]) * coefficients[active]
    return float(np.sum((axis @ outputs) ** 2) / np.sum(outputs ** 2))


def level_form(coefficients, drive, response, mask, session_bounds, min_active_frames=MIN_ACTIVE_FRAMES_PER_SESSION):
    """(pooled Pearson r, w, y) of w_t = c_t sigma_1 v_1 . x_t and y_t = u_1 . x_{t+1}"""
    scaled_drive, responses = [], []
    for start, end in zip(session_bounds[:-1], session_bounds[1:]):
        active = mask[start:end] & (coefficients[start:end] != 0)
        if active.sum() >= min_active_frames:
            scaled_drive.append(coefficients[start:end][active] * drive[start:end][active])
            responses.append(response[start:end][active])
    scaled_drive, responses = np.concatenate(scaled_drive), np.concatenate(responses)
    return float(np.corrcoef(scaled_drive, responses)[0, 1]), scaled_drive, responses


def unit_rows(series, mask):
    series = series[:, mask] - series[:, mask].mean(1, keepdims=True)
    return series / (np.linalg.norm(series, axis=1, keepdims=True) + 1e-12)



def predict(directions, positive_phase_change):
    signed_directions = [direction * (1.0 if direction @ positive_phase_change >= 0 else -1.0) for direction in directions]
    return unit_vector(sum(signed_directions)), signed_directions


def _abs_cosine(predicted, empirical):
    return float(abs(predicted @ empirical) / (np.linalg.norm(predicted) * np.linalg.norm(empirical) + 1e-12))


def phases(block, kind, coefficients, states, next_states, mask):
    mean_state = states[:, mask].mean(1)
    summary = dict(mean_input=mean_state)
    for phase, in_phase in (("+", mask & (coefficients > 0)), ("-", mask & (coefficients < 0))):
        summary[phase] = dict(n=int(in_phase.sum()), mean=next_states[:, in_phase].mean(1) if in_phase.any() else None)
        summary[phase]["d_emp"] = summary[phase]["mean"] - mean_state if in_phase.any() else None
    directions, spectrum_values = leading_directions(block, kind)
    summary["values"] = spectrum_values
    summary["d_pred"], summary["vectors"] = predict(directions, summary["+"]["d_emp"])
    for phase in ("+", "-"):
        empirical = summary[phase]["d_emp"]
        summary[phase]["cos"] = _abs_cosine(summary["d_pred"], empirical) if empirical is not None else None
    return summary


def prediction_test(block, kind, coefficients, states, next_states, mask, session_bounds, min_phase_transitions=MIN_PHASE_TRANSITIONS,
                    n_shifts=nulls.N_SHIFTS, seed=nulls.SHIFT_SEED): #action
    lags = nulls.session_lags(session_bounds, n_shifts, seed)
    mean_state = states[:, mask].mean(1)
    masked_next_states, frame_counter = next_states * mask, mask[None, :].astype(float)
    observed = phases(block, kind, coefficients, states, next_states, mask)
    directions, _ = leading_directions(block, kind)
    null_changes = {}
    for phase, in_phase in (("+", coefficients > 0), ("-", coefficients < 0)):
        _, null_sums = nulls.circular_shift_sums(masked_next_states, in_phase, session_bounds, lags)
        _, null_counts = nulls.circular_shift_sums(frame_counter, in_phase, session_bounds, lags)
        null_changes[phase] = null_sums / np.maximum(null_counts, 1) - mean_state
    result = {}
    for phase in ("+", "-"):
        if observed[phase]["n"] < min_phase_transitions:
            continue
        null = np.empty(n_shifts)
        for i in range(n_shifts):
            predicted_change, _ = predict(directions, null_changes["+"][i])
            null[i] = _abs_cosine(predicted_change, null_changes[phase][i])
        result[phase] = dict(obs=observed[phase]["cos"], null=null, p=nulls.p_upper(observed[phase]["cos"], null), n=observed[phase]["n"])
    return result


def testable_phases(phase_summary, n_transitions):
    return [phase for phase in ("+", "-")
            if phase_summary[phase]["n"] >= MIN_PHASE_TRANSITIONS and phase_summary[phase]["n"] / n_transitions <= MAX_PHASE_FRACTION]


def spectrum(block, kind, phase_summary, coefficients=None, states=None, mask=None):
    if kind != "row":
        return dict(eigenvalues=[[float(eigenvalue.real), float(eigenvalue.imag)] for eigenvalue in phase_summary["values"]])
    out = dict(singular_values=np.linalg.svd(block, compute_uv=False).tolist())
    if states is not None:
        out["output_share"] = output_share(block, coefficients, states, mask)
    return out


def bearing_prediction(block, coefficients, states, mask, partner_bearing, next_partner_direction):
    axis = output_axis(block, coefficients, states, mask)
    axis_angle = float(np.arctan2(axis[1], axis[0]))
    out = dict(axis=axis.tolist())
    for sign, phase in ((1, "+"), (-1, "-")):
        in_phase = mask & (sign * coefficients > 0)
        predicted_bearing = axis_angle if sign > 0 else float(wrap_angle(axis_angle + np.pi))
        mean_bearing = resultant(partner_bearing[in_phase])[1]
        out[phase] = dict(dirc_pred_deg=float(np.degrees(predicted_bearing)), dirc_emp_deg=float(np.degrees(mean_bearing)),
                          dirc_delta_deg=float(np.degrees(abs(wrap_angle(mean_bearing - predicted_bearing)))),
                          dirc_side=float(np.mean(sign * (axis @ next_partner_direction[:, in_phase]) > 0)))
    return out
