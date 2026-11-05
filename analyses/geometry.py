import numpy as np
from dlds_release.data import dyadic, frames, paths
from dlds_release.methods import angles, curves, nulls, operators

SCALAR_EDGES = np.arange(200, 776, 25)
GATE_EDGES = np.arange(100, 521, 20)
OCTANTS = ("behind", "behind-right", "right", "ahead-right", "ahead", "ahead-left", "left", "behind-left")  # from -180 deg
MIN_BIN_FRAMES, N_STRENGTH_BINS = 200, 8
RADIUS_STEP_PX, RADIUS_MIN_BIN_FRAMES, NEAR_PX, MAX_RADIUS_PX = 10, 100, 100, 880
N_DISPLAY_FRAMES, N_HISTOGRAM_BINS = 40000, 70  # frames drawn per scatter (display only); bins of the level-form histograms


def row_results(dictionary, all_coefficients, transitions, mean_pose_direction):
    states, next_states, mask, separation = transitions.X, transitions.X_next, transitions.mask, transitions.separation
    n_distances = dyadic.DIST.stop - dyadic.DIST.start
    uniform_distances = np.ones(n_distances) / np.sqrt(n_distances)
    rows, scalars, level_forms, tests, histograms = {}, {}, {}, {}, {}
    for operator_number, (row_name, row_slice) in dyadic.GEOMETRY_ROWS.items():
        key = f"f_{operator_number}"
        output_rows = dictionary[dyadic.index(operator_number)][row_slice, dyadic.INPUT]
        coefficients = all_coefficients[dyadic.index(operator_number)]
        output_direction, singular_values, input_direction = operators.output_row_svd(output_rows, mean_pose_direction)
        rows[key] = dict(op=operator_number, rows=row_name,
                         output_share=operators.output_share(output_rows, coefficients, states[dyadic.INPUT], mask),
                         angle_vs_mean_pose=angles.line_angle(input_direction[dyadic.SELF], mean_pose_direction),
                         angle_vd_uniform=angles.line_angle(input_direction[dyadic.DIST], uniform_distances))
        if row_name == "DIST":
            rows[key]["angle_u_uniform"] = angles.line_angle(output_direction, uniform_distances)
        else:
            rows[key]["u_angle_deg"] = float(angles.direction_deg(output_direction))
        pose_scalar, distance_scalar = operators.pose_distance_scalars(input_direction, states[dyadic.INPUT], dyadic.SELF.stop)
        active = mask & (coefficients != 0)
        quartiles = lambda values: np.quantile(values, [0.25, 0.5, 0.75]).tolist()
        scalar_quartiles = {scalar_name: curves.binned(values, separation, SCALAR_EDGES, mask, quartiles, MIN_BIN_FRAMES, [None] * 3)
                            for scalar_name, values in (("z", pose_scalar), ("s", distance_scalar))}
        median_pose_scalar = np.array([bin_quartiles[1] for bin_quartiles in scalar_quartiles["z"] if bin_quartiles[1] is not None])
        scalars[key] = dict(**operators.scalar_signs(input_direction, coefficients, states[dyadic.INPUT], mask, dyadic.SELF.stop),
                            **scalar_quartiles, z_range_over_mean=float(np.ptp(median_pose_scalar) / median_pose_scalar.mean()),
                            r_s_separation=float(np.corrcoef(distance_scalar[mask], separation[mask])[0, 1]))
        drive, response = singular_values[0] * (input_direction @ states[dyadic.INPUT]), output_direction @ next_states[row_slice]
        pooled_r, scaled_drive, responses = operators.level_form(coefficients, drive, response, mask, transitions.bounds)
        null = nulls.circular_shift(lambda shifted_coefficients: operators.level_form(shifted_coefficients, drive, response, mask,
                                                                                      transitions.bounds)[0],
                                    coefficients, transitions.bounds)
        level_forms[key] = dict(n_frames=int(scaled_drive.size), pooled_r=pooled_r)
        tests[key] = dict(pooled=nulls.report(pooled_r, null, "pooled Pearson r", "c_k, per session"))
        axis_sign = -1.0 if row_name == "DIST" else 1.0  
        display_drive, display_response = axis_sign * scaled_drive, axis_sign * responses
        drive_edges, response_edges = (np.linspace(*np.percentile(values, [0.1, 99.9]), N_HISTOGRAM_BINS + 1)
                                       for values in (display_drive, display_response))
        histogram = np.histogram2d(display_drive, display_response, bins=[drive_edges, response_edges])[0]
        histograms[key] = dict(flip=axis_sign, hist=histogram.T.tolist(), xedges=drive_edges.tolist(), yedges=response_edges.tolist(),
                               line=[float(value) for value in np.polyfit(display_drive, display_response, 1)])
        print(f"{key} ({row_name} {output_rows.shape[0]}x{output_rows.shape[1]}): output share {rows[key]['output_share']:.4f}; "
              f"v_s to mean pose {rows[key]['angle_vs_mean_pose']:.1f} deg, v_d to uniform {rows[key]['angle_vd_uniform']:.1f} deg; "
              f"z + s > 0 on {scalars[key]['zs_pos']:.5f} of {active.sum():,}; r(s, separation) {scalars[key]['r_s_separation']:.3f}; "
              f"level form r {pooled_r:.3f} pooled (p {tests[key]['pooled']['p']:.4f})")
    return rows, scalars, level_forms, tests, histograms


def gate_results(all_coefficients, transitions, intruder_positions, rng):
    mask, separation = transitions.mask, transitions.separation
    gate_coefficients = all_coefficients[dyadic.index(4)]
    gate_open = gate_coefficients != 0
    octant = np.floor(((angles.direction_deg(intruder_positions) + 180 + 22.5) % 360) / 45).astype(int)
    p_open = np.array([curves.binned(gate_open, separation, GATE_EDGES, mask & (octant == octant_index), np.mean, MIN_BIN_FRAMES, np.nan)
                       for octant_index in range(len(OCTANTS))], float).T
    bin_counts = np.array([curves.binned(gate_open, separation, GATE_EDGES, mask & (octant == octant_index), len)
                           for octant_index in range(len(OCTANTS))], float).T
    p_open_all = np.array(curves.binned(gate_open, separation, GATE_EDGES, mask))
    p_open_overall = np.nansum(bin_counts * p_open) / np.nansum(bin_counts[~np.isnan(p_open)])
    bearing_share = float(np.nansum(bin_counts * (p_open - np.nanmean(p_open, 1, keepdims=True)) ** 2)
                          / np.nansum(bin_counts * (p_open - p_open_overall) ** 2))
    centroid_distance = np.hypot(intruder_positions[:, 0], intruder_positions[:, 1])
    open_frames = mask & gate_open
    distance_edges = np.arange(0, MAX_RADIUS_PX, RADIUS_STEP_PX)
    p_open_by_distance = np.array(curves.binned(gate_open, centroid_distance, distance_edges, mask, np.mean, RADIUS_MIN_BIN_FRAMES + 1, np.nan))
    radius = curves.crossing(distance_edges[:-1] + RADIUS_STEP_PX / 2, np.nan_to_num(p_open_by_distance))
    open_indices = np.flatnonzero(open_frames)
    display_frames = np.sort(rng.choice(open_indices, min(N_DISPLAY_FRAMES, open_indices.size), replace=False))
    masked_abs_gate, masked_labels, masked_separation = np.abs(gate_coefficients[mask]), transitions.labels[mask], separation[mask]
    social = masked_labels != dyadic.OTHER
    strength_edges = np.quantile(masked_abs_gate[masked_abs_gate > 0], np.linspace(0, 1, N_STRENGTH_BINS + 1))
    strength_edges[-1] += 1e-9
    strength_bins = [masked_abs_gate == 0] + [(masked_abs_gate > 0) & (masked_abs_gate >= strength_edges[i]) & (masked_abs_gate < strength_edges[i + 1])
                                              for i in range(N_STRENGTH_BINS)]
    gate = dict(p=np.where(np.isnan(p_open), None, p_open.round(5)).tolist(), n=bin_counts.astype(int).tolist(), bearing_share=bearing_share,
                half_separation=curves.crossing((GATE_EDGES[:-1] + GATE_EDGES[1:]) / 2, p_open_all), n_on=int(open_frames.sum()), radius=radius,
                inside_radius=float(np.mean(centroid_distance[open_frames] < radius)),
                on_within_near=float(np.mean(gate_open[mask & (centroid_distance < NEAR_PX)])),
                social_near=float(np.mean(masked_abs_gate[social] == 0)), other_far=float(np.mean(masked_labels[masked_abs_gate > 0] == dyadic.OTHER)),
                strength_edges=strength_edges.tolist(),
                strength_bins=[dict(n=int(in_bin.sum()), social=float(social[in_bin].mean()), median_separation=float(np.median(masked_separation[in_bin])),
                                    label_shares=[float(np.mean(masked_labels[in_bin] == label)) for label in range(len(dyadic.LABELS))])
                               for in_bin in strength_bins])
    print(f"gate: P(c_4 != 0) = 0.5 at {gate['half_separation']:.0f} px separation and {radius:.0f} px centroid distance "
          f"({gate['inside_radius']:.3f} of the {open_frames.sum():,} active frames inside; within {NEAR_PX} px {gate['on_within_near']:.4f} active); "
          f"social frames with c_4 = 0 {gate['social_near']:.3f}, 'other' among c_4 != 0 {gate['other_far']:.3f}")
    return gate, intruder_positions[display_frames].round(1).tolist()


def compass_results(dictionary, all_coefficients, transitions, intruder_positions, rng):
    mask, states = transitions.mask, transitions.X
    f11_coefficients, f10_coefficients = all_coefficients[dyadic.index(11)], all_coefficients[dyadic.index(10)]
    f11_on, f10_on, f11_sign, f10_sign = f11_coefficients != 0, f10_coefficients != 0, np.sign(f11_coefficients), np.sign(f10_coefficients)
    axes = {operator_number: operators.output_axis(dictionary[dyadic.index(operator_number)][dyadic.DIRC, dyadic.INPUT],
                                                   all_coefficients[dyadic.index(operator_number)], states[dyadic.INPUT], mask)
            for operator_number in (11, 10)}
    dirc_scale_px = dyadic.median_px()[dyadic.DIRC]
    axes_px = {operator_number: (dirc_scale_px * axis / np.linalg.norm(dirc_scale_px * axis)) for operator_number, axis in axes.items()}
    projections = {operator_number: axes[operator_number] @ states[dyadic.DIRC] for operator_number in (11, 10)}
    only_f11, only_f10, both_on = mask & f11_on & ~f10_on, mask & f10_on & ~f11_on, mask & f11_on & f10_on
    either_on = mask & (f11_on | f10_on)
    groups = [("f11+", mask & (f11_sign > 0) & ~f10_on), ("f11-", mask & (f11_sign < 0) & ~f10_on), ("f10+", mask & (f10_sign > 0) & ~f11_on),
              ("f10-", mask & (f10_sign < 0) & ~f11_on), ("f11+f10+", mask & (f11_sign > 0) & (f10_sign > 0)),
              ("f11+f10-", mask & (f11_sign > 0) & (f10_sign < 0)), ("f11-f10+", mask & (f11_sign < 0) & (f10_sign > 0)),
              ("f11-f10-", mask & (f11_sign < 0) & (f10_sign < 0))]
    compass = dict(n=int(either_on.sum()),
                   axes={str(operator_number): dict(angle_deg=float(angles.direction_deg(axis)), angle_px_deg=float(angles.direction_deg(axes_px[operator_number])),
                                                    px=axes_px[operator_number].tolist()) for operator_number, axis in axes.items()},
                   alone_side={"11": float(np.mean(f11_sign[only_f11] * projections[11][only_f11] > 0)),
                               "10": float(np.mean(f10_sign[only_f10] * projections[10][only_f10] > 0))},
                   both_quadrant=float(np.mean((f11_sign[both_on] * projections[11][both_on] > 0) & (f10_sign[both_on] * projections[10][both_on] > 0))),
                   groups=[])
    points = {}
    for group_name, in_group in groups:
        group_frames = np.flatnonzero(in_group)
        display_frames = np.sort(rng.choice(group_frames, min(int(round(N_DISPLAY_FRAMES * group_frames.size / either_on.sum())), group_frames.size),
                                            replace=False))
        compass["groups"].append(dict(name=group_name, n=int(group_frames.size), share=float(group_frames.size / either_on.sum()),
                                      mean=intruder_positions[group_frames].mean(0).tolist()))
        points[group_name] = intruder_positions[display_frames].round(1).tolist()
    print(f"compass: axes u_11 {compass['axes']['11']['angle_deg']:+.1f} deg, u_10 {compass['axes']['10']['angle_deg']:+.1f} deg; "
          f"one active, on its side: f_11 {compass['alone_side']['11']:.3f}, f_10 {compass['alone_side']['10']:.3f}; "
          f"both, in their quadrant {compass['both_quadrant']:.3f}")
    return compass, points


def claims(results, tests):
    operator_keys = ("f_4", "f_11", "f_10")
    for_each_operator = lambda formatter: " / ".join(formatter(key) for key in operator_keys)
    gate, compass = results["gate"], results["compass"]
    return [
        dict(id="geometry.rank_one", claim="each geometry operator's output row is rank one on its active frames",
             value="output share along u_k " + for_each_operator(lambda key: f"{results['rows'][key]['output_share']:.4f}"), test="descriptive"),
        dict(id="geometry.v_s", claim="the SELF part of v_k is the mean pose",
             value="angle " + for_each_operator(lambda key: f"{results['rows'][key]['angle_vs_mean_pose']:.1f}") + " deg", test="descriptive"),
        dict(id="geometry.v_d", claim="the DIST part of v_k weighs the eleven distances evenly",
             value="angle to 1/sqrt(11) " + for_each_operator(lambda key: f"{results['rows'][key]['angle_vd_uniform']:.1f}") + " deg",
             test="descriptive"),
        dict(id="geometry.sign", claim="z_k + s_k > 0 on the active frames",
             value=for_each_operator(lambda key: f"{100 * results['scalars'][key]['zs_pos']:.3f}%") + " (exceptions "
                   + for_each_operator(lambda key: str(results['scalars'][key]['zs_nonpos'])) + ")",
             test="descriptive"),
        dict(id="geometry.scalars", claim="z_k is flat in the separation, s_k grows with it",
             value="z range/mean " + for_each_operator(lambda key: f"{100 * results['scalars'][key]['z_range_over_mean']:.1f}%")
                   + "; r(s, separation) " + for_each_operator(lambda key: f"{results['scalars'][key]['r_s_separation']:.2f}"), test="descriptive"),
        dict(id="geometry.level_form", claim="the output is c_k sigma_k (z_k + s_k) along u_k, frame by frame",
             value="pooled r " + for_each_operator(lambda key: f"{results['level_form'][key]['pooled_r']:.3f}"),
             test=f"circular-shift null of c_k, N {nulls.N_SHIFTS}: p "
                  + for_each_operator(lambda key: nulls.format_p(tests['level_form'][key]['pooled']['p'], nulls.N_SHIFTS))),
        dict(id="geometry.gate_bearing", claim="f_4 opens with the separation, not with the intruder's bearing",
             value=f"bearing share of the variance of P(c_4 != 0) {gate['bearing_share']:.4f}", test="descriptive"),
        dict(id="geometry.gate_radius", claim="f_4 is off when the intruder is close",
             value=f"radius {gate['radius']:.0f} px centroid distance; {100 * gate['inside_radius']:.1f}% of the active frames inside; within "
                   f"{NEAR_PX} px {100 * gate['on_within_near']:.1f}% of frames active", test="descriptive"),
        dict(id="geometry.gate_behaviour", claim="the labelled social behaviours happen with the gate closed",
             value=f"social frames with c_4 = 0 {100 * gate['social_near']:.1f}%; 'other' among c_4 != 0 {100 * gate['other_far']:.1f}%",
             test="descriptive"),
        dict(id="geometry.compass", claim="the signs of c_11 and c_10 select the intruder's side",
             value=f"one active, on the selected side: f_11 {100 * compass['alone_side']['11']:.1f}%, f_10 {100 * compass['alone_side']['10']:.1f}%; "
                   f"both active, in the selected quadrant {100 * compass['both_quadrant']:.1f}%", test="descriptive"),
    ]


def compute():
    transitions = dyadic.transitions()
    dictionary, all_coefficients = dyadic.dictionary(), dyadic.pooled_coefficients()
    intruder_positions = dyadic.intruder_position("input")
    mean_pose_direction = dyadic.mean_pose_direction()
    rng = np.random.default_rng(0)  
    rows, scalars, level_forms, tests, histograms = row_results(dictionary, all_coefficients, transitions, mean_pose_direction)
    gate, f4_points = gate_results(all_coefficients, transitions, intruder_positions, rng)
    compass, compass_points = compass_results(dictionary, all_coefficients, transitions, intruder_positions, rng)
    results = dict(rows=rows, scalars=scalars, level_form=level_forms, gate=gate, compass=compass)
    return dict(
        settings=dict(frames="read quantities on x_t, the next pose on x_{t+1}", threshold=frames.THRESHOLD,
                      n_transitions=int(transitions.mask.sum()), n_shift=nulls.N_SHIFTS, seed=nulls.SHIFT_SEED,
                      min_session=operators.MIN_ACTIVE_FRAMES_PER_SESSION, min_bin=MIN_BIN_FRAMES, scalar_edges=SCALAR_EDGES.tolist(),
                      gate_edges=GATE_EDGES.tolist(), octants=list(OCTANTS), radius_step=RADIUS_STEP_PX, near_px=NEAR_PX,
                      n_strength=N_STRENGTH_BINS),
        results=results, tests=dict(level_form=tests), claims=claims(results, dict(level_form=tests)),
        display=dict(f4_points=f4_points, compass_points=compass_points, level_form=histograms))


def main():
    paths.write_result("dyadic/geometry", compute())


if __name__ == "__main__":
    main()
