from types import SimpleNamespace
import numpy as np
from dlds_release.data import calms21, dyadic, frames, paths
from dlds_release.methods import configuration, events

INVESTIGATION_HALF_WINDOW = 30  # +-1 s
EXAMPLE_MOUNT_BOUT = (1, 4147, 4635)  
PULSE_PHASE_POINTS = np.linspace(0, 1, 41)  
FLEE_WINDOW_AFTER_PEAK = 8  
MAX_CROSSING_LAG_S, TRANSITIONS_SKIPPED_BEFORE_PEAK = 0.1, 2


def bout_windows(transitions, all_coefficients, behaviour, operator_number, half_window, intruder_bearing):
    bout_list, windows = [], {}
    for _, session_id, session_slice in frames.sessions(transitions):
        session_coefficients = all_coefficients[:, session_slice]
        session_labels, session_mask = transitions.labels[session_slice], transitions.mask[session_slice]
        gate_coefficients = session_coefficients[dyadic.index(4)]
        for onset, offset in events.bouts(session_labels, behaviour, session_mask):
            bout_list.append(dict(session=session_id, onset=int(onset), offset=int(offset),
                                  side=0 if operator_number else events.majority_side(intruder_bearing[session_slice], onset, offset),
                                  gate=events.gate(gate_coefficients, onset, offset),
                                  first_on=events.first_on(session_coefficients[dyadic.index(operator_number)], gate_coefficients, onset, offset)
                                  if operator_number else None))
            for edge, centre in (("on", onset), ("off", offset)):
                traces = dict(a4=np.abs(events.window(gate_coefficients, centre, half_window)))
                traces.update(dict(c=events.window(session_coefficients[dyadic.index(operator_number)], centre, half_window)) if operator_number
                              else dict(c2=events.window(session_coefficients[dyadic.index(2)], centre, half_window),
                                        c6=events.window(session_coefficients[dyadic.index(6)], centre, half_window)))
                for trace_name, trace in traces.items():
                    windows.setdefault((edge, trace_name), []).append(trace)
    return bout_list, {name: np.array(trace_list) for name, trace_list in windows.items()}


def gate_summary(gate_timings):
    return dict(close=events.median_iqr([timing["close"] for timing in gate_timings]),
                reopen=events.median_iqr([timing["reopen"] for timing in gate_timings]),
                closed_all=float(np.mean([timing["closed_all"] for timing in gate_timings])))


def around(windows, half_window, operator_number):
    lag_s = np.arange(-half_window, half_window) / events.FPS
    summary = {}
    for edge in ("on", "off"):
        abs_gate = windows[(edge, "a4")]
        summary[edge] = dict(a4=events.average(abs_gate), closed=np.mean(abs_gate == 0, 0).round(4).tolist(),
                             closed_at_zero=float(np.mean(abs_gate[:, half_window] == 0)))
        if operator_number:
            operator_traces = windows[(edge, "c")]
            mean_trace = operator_traces.mean(0)
            summary[edge].update(c=events.average(operator_traces), active=np.mean(operator_traces > 0, 0).round(4).tolist(),
                                 peak_s=float(lag_s[mean_trace.argmax()]), peak=float(mean_trace.max()))
    return summary


def by_side(transitions, all_coefficients, bout_list, windows):
    sides, out = np.array([bout["side"] for bout in bout_list]), {}
    for side, side_name in ((1, "left"), (-1, "right")):
        on_side = sides == side
        bout_frames = np.concatenate([transitions.bounds[transitions.sids.index(bout["session"])] + np.arange(bout["onset"], bout["offset"])
                                      for bout, selected in zip(bout_list, on_side) if selected])
        f2_coefficients, f6_coefficients = all_coefficients[dyadic.index(2), bout_frames], all_coefficients[dyadic.index(6), bout_frames]
        side_result = dict(n=int(on_side.sum()), f2_pos=float(np.mean(f2_coefficients > 0)), f6_pos=float(np.mean(f6_coefficients > 0)))
        for edge in ("on", "off"):
            side_result[edge] = dict(c2=events.average(windows[(edge, "c2")][on_side]), c6=events.average(windows[(edge, "c6")][on_side]),
                                     a4=events.average(windows[(edge, "a4")][on_side]))
        out[side_name] = side_result
        print(f"investigation, intruder on the {side_name}: {side_result['n']} bouts; f_2+ {side_result['f2_pos']:.3f}, "
              f"f_6+ {side_result['f6_pos']:.3f}")
    return out


def bout_results(transitions, all_coefficients):
    intruder_bearing, out = dyadic.intruder_bearing(), {}
    for behaviour, operator_number in ((dyadic.MOUNT, 9), (dyadic.ATTACK, 15), (dyadic.INVESTIGATION, None)):
        half_window = events.BOUT_MARGIN if operator_number else INVESTIGATION_HALF_WINDOW
        bout_list, windows = bout_windows(transitions, all_coefficients, behaviour, operator_number, half_window, intruder_bearing)
        summary = dict(code=behaviour, n=len(bout_list), sessions=len({bout["session"] for bout in bout_list}),
                       gate=gate_summary([bout["gate"] for bout in bout_list]), **around(windows, half_window, operator_number))
        if operator_number:
            summary.update(op=operator_number, first_on=events.median_iqr([bout["first_on"] for bout in bout_list]))
            print(f"{dyadic.LABELS[behaviour]}: {summary['n']} bouts; closed at onset {summary['on']['closed_at_zero']:.2f}; closing "
                  f"{summary['gate']['close']['median']:+.2f} s, reopening {summary['gate']['reopen']['median']:+.2f} s; first f_{operator_number}+ "
                  f"{summary['first_on']['median']:+.2f} s; c peak {summary['on']['peak_s']:+.2f} / {summary['off']['peak_s']:+.2f} s")
        else:
            summary["sides"] = by_side(transitions, all_coefficients, bout_list, windows)
        out[dyadic.LABELS[behaviour]] = summary
    return out


def example(transitions, all_coefficients, fold):
    session_id, first_frame, end_frame = EXAMPLE_MOUNT_BOUT
    session_index = transitions.sids.index(session_id)
    example_slice = slice(transitions.bounds[session_index] + first_frame - 1, transitions.bounds[session_index] + end_frame - 1)
    assert transitions.mask[example_slice].all(), "the example bout lies outside the mask"
    f9_coefficients, example_fold = all_coefficients[dyadic.index(9), example_slice], fold[example_slice]
    return dict(session=session_id, frames=[first_frame, end_frame], c9=f9_coefficients.round(5).tolist(), fold=example_fold.round(3).tolist(),
                r=float(np.corrcoef(f9_coefficients, example_fold)[0, 1]),
                mount_share=float(np.mean(transitions.labels[example_slice] == dyadic.MOUNT)))


def pulse_results(transitions, all_coefficients, fold, kinematics, near):
    traces = {name: [] for name in ("c9", "fold", "neck", "tail")}
    per_pulse = []
    for _, session_id, session_slice in frames.sessions(transitions):
        f9_coefficients, session_kinematics, session_fold = all_coefficients[dyadic.index(9), session_slice], kinematics[session_id], fold[session_slice]
        for start, peak, end in events.pulses(f9_coefficients, near[session_slice]):
            for name, series in (("c9", f9_coefficients), ("fold", session_fold), ("neck", session_kinematics.neck - session_kinematics.neck[start]),
                                 ("tail", session_kinematics.tail - session_kinematics.tail[start])):
                traces[name].append(events.on_landmarks(series, (start, peak, end), PULSE_PHASE_POINTS))
            per_pulse.append(dict(session=session_id, dur=(end - start) / events.FPS, rise=session_fold[peak] - session_fold[start],
                                  fall=session_fold[peak] - session_fold[end], neck=session_kinematics.neck[peak] - session_kinematics.neck[start],
                                  tail=session_kinematics.tail[peak] - session_kinematics.tail[start]))
    traces = {name: np.array(trace_list) for name, trace_list in traces.items()}
    per_pulse_arrays = {name: np.array([pulse[name] for pulse in per_pulse]) for name in per_pulse[0]}
    summary = dict(n=len(per_pulse), sessions=len(set(per_pulse_arrays["session"].tolist())), phase=PULSE_PHASE_POINTS.tolist(),
                   **{name: events.average(trace_list, 5) for name, trace_list in traces.items()},
                   peak_phase=float(PULSE_PHASE_POINTS[traces["c9"].mean(0).argmax()]), duration_median=float(np.median(per_pulse_arrays["dur"])),
                   fold_rises=float(np.mean(per_pulse_arrays["rise"] > 0)), fold_falls=float(np.mean(per_pulse_arrays["fall"] > 0)),
                   neck_back=float(np.mean(per_pulse_arrays["neck"] < 0)), tail_forward=float(np.mean(per_pulse_arrays["tail"] > 0)))
    print(f"pulses: {summary['n']}, median {summary['duration_median']:.2f} s; neck back {summary['neck_back']:.2f}, "
          f"tail forward {summary['tail_forward']:.2f}")
    return summary


def events_within(transitions, all_coefficients, kinematics, allowed_of):
    traces = {name: [] for name in ("c15", "distance", "chase", "flee")}
    event_rows = []
    for _, session_id, session_slice in frames.sessions(transitions):
        session_kinematics, f15_coefficients = kinematics[session_id], all_coefficients[dyadic.index(15), session_slice]
        usable = transitions.mask[session_slice] & np.isfinite(session_kinematics.chase) & np.isfinite(session_kinematics.flee)
        for start, end, peak in events.events(f15_coefficients, allowed_of(session_slice) & usable, usable):
            peak_window = slice(peak - events.EVENT_HALF_WINDOW, peak + events.EVENT_HALF_WINDOW + 1)
            for name, series in (("c15", f15_coefficients), ("distance", session_kinematics.distance), ("chase", session_kinematics.chase),
                                 ("flee", session_kinematics.flee)):
                traces[name].append(series[peak_window])
            event_rows.append(dict(session=session_id, frame=int(peak + 1), c15=float(f15_coefficients[peak]),
                                   distance=float(session_kinematics.distance[peak]), chase=float(session_kinematics.chase[peak]),
                                   flee=float(session_kinematics.flee[peak])))
    return {name: np.array(trace_list) for name, trace_list in traces.items()}, event_rows


def speed_crossing(lag_s, mean_chase, mean_flee):
    chase_minus_flee = mean_chase - mean_flee
    last_crossing = np.flatnonzero((mean_chase[:-1] >= mean_flee[:-1]) & (mean_chase[1:] < mean_flee[1:]) & (lag_s[:-1] < MAX_CROSSING_LAG_S))[-1]
    return float(lag_s[last_crossing] + (lag_s[last_crossing + 1] - lag_s[last_crossing]) * chase_minus_flee[last_crossing]
                 / (chase_minus_flee[last_crossing] - chase_minus_flee[last_crossing + 1]))


def event_results(transitions, all_coefficients, kinematics):
    traces, event_rows = events_within(transitions, all_coefficients, kinematics,
                                       lambda session_slice: transitions.labels[session_slice] == dyadic.ATTACK)
    half_window = events.EVENT_HALF_WINDOW
    lag_s = np.arange(-half_window, half_window + 1) / events.FPS
    mean_chase, mean_flee = traces["chase"].mean(0), traces["flee"].mean(0)
    # how closely each event follows the mean 
    for event_row, flee_minus_chase, distance_trace in zip(event_rows, traces["flee"] - traces["chase"], traces["distance"]):
        event_row["match"] = float(np.corrcoef(flee_minus_chase, mean_flee - mean_chase)[0, 1])
        event_row["closest_lag"] = int(np.argmin(distance_trace) - half_window)
    flee_during_attack = np.concatenate([kinematics[session_id].flee for session_id in transitions.sids])[
        transitions.mask & (transitions.labels == dyadic.ATTACK)]
    before_peak = slice(None, half_window - TRANSITIONS_SKIPPED_BEFORE_PEAK)
    summary = dict(n=len(event_rows), sessions=len({row["session"] for row in event_rows}), lag=lag_s.tolist(),
                   **{name: events.average(trace_list, 5) for name, trace_list in traces.items()},
                   cross_s=speed_crossing(lag_s, mean_chase, mean_flee), flee_max=float(mean_flee.max()), flee_max_s=float(lag_s[mean_flee.argmax()]),
                   chase_before_range=[float(mean_chase[before_peak].min()), float(mean_chase[before_peak].max())],
                   flee_before_range=[float(mean_flee[before_peak].min()), float(mean_flee[before_peak].max())],
                   flees_after=float(np.mean(traces["flee"][:, half_window + 1:half_window + 1 + FLEE_WINDOW_AFTER_PEAK].mean(1) > 0)),
                   flee_attack_mean=float(np.nanmean(flee_during_attack)), list=event_rows)
    print(f"events in attack: {summary['n']}; speeds cross {summary['cross_s']:+.3f} s; intruder flees after the peak in {summary['flees_after']:.2f}")
    return summary


def pulses_events(transitions, all_coefficients, action_prediction):
    f9_predicted_change = np.asarray(action_prediction["results"]["operators"]["f_9"]["d_pred"])
    mean_state = np.asarray(action_prediction["display"]["xbar"])
    fold = f9_predicted_change @ (transitions.X_next[dyadic.SELF] - mean_state[:, None]) 
    kinematics = {session_id: SimpleNamespace(**{name: series[1:n_transitions + 1] for name, series in configuration.kinematics(
                      *dyadic.animals(session_id), calms21.NECK, calms21.HIPS, calms21.TAIL).items()})
                  for session_id, n_transitions in zip(transitions.sids, transitions.n)}  # on t + 1
    return dict(example=example(transitions, all_coefficients, fold),
                pulses=pulse_results(transitions, all_coefficients, fold, kinematics, dyadic.near(all_coefficients)),
                events=event_results(transitions, all_coefficients, kinematics))


def claims(results):
    mount, attack, investigation = results["bouts"]["mount"], results["bouts"]["attack"], results["bouts"]["investigation"]
    pulse_summary, event_summary = results["pulses"], results["events"]
    gate_text = lambda bout_summary: (f"{bout_summary['n']} bouts: gate closed at the onset in {100 * bout_summary['on']['closed_at_zero']:.0f}%, "
                                      f"closes {bout_summary['gate']['close']['median']:+.2f} s, reopens {bout_summary['gate']['reopen']['median']:+.2f} s")
    return [
        dict(id="timecourse.gate", claim="the distance gate f_4 closes before the social bouts and reopens after them",
             value=f"mount {gate_text(mount)}; attack {gate_text(attack)}; investigation {gate_text(investigation)}", test="descriptive"),
        dict(id="timecourse.first_on", claim="f_9+ (mount) and f_15+ (attack) switch on after the gate closes",
             value=f"from the bout onset (medians): mount, gate closes {mount['gate']['close']['median']:+.2f} s, first f_9+ "
                   f"{mount['first_on']['median']:+.2f} s; attack, gate closes {attack['gate']['close']['median']:+.2f} s, "
                   f"first f_15+ {attack['first_on']['median']:+.2f} s",
             test="descriptive"),
        dict(id="timecourse.investigation_side", claim="during investigation the two bends f_2+ and f_6+ split by the side the intruder is on",
             value=f"intruder on the left: f_2+ {100 * investigation['sides']['left']['f2_pos']:.0f}%, "
                   f"f_6+ {100 * investigation['sides']['left']['f6_pos']:.0f}%; on the right: f_2+ {100 * investigation['sides']['right']['f2_pos']:.0f}%, "
                   f"f_6+ {100 * investigation['sides']['right']['f6_pos']:.0f}% of bout frames",
             test="descriptive"),
        dict(id="timecourse.pulses", claim="c_9 pulses are body folds: the neck moves back and the tail base forward",
             value=f"{pulse_summary['n']} pulses, median {pulse_summary['duration_median']:.2f} s; neck back in {100 * pulse_summary['neck_back']:.0f}%, "
                   f"tail forward in {100 * pulse_summary['tail_forward']:.0f}%", test="descriptive"),
        dict(id="timecourse.events", claim="an f_15+ event peaks as the resident closes in and the intruder flees",
             value=f"{event_summary['n']} events; speeds cross {event_summary['cross_s']:+.2f} s; the intruder moves away after the peak in "
                   f"{100 * event_summary['flees_after']:.0f}%",
             test="descriptive"),
    ]


def compute():
    transitions = dyadic.transitions()
    all_coefficients = dyadic.pooled_coefficients()
    action_prediction = paths.read_result("dyadic/action_prediction")
    results = dict(mean_c={operator_number: float(all_coefficients[dyadic.index(operator_number)][transitions.mask].mean())
                           for operator_number in (2, 6, 9, 15)},
                   bouts=bout_results(transitions, all_coefficients), **pulses_events(transitions, all_coefficients, action_prediction))
    return dict(
        settings=dict(frames="labels, poses and keypoints on x_{t+1}", threshold=frames.THRESHOLD, fps=events.FPS,
                      min_bout=events.MIN_BOUT_TRANSITIONS, margin=events.BOUT_MARGIN, half_e=INVESTIGATION_HALF_WINDOW,
                      lookback=events.GATE_LOOKBACK, prominence=events.PEAK_PROMINENCE, peak_distance=events.MIN_PEAK_SEPARATION,
                      pulse_s=list(events.PULSE_DURATION_SECONDS), min_peak=events.MIN_PEAK_HEIGHT, event_half=events.EVENT_HALF_WINDOW,
                      example=list(EXAMPLE_MOUNT_BOUT)),
        results=results, claims=claims(results))


def main():
    paths.write_result("dyadic/timecourse", compute())


if __name__ == "__main__":
    main()
