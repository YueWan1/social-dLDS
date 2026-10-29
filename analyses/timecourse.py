"""Analysis: how the operators unfold in time around the labelled behaviours: the distance gate f_4 around attack, mount and
investigation bouts, the c_9 pulses of mount, and the f_15+ events of attack with the two animals' speeds (timecourse.py,
configuration.kinematics).

  bouts         every maximal run of one label of at least timecourse.MIN_BOUT transitions whose +-MARGIN window is in the session and
                present: c_9 (mount), c_15 (attack) and |c_4| around the onset and the offset, mean and s.e.m. over bouts, the share of
                bouts with the coefficient positive and with c_4 = 0 at each lag, the peak of the mean curve; the gate around each bout
                (when it closes before the onset, reopens after the offset, the share of bout transitions with it closed); the first
                f_9+ / f_15+ after the gate closes.  Investigation, split by the side the intruder is on during most of the bout: c_2,
                c_6 and |c_4| around the onset and offset (+-HALF_E), and the in-bout means and phase shares of c_2 and c_6
  example       one mount bout (EXAMPLE): c_9 and the resident's pose along u_9, u_9 . (x_{t+1} - x_bar), and their r
  pulses        the c_9 pulses on the near frames (c_4 = 0), trough to trough, with the peak at the middle of a landmark axis: c_9, the
                pose along u_9, and the neck and tail base along the resident's body axis from the pulse start; duration, the share of
                pulses in which the pose rises and falls, the neck moves back and the tail forward, their mount share against the near
                frames, and the hip midpoint relative to the intruder over the pulses entirely in mount
  events        the f_15+ events inside attack bouts (peak c_15 >= MIN_PEAK), +-EVENT_HALF around the peak: the resident's chase and the
                intruder's flee speed along the line joining their body centres, and their distance; where the speeds cross (the
                closest approach), the speeds before and after, the share of events in which the intruder moves away after the peak,
                and the list of events (to choose video examples); the same events on all near frames with their attack share
u_9 and x_bar are those of the action prediction of f_9 (out/analyses/action_prediction.json; run analyses/action_prediction.py
first).  Frames: present transitions; labels, poses and keypoints (sigma 1) on the produced frame.  All results are descriptive.
Writes out/analyses/timecourse.json (settings, results, claims).
"""

import numpy as np

from dlds_release.data import dyadic as dy, frames, paths
from dlds_release.methods import configuration as cf, timecourse as tc

HALF_E = 30  # investigation windows +-1 s
EXAMPLE = (1, 4147, 4635)  # session, first and last + 1 video frame of the example mount bout
PH = np.linspace(0, 1, 41)  # the landmark axis of a pulse
PRE, POST = 8, 8  # transitions before and after an event's peak over which speeds are averaged


def median_iqr(v):
    v = np.asarray([x for x in v if x is not None])
    return dict(n=int(v.size), median=float(np.median(v)), q1=float(np.percentile(v, 25)), q3=float(np.percentile(v, 75)))


def bout_windows(tr, C, b, m, half, bearing):
    """every bout of label b: its gate, the first f_m+ after the gate closes (mount, attack) or the side the intruder is on
    (investigation, m None), and the windows of |c_4| and c_m (or c_2 and c_6) around its onset and offset"""
    ev, W = [], {}
    for i, sid, sl in tc.sessions(tr):
        c, lab, pres = C[:, sl], tr.labels[sl], tr.present[sl]
        for a, e in tc.bouts(lab, pres, b):
            ev.append(dict(session=sid, onset=int(a), offset=int(e), side=0 if m else tc.majority_side(bearing[sl], a, e),
                           gate=tc.gate(c[3], a, e), first_on=tc.first_on_after_close(c[m - 1], c[3], a, e) if m else None))
            for key, t0 in (("on", a), ("off", e)):
                rows = dict(a4=np.abs(tc.window(c[3], t0, half)))
                rows.update(dict(c=tc.window(c[m - 1], t0, half)) if m else dict(c2=tc.window(c[1], t0, half), c6=tc.window(c[5], t0, half)))
                for k, v in rows.items():
                    W.setdefault((key, k), []).append(v)
    return ev, {k: np.array(v) for k, v in W.items()}


def gate_summary(G):
    """the gate over the bouts: when it closes before the onset and reopens after the offset, how much of each bout it is closed"""
    return dict(close=median_iqr([g["close"] for g in G]), already_closed=int(sum(g["close"] is None for g in G)),
                reopen=median_iqr([g["reopen"] for g in G]), still_closed=int(sum(g["reopen"] is None for g in G)),
                closed_share=float(np.mean([g["closed_share"] for g in G])), closed_all=float(np.mean([g["closed_all"] for g in G])),
                reopenings_per_s=float(np.mean([g["reopenings_per_s"] for g in G])))


def around(W, half, m):
    """around the onset and the offset: the mean |c_4| and the share of bouts with c_4 = 0 at each lag; with m, the mean c_m, the
    share with c_m > 0 and the peak of the mean curve"""
    lag = tc.lags_s(half)
    res = {}
    for key in ("on", "off"):
        A4 = W[(key, "a4")]
        res[key] = dict(a4=tc.average(A4), closed=np.mean(A4 == 0, 0).round(4).tolist(), closed_at_zero=float(np.mean(A4[:, half] == 0)))
        if m:
            Ck = W[(key, "c")]
            mc = Ck.mean(0)
            res[key].update(c=tc.average(Ck), active=np.mean(Ck > 0, 0).round(4).tolist(), peak_s=float(lag[mc.argmax()]), peak=float(mc.max()))
    return res


def by_side(tr, C, ev, W, lens):
    """investigation bouts by the side the intruder is on during most of the bout: c_2, c_6 and |c_4| around the onset and the offset,
    and the in-bout means and phase shares of c_2 and c_6"""
    sides, out = np.array([x["side"] for x in ev]), {}
    for side, tag in ((1, "left"), (-1, "right")):
        k = sides == side
        inb = [tr.bounds[tr.sids.index(x["session"])] + np.arange(x["onset"], x["offset"]) for x, s in zip(ev, k) if s]
        c2, c6 = C[1, np.concatenate(inb)], C[5, np.concatenate(inb)]
        e_side = dict(n=int(k.sum()), median_s=float(np.median(lens[k]) / tc.FPS), c2=float(c2.mean()), c6=float(c6.mean()),
                      f2_pos=float(np.mean(c2 > 0)), f2_neg=float(np.mean(c2 < 0)), f6_pos=float(np.mean(c6 > 0)), f6_neg=float(np.mean(c6 < 0)))
        for key in ("on", "off"):
            e_side[key] = dict(c2=tc.average(W[(key, "c2")][k]), c6=tc.average(W[(key, "c6")][k]), a4=tc.average(W[(key, "a4")][k]))
        out[tag] = e_side
        print(f"investigation, intruder on the {tag}: {e_side['n']} bouts; c_2 {e_side['c2']:.4f}, c_6 {e_side['c6']:.4f}; "
              f"f_2+ {e_side['f2_pos']:.3f}, f_6+ {e_side['f6_pos']:.3f}")
    return out


def bouts(tr, C):
    """mount (c_9), attack (c_15) and investigation (c_2, c_6, by side) bouts, each with the gate f_4"""
    bearing, out = dy.intruder_bearing(), {}
    for b, m in ((dy.MOUNT, 9), (dy.ATTACK, 15), (dy.INVESTIGATION, None)):
        half = tc.MARGIN if m else HALF_E
        ev, W = bout_windows(tr, C, b, m, half, bearing)
        lens = np.array([x["offset"] - x["onset"] for x in ev])
        res = dict(code=b, n=len(ev), sessions=len({x["session"] for x in ev}), median_s=float(np.median(lens) / tc.FPS),
                   iqr_s=[float(np.percentile(lens, q) / tc.FPS) for q in (25, 75)], gate=gate_summary([x["gate"] for x in ev]),
                   **around(W, half, m))
        if m:
            res.update(op=m, first_on=median_iqr([x["first_on"] for x in ev]),
                       first_on_before_onset=float(np.mean([x["first_on"] < 0 for x in ev if x["first_on"] is not None])),
                       first_on_none=int(sum(x["first_on"] is None for x in ev)))
            print(f"{dy.LABELS[b]}: {res['n']} bouts; closed at onset {res['on']['closed_at_zero']:.2f}; closing "
                  f"{res['gate']['close']['median']:+.2f} s, reopening {res['gate']['reopen']['median']:+.2f} s; first f_{m}+ "
                  f"{res['first_on']['median']:+.2f} s; c peak {res['on']['peak_s']:+.2f} / {res['off']['peak_s']:+.2f} s")
        else:
            res["sides"] = by_side(tr, C, ev, W, lens)
        out[dy.LABELS[b]] = res
    return out


def example(tr, C, fold):
    """one mount bout (EXAMPLE): c_9 and the pose along u_9, and their r"""
    sid, f0, f1 = EXAMPLE
    i = tr.sids.index(sid)
    sl = slice(tr.bounds[i] + f0 - 1, tr.bounds[i] + f1 - 1)
    c9, fo = C[8, sl], fold[sl]
    return dict(session=sid, frames=[f0, f1], c9=c9.round(5).tolist(), fold=fo.round(3).tolist(), r=float(np.corrcoef(c9, fo)[0, 1]),
                mount_share=float(np.mean(tr.labels[sl] == dy.MOUNT)), present=bool(tr.present[sl].all()))


def pulses(tr, C, fold, kin, near):
    """the c_9 pulses on the near frames on a landmark axis (trough, peak, trough): c_9, the pose along u_9, the neck and tail base
    along the body axis; per pulse its duration, the rise and fall of the pose, the moves of neck and tail, its mount share"""
    R = {k: [] for k in ("c9", "fold", "neck", "tail")}
    per = []
    for i, sid, sl in tc.sessions(tr):
        c, kq, lab, fo = C[8, sl], kin[sid], tr.labels[sl], fold[sl]
        for a, p, b in tc.pulses(c, near[sl]):
            ph = tc.landmark_phase(a, p, b)
            for k, v in (("c9", c), ("fold", fo), ("neck", kq.neck - kq.neck[a]), ("tail", kq.tail - kq.tail[a])):
                R[k].append(np.interp(PH, ph, v[a:b + 1]))
            per.append(dict(session=sid, dur=(b - a) / tc.FPS, rise=fo[p] - fo[a], fall=fo[p] - fo[b], neck=kq.neck[p] - kq.neck[a],
                            tail=kq.tail[p] - kq.tail[a], mount=float(np.mean(lab[a:b + 1] == dy.MOUNT)),
                            hips=kq.hips_on_intruder[p] - kq.hips_on_intruder[a]))
    R = {k: np.array(v) for k, v in R.items()}
    g = {k: np.array([q[k] for q in per]) for k in per[0]}
    in_mount = g["mount"] == 1
    base = float(np.mean(tr.labels[near] == dy.MOUNT))
    q = dict(n=len(per), sessions=len(set(g["session"].tolist())), phase=PH.tolist(), **{k: tc.average(v, 5) for k, v in R.items()},
             peak_phase=float(PH[R["c9"].mean(0).argmax()]), duration_median=float(np.median(g["dur"])),
             duration_iqr=[float(np.percentile(g["dur"], q)) for q in (25, 75)],
             fold_rises=float(np.mean(g["rise"] > 0)), fold_falls=float(np.mean(g["fall"] > 0)),
             neck_back=float(np.mean(g["neck"] < 0)), tail_forward=float(np.mean(g["tail"] > 0)),
             mount_share=float(g["mount"].mean()), mount_base_near=base, mount_fold=float(g["mount"].mean() / base),
             in_mount=int(in_mount.sum()), hips_in_mount=float(g["hips"][in_mount].mean()), hips_all=float(g["hips"].mean()))
    print(f"pulses: {q['n']}, median {q['duration_median']:.2f} s; neck back {q['neck_back']:.2f}, tail forward {q['tail_forward']:.2f}; "
          f"mount {q['mount_share']:.2f} ({q['mount_fold']:.1f}x near)")
    return q


def events_in(tr, C, kin, inside_of):
    """the f_15+ events inside a frame set (inside_of(session slice)), +-EVENT_HALF around each peak: c_15, the distance and the two
    speeds; one row per event; the attack share of each event"""
    E = {k: [] for k in ("c15", "distance", "chase", "flee")}
    rows, share = [], []
    for i, sid, sl in tc.sessions(tr):
        kq, c, lab = kin[sid], C[14, sl], tr.labels[sl]
        ok = tr.present[sl] & np.isfinite(kq.chase) & np.isfinite(kq.flee)
        for a, b, p in tc.events(c, inside_of(sl) & ok, ok):
            w = slice(p - tc.EVENT_HALF, p + tc.EVENT_HALF + 1)
            for k, v in (("c15", c), ("distance", kq.distance), ("chase", kq.chase), ("flee", kq.flee)):
                E[k].append(v[w])
            rows.append(dict(session=sid, frame=int(p + 1), c15=float(c[p]), distance=float(kq.distance[p]),
                             chase=float(kq.chase[p]), flee=float(kq.flee[p])))
            share.append(np.mean(lab[a:b] == dy.ATTACK))
    return {k: np.array(v) for k, v in E.items()}, rows, np.array(share)


def crossing(lag, vr, vi):
    """the time (s, interpolated) where the mean chase speed last falls below the mean flee speed before +0.1 s"""
    j = np.flatnonzero((vr[:-1] >= vi[:-1]) & (vr[1:] < vi[1:]) & (lag[:-1] < 0.1))[-1]
    return float(lag[j] + (lag[j + 1] - lag[j]) * (vr[j] - vi[j]) / ((vr[j] - vi[j]) - (vr[j + 1] - vi[j + 1])))


def closest(lag, dm):
    """the closest approach of the mean distance: the vertex of a parabola through its minimum and the two neighbours (px, s)"""
    k = int(np.argmin(dm))
    a2, b2, c2 = np.polyfit(lag[k - 1:k + 2], dm[k - 1:k + 2], 2)
    return float(c2 - b2 ** 2 / (4 * a2)), float(-b2 / (2 * a2))


def events(tr, C, kin, near):
    """the f_15+ events in attack bouts (speeds around the peak, where they cross, the closest approach, the event list) and the same
    events on all near frames with their attack share"""
    E, rows, _ = events_in(tr, C, kin, lambda sl: tr.labels[sl] == dy.ATTACK)
    H = tc.EVENT_HALF
    lag = np.arange(-H, H + 1) / tc.FPS
    vr, vi = E["chase"].mean(0), E["flee"].mean(0)
    for r_, gap_, d_ in zip(rows, E["flee"] - E["chase"], E["distance"]):  # how closely each event follows the mean (choosing examples)
        r_["match"] = float(np.corrcoef(gap_, vi - vr)[0, 1])
        r_["closest_lag"] = int(np.argmin(d_) - tc.EVENT_HALF)
    t_cross = crossing(lag, vr, vi)
    closest_px, closest_s = closest(lag, E["distance"].mean(0))
    pre, post = slice(H - PRE, H), slice(H + 1, H + 1 + POST)
    flee_all = np.concatenate([kin[s].flee for s in tr.sids])[tr.present & (tr.labels == dy.ATTACK)]
    q = dict(n=len(rows), sessions=len({r["session"] for r in rows}), lag=lag.tolist(), min_peak=tc.MIN_PEAK,
             **{k: tc.average(v, 5) for k, v in E.items()}, cross_s=t_cross, closest_px=closest_px,
             closest_s=closest_s, chase_before=float(vr[pre].mean()), chase_after=float(vr[post].mean()),
             flee_before=float(vi[pre].mean()), flee_after=float(vi[post].mean()), flee_max=float(vi.max()),
             flee_max_s=float(lag[vi.argmax()]), chase_before_cross=float(vr[lag < t_cross].mean()),
             flee_before_cross=float(vi[lag < t_cross].mean()), chase_before_range=[float(vr[:H - 2].min()), float(vr[:H - 2].max())],
             flee_before_range=[float(vi[:H - 2].min()), float(vi[:H - 2].max())],
             flees_after=float(np.mean(E["flee"][:, post].mean(1) > 0)), flee_attack_mean=float(np.nanmean(flee_all)), list=rows)
    print(f"events in attack: {q['n']}; speeds cross {q['cross_s']:+.3f} s, closest {q['closest_px']:.0f} px; intruder flees after the "
          f"peak in {q['flees_after']:.2f}")
    _, rows_n, share = events_in(tr, C, kin, lambda sl: near[sl])
    base_a = float(np.mean(tr.labels[near] == dy.ATTACK))
    return q, dict(n=len(rows_n), attack_share=float(share.mean()), attack_base_near=base_a, attack_fold=float(share.mean() / base_a))


def pulses_events(tr, C, A):
    """the example bout, the c_9 pulses and the f_15+ events; the pose along u_9 uses the action prediction of f_9 (A)"""
    d_pred, xbar = np.asarray(A["results"]["operators"]["f_9"]["d_pred"]), np.asarray(A["display"]["xbar"])
    fold = d_pred @ (tr.XO - xbar[:, None])  # pose along u_9 (normalised units), produced frame
    kin = {sid: cf.kinematics(sid) for sid in tr.sids}
    near = dy.near(C)
    ev, ev_near = events(tr, C, kin, near)
    return dict(example=example(tr, C, fold), pulses=pulses(tr, C, fold, kin, near), events=ev, events_near=ev_near)


def claims(r):
    M, A, I, P, E = r["bouts"]["mount"], r["bouts"]["attack"], r["bouts"]["investigation"], r["pulses"], r["events"]
    gate = lambda x: (f"{x['n']} bouts: gate closed at the onset in {100 * x['on']['closed_at_zero']:.0f}%, closes "
                      f"{x['gate']['close']['median']:+.2f} s, reopens {x['gate']['reopen']['median']:+.2f} s")
    return [
        dict(id="timecourse.gate", claim="the distance gate f_4 closes before the social bouts and reopens after them",
             value=f"mount {gate(M)}; attack {gate(A)}; investigation {gate(I)}", test="descriptive"),
        dict(id="timecourse.first_on", claim="f_9+ (mount) and f_15+ (attack) switch on after the gate closes",
             value=f"from the bout onset (medians): mount, gate closes {M['gate']['close']['median']:+.2f} s, first f_9+ "
                   f"{M['first_on']['median']:+.2f} s; attack, gate closes {A['gate']['close']['median']:+.2f} s, first f_15+ {A['first_on']['median']:+.2f} s",
             test="descriptive"),
        dict(id="timecourse.investigation_side", claim="during investigation the two bends f_2+ and f_6+ split by the side the intruder is on",
             value=f"intruder on the left: f_2+ {100 * I['sides']['left']['f2_pos']:.0f}%, f_6+ {100 * I['sides']['left']['f6_pos']:.0f}%; "
                   f"on the right: f_2+ {100 * I['sides']['right']['f2_pos']:.0f}%, f_6+ {100 * I['sides']['right']['f6_pos']:.0f}% of bout frames",
             test="descriptive"),
        dict(id="timecourse.pulses", claim="c_9 pulses are body folds: the neck moves back and the tail base forward",
             value=f"{P['n']} pulses, median {P['duration_median']:.2f} s; neck back in {100 * P['neck_back']:.0f}%, tail forward in "
                   f"{100 * P['tail_forward']:.0f}%; mount {P['mount_fold']:.1f}x the near frames", test="descriptive"),
        dict(id="timecourse.events", claim="an f_15+ event peaks as the resident closes in and the intruder flees",
             value=f"{E['n']} events; speeds cross {E['cross_s']:+.2f} s, closest approach {E['closest_px']:.0f} px; the intruder moves away "
                   f"after the peak in {100 * E['flees_after']:.0f}%", test="descriptive"),
    ]


def main():
    tr = dy.transitions()
    C = dy.pooled_coefficients()
    A = paths.read_result("action_prediction")
    results = dict(mean_c={m: float(C[m - 1][tr.present].mean()) for m in (2, 6, 9, 15)}, bouts=bouts(tr, C), **pulses_events(tr, C, A))
    paths.write_result("timecourse", dict(
        settings=dict(frames="present transitions; labels, poses and keypoints on x_{t+1}", threshold=frames.THRESHOLD, fps=tc.FPS,
                      min_bout=tc.MIN_BOUT, margin=tc.MARGIN, half_e=HALF_E, lookback=tc.LOOKBACK, prominence=tc.PROMINENCE,
                      peak_distance=tc.PEAK_DISTANCE, pulse_s=list(tc.PULSE_S), min_peak=tc.MIN_PEAK, event_half=tc.EVENT_HALF,
                      example=list(EXAMPLE)),
        results=results, claims=claims(results)))


if __name__ == "__main__":
    main()
