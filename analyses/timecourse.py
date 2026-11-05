"""How do the operators unfold in time around the labelled bouts: the gate f_4, the c_9 pulses of mount and the f_15+ events of
attack?  Reads u_9 from the result of analyses/action_prediction.py."""

from types import SimpleNamespace

import numpy as np

from dlds_release.data import calms21, dyadic as dy, frames, paths
from dlds_release.methods import configuration as cf, events as evt

HALF_E = 30  # investigation windows +-1 s
EXAMPLE = (1, 4147, 4635)  # session, first and last + 1 video frame of the example mount bout
PH = np.linspace(0, 1, 41)  # the landmark axis of a pulse
POST = 8  # transitions after an event's peak over which the flee speed is averaged


def bout_windows(tr, C, b, m, half, bearing):
    ev, W = [], {}
    for i, sid, sl in frames.sessions(tr):
        c, lab, pres = C[:, sl], tr.labels[sl], tr.mask[sl]
        for a, e in evt.bouts(lab, b, pres):
            ev.append(dict(session=sid, onset=int(a), offset=int(e), side=0 if m else evt.majority_side(bearing[sl], a, e),
                           gate=evt.gate(c[dy.index(4)], a, e), first_on=evt.first_on(c[dy.index(m)], c[dy.index(4)], a, e) if m else None))
            for key, t0 in (("on", a), ("off", e)):
                rows = dict(a4=np.abs(evt.window(c[dy.index(4)], t0, half)))
                rows.update(dict(c=evt.window(c[dy.index(m)], t0, half)) if m else dict(c2=evt.window(c[dy.index(2)], t0, half), c6=evt.window(c[dy.index(6)], t0, half)))
                for k, v in rows.items():
                    W.setdefault((key, k), []).append(v)
    return ev, {k: np.array(v) for k, v in W.items()}


def gate_summary(G):
    return dict(close=evt.median_iqr([g["close"] for g in G]), reopen=evt.median_iqr([g["reopen"] for g in G]),
                closed_all=float(np.mean([g["closed_all"] for g in G])))


def around(W, half, m):
    lag = np.arange(-half, half) / evt.FPS
    res = {}
    for key in ("on", "off"):
        A4 = W[(key, "a4")]
        res[key] = dict(a4=evt.average(A4), closed=np.mean(A4 == 0, 0).round(4).tolist(), closed_at_zero=float(np.mean(A4[:, half] == 0)))
        if m:
            Ck = W[(key, "c")]
            mc = Ck.mean(0)
            res[key].update(c=evt.average(Ck), active=np.mean(Ck > 0, 0).round(4).tolist(), peak_s=float(lag[mc.argmax()]), peak=float(mc.max()))
    return res


def by_side(tr, C, ev, W):
    sides, out = np.array([x["side"] for x in ev]), {}
    for side, tag in ((1, "left"), (-1, "right")):
        k = sides == side
        inb = [tr.bounds[tr.sids.index(x["session"])] + np.arange(x["onset"], x["offset"]) for x, s in zip(ev, k) if s]
        c2, c6 = C[dy.index(2), np.concatenate(inb)], C[dy.index(6), np.concatenate(inb)]
        e_side = dict(n=int(k.sum()), f2_pos=float(np.mean(c2 > 0)), f6_pos=float(np.mean(c6 > 0)))
        for key in ("on", "off"):
            e_side[key] = dict(c2=evt.average(W[(key, "c2")][k]), c6=evt.average(W[(key, "c6")][k]), a4=evt.average(W[(key, "a4")][k]))
        out[tag] = e_side
        print(f"investigation, intruder on the {tag}: {e_side['n']} bouts; f_2+ {e_side['f2_pos']:.3f}, f_6+ {e_side['f6_pos']:.3f}")
    return out


def bouts(tr, C):
    bearing, out = dy.intruder_bearing(), {}
    for b, m in ((dy.MOUNT, 9), (dy.ATTACK, 15), (dy.INVESTIGATION, None)):
        half = evt.MARGIN if m else HALF_E
        ev, W = bout_windows(tr, C, b, m, half, bearing)
        res = dict(code=b, n=len(ev), sessions=len({x["session"] for x in ev}), gate=gate_summary([x["gate"] for x in ev]), **around(W, half, m))
        if m:
            res.update(op=m, first_on=evt.median_iqr([x["first_on"] for x in ev]))
            print(f"{dy.LABELS[b]}: {res['n']} bouts; closed at onset {res['on']['closed_at_zero']:.2f}; closing "
                  f"{res['gate']['close']['median']:+.2f} s, reopening {res['gate']['reopen']['median']:+.2f} s; first f_{m}+ "
                  f"{res['first_on']['median']:+.2f} s; c peak {res['on']['peak_s']:+.2f} / {res['off']['peak_s']:+.2f} s")
        else:
            res["sides"] = by_side(tr, C, ev, W)
        out[dy.LABELS[b]] = res
    return out


def example(tr, C, fold):
    sid, f0, f1 = EXAMPLE
    i = tr.sids.index(sid)
    sl = slice(tr.bounds[i] + f0 - 1, tr.bounds[i] + f1 - 1)
    c9, fo = C[dy.index(9), sl], fold[sl]
    return dict(session=sid, frames=[f0, f1], c9=c9.round(5).tolist(), fold=fo.round(3).tolist(), r=float(np.corrcoef(c9, fo)[0, 1]),
                mount_share=float(np.mean(tr.labels[sl] == dy.MOUNT)), present=bool(tr.mask[sl].all()))


def pulses(tr, C, fold, kin, near):
    R = {k: [] for k in ("c9", "fold", "neck", "tail")}
    per = []
    for i, sid, sl in frames.sessions(tr):
        c, kq, fo = C[dy.index(9), sl], kin[sid], fold[sl]
        for a, p, b in evt.pulses(c, near[sl]):
            for k, v in (("c9", c), ("fold", fo), ("neck", kq.neck - kq.neck[a]), ("tail", kq.tail - kq.tail[a])):
                R[k].append(evt.on_landmarks(v, (a, p, b), PH))
            per.append(dict(session=sid, dur=(b - a) / evt.FPS, rise=fo[p] - fo[a], fall=fo[p] - fo[b], neck=kq.neck[p] - kq.neck[a],
                            tail=kq.tail[p] - kq.tail[a]))
    R = {k: np.array(v) for k, v in R.items()}
    g = {k: np.array([q[k] for q in per]) for k in per[0]}
    q = dict(n=len(per), sessions=len(set(g["session"].tolist())), phase=PH.tolist(), **{k: evt.average(v, 5) for k, v in R.items()},
             peak_phase=float(PH[R["c9"].mean(0).argmax()]), duration_median=float(np.median(g["dur"])),
             fold_rises=float(np.mean(g["rise"] > 0)), fold_falls=float(np.mean(g["fall"] > 0)),
             neck_back=float(np.mean(g["neck"] < 0)), tail_forward=float(np.mean(g["tail"] > 0)))
    print(f"pulses: {q['n']}, median {q['duration_median']:.2f} s; neck back {q['neck_back']:.2f}, tail forward {q['tail_forward']:.2f}")
    return q


def events_in(tr, C, kin, inside_of):
    E = {k: [] for k in ("c15", "distance", "chase", "flee")}
    rows = []
    for i, sid, sl in frames.sessions(tr):
        kq, c = kin[sid], C[dy.index(15), sl]
        ok = tr.mask[sl] & np.isfinite(kq.chase) & np.isfinite(kq.flee)
        for a, b, p in evt.events(c, inside_of(sl) & ok, ok):
            w = slice(p - evt.EVENT_HALF, p + evt.EVENT_HALF + 1)
            for k, v in (("c15", c), ("distance", kq.distance), ("chase", kq.chase), ("flee", kq.flee)):
                E[k].append(v[w])
            rows.append(dict(session=sid, frame=int(p + 1), c15=float(c[p]), distance=float(kq.distance[p]),
                             chase=float(kq.chase[p]), flee=float(kq.flee[p])))
    return {k: np.array(v) for k, v in E.items()}, rows


def crossing(lag, vr, vi):
    j = np.flatnonzero((vr[:-1] >= vi[:-1]) & (vr[1:] < vi[1:]) & (lag[:-1] < 0.1))[-1]
    return float(lag[j] + (lag[j + 1] - lag[j]) * (vr[j] - vi[j]) / ((vr[j] - vi[j]) - (vr[j + 1] - vi[j + 1])))


def events(tr, C, kin):
    E, rows = events_in(tr, C, kin, lambda sl: tr.labels[sl] == dy.ATTACK)
    H = evt.EVENT_HALF
    lag = np.arange(-H, H + 1) / evt.FPS
    vr, vi = E["chase"].mean(0), E["flee"].mean(0)
    # how closely each event follows the mean (to choose video examples)
    for r_, gap_, d_ in zip(rows, E["flee"] - E["chase"], E["distance"]):
        r_["match"] = float(np.corrcoef(gap_, vi - vr)[0, 1])
        r_["closest_lag"] = int(np.argmin(d_) - evt.EVENT_HALF)
    flee_all = np.concatenate([kin[s].flee for s in tr.sids])[tr.mask & (tr.labels == dy.ATTACK)]
    q = dict(n=len(rows), sessions=len({r["session"] for r in rows}), lag=lag.tolist(), **{k: evt.average(v, 5) for k, v in E.items()},
             cross_s=crossing(lag, vr, vi), flee_max=float(vi.max()), flee_max_s=float(lag[vi.argmax()]),
             chase_before_range=[float(vr[:H - 2].min()), float(vr[:H - 2].max())], flee_before_range=[float(vi[:H - 2].min()), float(vi[:H - 2].max())],
             flees_after=float(np.mean(E["flee"][:, H + 1:H + 1 + POST].mean(1) > 0)), flee_attack_mean=float(np.nanmean(flee_all)), list=rows)
    print(f"events in attack: {q['n']}; speeds cross {q['cross_s']:+.3f} s; intruder flees after the peak in {q['flees_after']:.2f}")
    return q


def pulses_events(tr, C, A):
    d_pred, xbar = np.asarray(A["results"]["operators"]["f_9"]["d_pred"]), np.asarray(A["display"]["xbar"])
    fold = d_pred @ (tr.X_next[dy.SELF] - xbar[:, None])  # pose along u_9 (normalised units), produced frame
    kin = {sid: SimpleNamespace(**{k: v[1:n + 1] for k, v in cf.kinematics(*dy.animals(sid), calms21.NECK, calms21.HIPS, calms21.TAIL).items()}) for sid, n in zip(tr.sids, tr.n)}  # on t + 1
    return dict(example=example(tr, C, fold), pulses=pulses(tr, C, fold, kin, dy.near(C)), events=events(tr, C, kin))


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
                   f"{100 * P['tail_forward']:.0f}%", test="descriptive"),
        dict(id="timecourse.events", claim="an f_15+ event peaks as the resident closes in and the intruder flees",
             value=f"{E['n']} events; speeds cross {E['cross_s']:+.2f} s; the intruder moves away after the peak in {100 * E['flees_after']:.0f}%",
             test="descriptive"),
    ]


def compute():
    tr = dy.transitions()
    C = dy.pooled_coefficients()
    A = paths.read_result("dyadic/action_prediction")
    results = dict(mean_c={m: float(C[dy.index(m)][tr.mask].mean()) for m in (2, 6, 9, 15)}, bouts=bouts(tr, C), **pulses_events(tr, C, A))
    return dict(
        settings=dict(frames="present transitions; labels, poses and keypoints on x_{t+1}", threshold=frames.THRESHOLD, fps=evt.FPS,
                      min_bout=evt.MIN_BOUT, margin=evt.MARGIN, half_e=HALF_E, lookback=evt.LOOKBACK, prominence=evt.PROMINENCE,
                      peak_distance=evt.PEAK_DISTANCE, pulse_s=list(evt.PULSE_S), min_peak=evt.MIN_PEAK, event_half=evt.EVENT_HALF,
                      example=list(EXAMPLE)),
        results=results, claims=claims(results))


def main():
    paths.write_result("dyadic/timecourse", compute())


if __name__ == "__main__":
    main()
