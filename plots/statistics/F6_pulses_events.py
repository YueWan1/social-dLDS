"""Fig 6b, c (bottom), d and result_8:13-19, 25-30: c_9 pulses during mount and c_15 events during attack (timecourse.py,
geometry.kinematics; present transitions, raw labels of the produced frame, poses and keypoints on the produced frame, keypoints sigma 1).

  b top     one mount bout (session 1, frames 4147-4635): c_9 and the resident's pose along u_9, u_9 . (x_{t+1} - x_bar) in the normalised
            space of the model (the y of the level form, Methods; u_9 = leading left singular vector of f_9[SELF, SELF u DIST] signed
            by the read-out of Supp. Fig. S4, x_bar = the mean input pose of the present transitions); r.  (A projection in px weights
            the keypoints by their px scales and gives r 0.71 instead of 0.89.)
  b bottom  the c_9 pulses on the near frames (c_4 = 0), trough to trough, peak >= 0.05, on the landmark axis (peak at 0.5): c_9, the pose
            along u_9 (as above), and the neck and tail base along the resident's own axis from the hip midpoint (change from the pulse start);
            mean and s.e.m. over pulses.  Text: duration, per-pulse fold rise and fall, neck back and tail forward at the peak, the
            mount share of pulse frames against the near frames, and the hip midpoint relative to the intruder along the intruder's
            axis (peak - start) over the pulses entirely in mount
  c bottom  the f_15+ events inside attack bouts (peak c_15 >= 0.05), +/-0.5 s around the peak: the resident's chase speed and the
            intruder's flee speed along the line joining their body centres, and their distance; mean and s.e.m. over events.  Text:
            where the speeds cross (the closest approach; interpolated) and the distance there (parabola through the discrete minimum),
            mean speeds over the 8 transitions before and after the peak, the share of events in which the intruder moves away after
            the peak, the intruder's mean flee speed over all present attack transitions.  The same events on the near frames whatever
            the label: their number and the attack share of their frames against the near frames.
  d         the event list (session, video frame of the peak = transition + 1, c_15, distance and both speeds at the peak; r between the
            event's flee - chase speed and the mean one, and the lag of its closest approach, to choose the examples)

Ported from figure 5/panels_v2/make_fig5_f9_mount_c4.py (bottom row), make_f9_cycle_trough_present.py (--landmark --minpeak 0.05; neck
and tail with the sigma 2 keypoints), make_f9_pulse_shape_present.py, make_fig6_f15_pulse_present.py (--minpeak 0.05, and --near).
Needs no keypoint-MoSeq output.  Writes out/statistics/F6/pulses_events.json.
"""

import json

import numpy as np

from dlds_release import dyadic as dy, frames, geometry as gm, paths, readout, timecourse as tc

EXAMPLE = (1, 4147, 4635)  # session, first and last + 1 video frame (clip M009)
PH = np.linspace(0, 1, 41)
PRE, POST = 8, 8


def main():
    tr = dy.transitions()
    C = dy.pooled_coefficients()
    P = tr.present
    F = dy.dictionary()
    kind = dy.READOUT_KIND[9]
    ro = readout.readout(dy.readout_block(F[8], kind), kind, C[8], tr.XI, tr.XO, P, frames.THRESHOLD, frames.POSE_FRAME)
    fold = ro["d_pred"] @ (tr.XO - ro["mean_input"][:, None])  # pose along u_9 (normalised units), produced frame
    kin = {sid: gm.kinematics(sid) for sid in tr.sids}
    out = dict(fps=tc.FPS)

    # ---- b top: one mount bout
    sid, f0, f1 = EXAMPLE
    i = tr.sids.index(sid)
    sl = slice(tr.bounds[i] + f0 - 1, tr.bounds[i] + f1 - 1)
    c9, fo = C[8, sl], fold[sl]
    out["example"] = dict(session=sid, frames=[f0, f1], c9=c9.round(5).tolist(), fold=fo.round(3).tolist(), r=float(np.corrcoef(c9, fo)[0, 1]),
                          mount_share=float(np.mean(tr.labels[sl] == dy.MOUNT)), present=bool(P[sl].all()))
    print(f"example bout: r(c_9, fold) {out['example']['r']:.3f}, mount {out['example']['mount_share']:.2f}")

    # ---- b bottom: c_9 pulses on the near frames
    near = dy.near(C)
    R = {k: [] for k in ("c9", "fold", "neck", "tail")}
    per = []
    for i, sid, sl in tc.sessions(tr):
        c, kq, lab = C[8, sl], kin[sid], tr.labels[sl]
        fo = fold[sl]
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
    out["pulses"] = dict(n=len(per), sessions=len(set(g["session"].tolist())), phase=PH.tolist(), **{k: tc.average(v, 5) for k, v in R.items()},
                         peak_phase=float(PH[R["c9"].mean(0).argmax()]), duration_median=float(np.median(g["dur"])),
                         duration_iqr=[float(np.percentile(g["dur"], q)) for q in (25, 75)],
                         fold_rises=float(np.mean(g["rise"] > 0)), fold_falls=float(np.mean(g["fall"] > 0)),
                         neck_back=float(np.mean(g["neck"] < 0)), tail_forward=float(np.mean(g["tail"] > 0)),
                         mount_share=float(g["mount"].mean()), mount_base_near=base, mount_fold=float(g["mount"].mean() / base),
                         in_mount=int(in_mount.sum()), hips_in_mount=float(g["hips"][in_mount].mean()),
                         hips_all=float(g["hips"].mean()))
    q = out["pulses"]
    print(f"pulses: {q['n']} ({q['sessions']} sessions), median {q['duration_median']:.2f} s; fold rises {q['fold_rises']:.2f} falls "
          f"{q['fold_falls']:.2f}; neck back {q['neck_back']:.2f}, tail forward {q['tail_forward']:.2f}; mount {q['mount_share']:.2f} "
          f"({q['mount_fold']:.1f}x near); in mount {q['in_mount']}, hips {q['hips_in_mount']:+.2f} px; fold at trough / peak {R['fold'].mean(0)[0]:+.3f} / {R['fold'].mean(0).max():+.3f}")

    # ---- c bottom / d: f_15+ events
    def collect(inside_of):
        E = {k: [] for k in ("c15", "distance", "chase", "flee")}
        rows, share = [], []
        for i, sid, sl in tc.sessions(tr):
            kq, c, lab = kin[sid], C[14, sl], tr.labels[sl]
            ok = P[sl] & np.isfinite(kq.chase) & np.isfinite(kq.flee)
            for a, b, p in tc.events(c, inside_of(sl) & ok, ok):
                w = slice(p - tc.EVENT_HALF, p + tc.EVENT_HALF + 1)
                for k, v in (("c15", c), ("distance", kq.distance), ("chase", kq.chase), ("flee", kq.flee)):
                    E[k].append(v[w])
                rows.append(dict(session=sid, frame=int(p + 1), c15=float(c[p]), distance=float(kq.distance[p]),
                                 chase=float(kq.chase[p]), flee=float(kq.flee[p])))
                share.append(np.mean(lab[a:b] == dy.ATTACK))
        return {k: np.array(v) for k, v in E.items()}, rows, np.array(share)

    E, rows, _ = collect(lambda sl: tr.labels[sl] == dy.ATTACK)
    H = tc.EVENT_HALF
    lag = np.arange(-H, H + 1) / tc.FPS
    vr, vi = E["chase"].mean(0), E["flee"].mean(0)
    for r_, gap_, d_ in zip(rows, E["flee"] - E["chase"], E["distance"]):  # how closely each event follows the mean (d: choosing examples)
        r_["match"] = float(np.corrcoef(gap_, vi - vr)[0, 1])
        r_["closest_lag"] = int(np.argmin(d_) - tc.EVENT_HALF)
    j = np.flatnonzero((vr[:-1] >= vi[:-1]) & (vr[1:] < vi[1:]) & (lag[:-1] < 0.1))[-1]
    t_cross = float(lag[j] + (lag[j + 1] - lag[j]) * (vr[j] - vi[j]) / ((vr[j] - vi[j]) - (vr[j + 1] - vi[j + 1])))
    dm = E["distance"].mean(0)
    k = int(np.argmin(dm))
    a2, b2, c2 = np.polyfit(lag[k - 1:k + 2], dm[k - 1:k + 2], 2)
    pre, post = slice(H - PRE, H), slice(H + 1, H + 1 + POST)
    attack_all = P & (tr.labels == dy.ATTACK)
    flee_all = np.concatenate([kin[s].flee for s in tr.sids])[attack_all]
    out["events"] = dict(n=len(rows), sessions=len({r["session"] for r in rows}), lag=lag.tolist(), min_peak=tc.MIN_PEAK,
                         **{k: tc.average(v, 5) for k, v in E.items()}, cross_s=t_cross, closest_px=float(c2 - b2 ** 2 / (4 * a2)),
                         closest_s=float(-b2 / (2 * a2)), chase_before=float(vr[pre].mean()), chase_after=float(vr[post].mean()),
                         flee_before=float(vi[pre].mean()), flee_after=float(vi[post].mean()),
                         flee_max=float(vi.max()), flee_max_s=float(lag[vi.argmax()]),
                         chase_before_cross=float(vr[lag < t_cross].mean()), flee_before_cross=float(vi[lag < t_cross].mean()),
                         chase_before_range=[float(vr[:H - 2].min()), float(vr[:H - 2].max())],
                         flee_before_range=[float(vi[:H - 2].min()), float(vi[:H - 2].max())],
                         flees_after=float(np.mean(E["flee"][:, post].mean(1) > 0)),
                         flee_attack_mean=float(np.nanmean(flee_all)), list=rows)
    q = out["events"]
    print(f"events in attack: {q['n']} ({q['sessions']} sessions); speeds cross {q['cross_s']:+.3f} s, closest {q['closest_px']:.0f} px "
          f"at {q['closest_s']:+.3f} s; chase {q['chase_before_range'][0]:.0f}-{q['chase_before_range'][1]:.0f}, flee "
          f"{q['flee_before_range'][0]:.0f}-{q['flee_before_range'][1]:.0f} px/s up to -2 frames (means before the crossing {q['chase_before_cross']:.0f} / {q['flee_before_cross']:.0f}); flee max {q['flee_max']:.0f} at "
          f"{q['flee_max_s']:+.2f} s (attack mean {q['flee_attack_mean']:.0f}); intruder flees after the peak in {q['flees_after']:.2f}")
    _, rows_n, share = collect(lambda sl: near[sl])
    base_a = float(np.mean(tr.labels[near] == dy.ATTACK))
    out["events_near"] = dict(n=len(rows_n), attack_share=float(share.mean()), attack_base_near=base_a, attack_fold=float(share.mean() / base_a))
    print(f"events on the near frames: {len(rows_n)}, attack share {share.mean():.3f} ({share.mean() / base_a:.1f}x)")

    path = paths.out_dir("statistics", "F6") / "pulses_events.json"
    path.write_text(json.dumps(out))
    print("wrote", path)


if __name__ == "__main__":
    main()
