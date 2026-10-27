"""Fig 6a, c (top), e (top) and result_8:7-11, 22-24, 39-41: the coefficients around labelled bouts (timecourse.py: raw labels of the
produced frame, present transitions, bouts of >= 15 transitions with a clean +/-2 s window).  Needs no keypoint-MoSeq output (the
syllable panels of e are F6_syllables.py).

  a      mount bouts: c_9 minus its mean over the present transitions, and |c_4|, mean and s.e.m. over bouts, -2 to +2 s around the onset
         and the offset; the share of bouts with c_9 > 0 and with c_4 = 0 at each lag
  c top  attack bouts: the same for c_15
  e top  investigation bouts, split by the side the intruder occupies on most of the bout's produced frames (dyadic.intruder_bearing,
         timecourse.majority_side; + = the resident's left): c_2 and c_6 minus their means and |c_4|, -1 to +1 s
  text   per behaviour, the gate around the bouts (timecourse.gate): share closed at onset, closing before onset, reopening after offset,
         share of bout transitions closed, bouts closed throughout, reopenings per bout-second; the first f_9+ / f_15+ after the gate
         closes; the peak of the mean c_9 / c_15 curves.  Investigation: in-bout c_2 / c_6 and the shares of their phases per side.

Ported from figure 5/panels_v2/make_fig56_onset_offset_raw_present.py (--minus-mean), figure 6/panelb_gate/make_figB_realtime.py
(--c4 --present) and pyscripts/diag_gate_three_behaviours_present.py.  Writes out/statistics/F6/bouts.json.
"""

import json

import numpy as np

from dlds_release import dyadic as dy, paths, timecourse as tc

HALF_E = 30  # investigation windows +/- 1 s


def median_iqr(v):
    v = np.asarray([x for x in v if x is not None])
    return dict(n=int(v.size), median=float(np.median(v)), q1=float(np.percentile(v, 25)), q3=float(np.percentile(v, 75)))


def main():
    tr = dy.transitions()
    C = dy.pooled_coefficients()
    P = tr.present
    bearing = dy.intruder_bearing()
    mean_c = {m: float(C[m - 1][P].mean()) for m in (2, 6, 9, 15)}
    out = dict(fps=tc.FPS, margin=tc.MARGIN, half_e=HALF_E, mean_c=mean_c, behaviours={})
    for b, m in ((dy.MOUNT, 9), (dy.ATTACK, 15), (dy.INVESTIGATION, None)):
        name = dy.LABELS[b]
        half = tc.MARGIN if m else HALF_E
        ev, W = [], {}
        for i, sid, sl in tc.sessions(tr):
            c, lab, pres = C[:, sl], tr.labels[sl], P[sl]
            for a, e in tc.bouts(lab, pres, b):
                ev.append(dict(session=sid, onset=int(a), offset=int(e), side=0 if m else tc.majority_side(bearing[sl], a, e),
                               gate=tc.gate(c[3], a, e), first_on=tc.first_on_after_close(c[m - 1], c[3], a, e) if m else None))
                for key, t0 in (("on", a), ("off", e)):
                    rows = dict(a4=np.abs(tc.window(c[3], t0, half)))
                    rows.update(dict(c=tc.window(c[m - 1], t0, half)) if m else dict(c2=tc.window(c[1], t0, half), c6=tc.window(c[5], t0, half)))
                    for k, v in rows.items():
                        W.setdefault((key, k), []).append(v)
        W = {k: np.array(v) for k, v in W.items()}
        lens = np.array([x["offset"] - x["onset"] for x in ev])
        G = [x["gate"] for x in ev]
        res = dict(code=b, n=len(ev), sessions=len({x["session"] for x in ev}), median_s=float(np.median(lens) / tc.FPS),
                   iqr_s=[float(np.percentile(lens, q) / tc.FPS) for q in (25, 75)],
                   gate=dict(close=median_iqr([g["close"] for g in G]), already_closed=int(sum(g["close"] is None for g in G)),
                             reopen=median_iqr([g["reopen"] for g in G]), still_closed=int(sum(g["reopen"] is None for g in G)),
                             closed_share=float(np.mean([g["closed_share"] for g in G])),
                             closed_all=float(np.mean([g["closed_all"] for g in G])),
                             reopenings_per_s=float(np.mean([g["reopenings_per_s"] for g in G]))))
        lag = tc.lags_s(half)
        for key in ("on", "off"):
            A4 = W[(key, "a4")]
            res[key] = dict(a4=tc.average(A4), closed=np.mean(A4 == 0, 0).round(4).tolist(), closed_at_zero=float(np.mean(A4[:, half] == 0)))
            if m:
                Ck = W[(key, "c")] - mean_c[m]
                mc = Ck.mean(0)
                res[key].update(c=tc.average(Ck), active=np.mean(W[(key, "c")] > 0, 0).round(4).tolist(),
                                peak_s=float(lag[mc.argmax()]), peak=float(mc.max()))
        if m:
            res.update(op=m, first_on=median_iqr([x["first_on"] for x in ev]),
                       first_on_before_onset=float(np.mean([x["first_on"] < 0 for x in ev if x["first_on"] is not None])),
                       first_on_none=int(sum(x["first_on"] is None for x in ev)))
            print(f"{name}: {res['n']} bouts, {res['sessions']} sessions; closed at onset {res['on']['closed_at_zero']:.2f}; "
                  f"closing {res['gate']['close']['median']:+.2f} s, reopening {res['gate']['reopen']['median']:+.2f} s; first f_{m}+ "
                  f"{res['first_on']['median']:+.2f} s; c peak {res['on']['peak_s']:+.2f} / {res['off']['peak_s']:+.2f} s; "
                  f"max share c > 0 {max(res['on']['active']):.2f} / {max(res['off']['active']):.2f}")
        else:
            sides = np.array([x["side"] for x in ev])
            res["sides"] = {}
            for side, tag in ((1, "left"), (-1, "right")):
                k = sides == side
                inb = [tr.bounds[tr.sids.index(x["session"])] + np.arange(x["onset"], x["offset"]) for x, s in zip(ev, k) if s]
                c2, c6 = C[1, np.concatenate(inb)], C[5, np.concatenate(inb)]
                e_side = dict(n=int(k.sum()), median_s=float(np.median(lens[k]) / tc.FPS),
                              c2_minus_mean=float(c2.mean() - mean_c[2]), c6_minus_mean=float(c6.mean() - mean_c[6]),
                              f2_pos=float(np.mean(c2 > 0)), f2_neg=float(np.mean(c2 < 0)), f6_pos=float(np.mean(c6 > 0)),
                              f6_neg=float(np.mean(c6 < 0)))
                for key in ("on", "off"):
                    e_side[key] = dict(c2=tc.average(W[(key, "c2")][k] - mean_c[2]), c6=tc.average(W[(key, "c6")][k] - mean_c[6]),
                                       a4=tc.average(W[(key, "a4")][k]))
                res["sides"][tag] = e_side
                print(f"investigation, intruder on the {tag}: {e_side['n']} bouts, median {e_side['median_s']:.2f} s; c_2 - mean "
                      f"{e_side['c2_minus_mean']:+.4f}, c_6 - mean {e_side['c6_minus_mean']:+.4f}; f_2+ {e_side['f2_pos']:.3f}, "
                      f"f_6+ {e_side['f6_pos']:.3f}")
        print(f"   gate: closed in bout {res['gate']['closed_share']:.3f}, closed throughout {res['gate']['closed_all']:.2f}, "
              f"reopenings {res['gate']['reopenings_per_s']:.3f}/s")
        out["behaviours"][name] = res
    path = paths.out_dir("statistics", "F6") / "bouts.json"
    path.write_text(json.dumps(out))
    print("wrote", path)


if __name__ == "__main__":
    main()
