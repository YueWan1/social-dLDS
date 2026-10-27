"""Fig 6e (bottom) and result_8:44-46, 56-60: the keypoint-MoSeq side of Fig 6 (syllables.py: the dyadic fit's syllable of the produced
frame, present transitions, raw labels).  Needs the keypoint-MoSeq results.h5 of the dyadic fit.

  e bottom  investigation bouts (as F6_bouts.py), split by the intruder's side: the share of the bouts' frames in each substantive
            syllable in 0.1 s bins from -1 to +1 s around onset and offset, the syllables stacked by their mean angular velocity
            (syllables.mean_omega), the rest as 'other'; the syllable-weighted angular velocity inside the bouts of each side
  text      the share of investigation frames on which f_2, f_3 or f_6 is active, and how many syllables (by their share of investigation
            frames) it takes to cover 95% of them; the most enriched syllable for investigation among those with >= 1,000 present
            transitions (nulls.enrichment) and its share of investigation frames; the mean speed of the resident's body centre
            (geometry.kinematics) in each substantive syllable and in each phase of the eight decoded operators

Ported from figure 6/panelb_gate/make_figB_realtime.py (--c4 --present), pyscripts/diag_invest_best_unit_ops_vs_syllables_present.py,
diag_speed_syllables_ops_present.py and the coverage count of the August release's figures/fig06/panel_d_coverage_curve.py
(|c| > 0.05, cleaned labels; removed).  Writes out/statistics/F6/syllables.json.
"""
# requires: moseq_dyadic

import json

import numpy as np

from dlds_release import dyadic as dy, geometry as gm, nulls, paths, syllables as syl, timecourse as tc
from dlds_release.decoding import CANDIDATES

HALF_E = 30  # +/- 1 s, as Fig 6e top
BIN = 3  # 0.1 s
MIN_UNIT = 1000


def main():
    tr = dy.transitions()
    C = dy.pooled_coefficients()
    P = tr.present
    Z, _ = syl.on_transitions()
    SUB = list(syl.substantive())
    OMEGA = syl.mean_omega()
    stack = sorted(SUB, key=lambda s: OMEGA[s])
    bearing = dy.intruder_bearing()
    out = dict(fps=tc.FPS, half_e=HALF_E, bin=BIN, stack=stack, omega={str(s): OMEGA[s] for s in stack}, sides={})

    # e bottom: syllable shares around the investigation bouts of each side
    win, inside = {1: {"on": [], "off": []}, -1: {"on": [], "off": []}}, {1: [], -1: []}
    for i, sid, sl in tc.sessions(tr):
        z = Z[sl]
        for a, e in tc.bouts(tr.labels[sl], P[sl], dy.INVESTIGATION):
            side = tc.majority_side(bearing[sl], a, e)
            if side == 0:  # the intruder on both sides equally often (5 bouts): in neither group
                continue
            win[side]["on"].append(tc.window(z, a, HALF_E))
            win[side]["off"].append(tc.window(z, e, HALF_E))
            inside[side].append(z[a:e])
    for side, tag in ((1, "left"), (-1, "right")):
        zin = np.concatenate(inside[side])
        e = dict(n=len(inside[side]), omega_weighted=float(np.mean([OMEGA[s] for s in zin[np.isin(zin, SUB)]])))
        for key in ("on", "off"):
            zz = np.array(win[side][key])
            bars = []
            for j in range(zz.shape[1] // BIN):
                fr = zz[:, j * BIN:(j + 1) * BIN].ravel()
                bars.append([float(np.mean(fr == s)) for s in stack] + [float(np.mean(~np.isin(fr, SUB)))])
            e[key] = np.array(bars).round(5).tolist()
        out["sides"][tag] = e
        print(f"investigation, intruder on the {tag}: {e['n']} bouts, syllable omega {e['omega_weighted']:+.1f} deg/s")

    # coverage of investigation frames: the substrate operators against the syllables; the most enriched syllable
    inv = P & (tr.labels == dy.INVESTIGATION)
    sub_on = (C[1] != 0) | (C[2] != 0) | (C[5] != 0)
    cum = np.cumsum(np.sort([np.sum(inv & (Z == s)) for s in SUB])[::-1]) / inv.sum()
    out["coverage"] = dict(substrate=float(sub_on[inv].mean()), f3=float((C[2] != 0)[inv].mean()),
                           syllables_95=int(np.searchsorted(cum, 0.95) + 1) if cum[-1] >= 0.95 else None, syllables_28=float(cum[-1]))
    units = [(float(nulls.enrichment(tr.labels, Z == s, P)[dy.INVESTIGATION]), int(s), int(np.sum(P & (Z == s))))
             for s in np.unique(Z[P]) if s >= 0 and np.sum(P & (Z == s)) >= MIN_UNIT]
    best = max(units)
    out["best_syllable"] = dict(syllable=best[1], enrichment=best[0], n=best[2], share_of_behaviour=float(np.sum(inv & (Z == best[1])) / inv.sum()),
                                substantive=best[1] in SUB)
    print(f"investigation: substrate active on {out['coverage']['substrate']:.4f} of its frames; {out['coverage']['syllables_95']} syllables "
          f"cover 95%; best syllable s{best[1]} {best[0]:.2f}x ({out['best_syllable']['share_of_behaviour']:.3f} of investigation frames)")

    # speeds per syllable and per operator phase
    speed = np.concatenate([gm.kinematics(s).speed for s in tr.sids])
    ok = P & np.isfinite(speed)
    sy = sorted(((float(speed[ok & (Z == s)].mean()), int(s)) for s in SUB), reverse=True)
    ph = sorted(((float(speed[ok & (np.sign(C[m - 1]) == sg)].mean()), f"{m}{'+' if sg > 0 else '-'}")
                 for m in CANDIDATES for sg in (1, -1) if np.sum(ok & (np.sign(C[m - 1]) == sg)) >= 1000), reverse=True)
    out["speed"] = dict(all=float(speed[ok].mean()), attack=float(speed[ok & (tr.labels == dy.ATTACK)].mean()),
                        syllables=[dict(syllable=s, mean=v) for v, s in sy], phases=[dict(phase=n, mean=v) for v, n in ph])
    print("fastest syllables: " + ", ".join(f"s{s} {v:.0f}" for v, s in sy[:4]) + "; fastest phases: "
          + ", ".join(f"f{n} {v:.0f}" for v, n in ph[:3]))
    path = paths.out_dir("statistics", "F6") / "syllables.json"
    path.write_text(json.dumps(out))
    print("wrote", path)


if __name__ == "__main__":
    main()
