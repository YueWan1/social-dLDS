"""The keypoint-MoSeq side of analyses/timecourse.py (Fig 7e bottom, result_8:44-46, 56-60): syllables.py gives the dyadic fit's
syllable of the produced frame on the present transitions, with the raw labels.

  e bottom  investigation bouts (as analyses/timecourse.py), split by the intruder's side: the share of the bouts' frames in each substantive
            syllable in 0.1 s bins from -1 to +1 s around onset and offset, the syllables stacked by their mean angular velocity
            (syllables.mean_omega), the rest as 'other'; the syllable-weighted angular velocity inside the bouts of each side
  text      the share of investigation frames on which f_2, f_3 or f_6 is active, and how many syllables (by their share of investigation
            frames) it takes to cover 95% of them; the most enriched syllable for investigation among those with >= 1,000 present
            transitions (nulls.enrichment) and its share of investigation frames; the mean speed of the resident's body centre
            (configuration.kinematics) in each substantive syllable and in each phase of the eight decoded operators

Writes out/statistics/kpms/timecourse_syllables.json.
"""

import numpy as np

from dlds_release.data import dyadic as dy, paths

from dlds_release.methods import configuration as cf, nulls, timecourse as tc
from dlds_release.methods.decoding import CANDIDATES

from kpms import syllables as syl

HALF_E = 30  # +/- 1 s, as Fig 7e top
BIN = 3  # 0.1 s
MIN_UNIT = 1000


def investigation_sides(tr, Z, SUB, OMEGA, stack):
    """e bottom: the share of the frames per syllable in 0.1 s bins around the investigation bouts of each side of the intruder, and
    the mean angular velocity of the syllables inside the bouts"""
    bearing = dy.intruder_bearing()
    win, inside = {1: {"on": [], "off": []}, -1: {"on": [], "off": []}}, {1: [], -1: []}
    for i, sid, sl in tc.sessions(tr):
        z = Z[sl]
        for a, e in tc.bouts(tr.labels[sl], tr.present[sl], dy.INVESTIGATION):
            side = tc.majority_side(bearing[sl], a, e)
            if side == 0:  # the intruder on both sides equally often (5 bouts): in neither group
                continue
            win[side]["on"].append(tc.window(z, a, HALF_E))
            win[side]["off"].append(tc.window(z, e, HALF_E))
            inside[side].append(z[a:e])
    out = {}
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
        out[tag] = e
        print(f"investigation, intruder on the {tag}: {e['n']} bouts, syllable omega {e['omega_weighted']:+.1f} deg/s")
    return out


def coverage(tr, C, Z, SUB):
    """the investigation frames on which a substrate operator is active against the syllables needed to cover 95% of them; the
    syllable most enriched in investigation"""
    P = tr.present
    inv = P & (tr.labels == dy.INVESTIGATION)
    sub_on = (C[1] != 0) | (C[2] != 0) | (C[5] != 0)
    cum = np.cumsum(np.sort([np.sum(inv & (Z == s)) for s in SUB])[::-1]) / inv.sum()
    cov = dict(substrate=float(sub_on[inv].mean()), f3=float((C[2] != 0)[inv].mean()),
               syllables_95=int(np.searchsorted(cum, 0.95) + 1) if cum[-1] >= 0.95 else None, syllables_28=float(cum[-1]))
    units = [(float(nulls.enrichment(tr.labels, Z == s, P)[dy.INVESTIGATION]), int(s), int(np.sum(P & (Z == s))))
             for s in np.unique(Z[P]) if s >= 0 and np.sum(P & (Z == s)) >= MIN_UNIT]
    best = max(units)
    best_syllable = dict(syllable=best[1], enrichment=best[0], n=best[2], share_of_behaviour=float(np.sum(inv & (Z == best[1])) / inv.sum()),
                         substantive=best[1] in SUB)
    print(f"investigation: substrate active on {cov['substrate']:.4f} of its frames; {cov['syllables_95']} syllables "
          f"cover 95%; best syllable s{best[1]} {best[0]:.2f}x ({best_syllable['share_of_behaviour']:.3f} of investigation frames)")
    return cov, best_syllable


def speeds(tr, C, Z, SUB):
    """the resident's mean speed per syllable and per operator phase (phases on >= 1,000 frames), and over all and attack frames"""
    speed = np.concatenate([cf.kinematics(s).speed for s in tr.sids])
    ok = tr.present & np.isfinite(speed)
    sy = sorted(((float(speed[ok & (Z == s)].mean()), int(s)) for s in SUB), reverse=True)
    ph = sorted(((float(speed[ok & (np.sign(C[m - 1]) == sg)].mean()), f"{m}{'+' if sg > 0 else '-'}")
                 for m in CANDIDATES for sg in (1, -1) if np.sum(ok & (np.sign(C[m - 1]) == sg)) >= 1000), reverse=True)
    print("fastest syllables: " + ", ".join(f"s{s} {v:.0f}" for v, s in sy[:4]) + "; fastest phases: "
          + ", ".join(f"f{n} {v:.0f}" for v, n in ph[:3]))
    return dict(all=float(speed[ok].mean()), attack=float(speed[ok & (tr.labels == dy.ATTACK)].mean()),
                syllables=[dict(syllable=s, mean=v) for v, s in sy], phases=[dict(phase=n, mean=v) for v, n in ph])


def main():
    tr = dy.transitions()
    C = dy.pooled_coefficients()
    Z, _ = syl.on_transitions()
    SUB = list(syl.substantive())
    OMEGA = syl.mean_omega()
    stack = sorted(SUB, key=lambda s: OMEGA[s])
    cov, best = coverage(tr, C, Z, SUB)
    paths.write_statistics("kpms", "timecourse_syllables", dict(fps=tc.FPS, half_e=HALF_E, bin=BIN, stack=stack, omega={str(s): OMEGA[s] for s in stack},
                                                   sides=investigation_sides(tr, Z, SUB, OMEGA, stack), coverage=cov, best_syllable=best,
                                                   speed=speeds(tr, C, Z, SUB)))


if __name__ == "__main__":
    main()
