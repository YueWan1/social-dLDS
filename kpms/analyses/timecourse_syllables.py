"""Which keypoint-MoSeq syllables fill the investigation bouts (split by the side the intruder is on), how many syllables cover
the investigation frames, and how fast is the resident in each syllable and each operator phase?"""

import numpy as np

from dlds_release.data import calms21, dyadic as dy, frames, paths

from dlds_release.methods import configuration as cf, events as evt, nulls

from kpms import syllables as syl

HALF_E = 30  # +/- 1 s, as in analyses/timecourse.py
BIN = 3  # 0.1 s
MIN_UNIT = 1000


def investigation_sides(tr, Z, SUB, OMEGA, stack):
    bearing = dy.intruder_bearing()
    win, inside = {1: {"on": [], "off": []}, -1: {"on": [], "off": []}}, {1: [], -1: []}
    for i, sid, sl in frames.sessions(tr):
        z = Z[sl]
        for a, e in evt.bouts(tr.labels[sl], dy.INVESTIGATION, tr.mask[sl]):
            side = evt.majority_side(bearing[sl], a, e)
            if side == 0:  # the intruder on both sides equally often (5 bouts): in neither group
                continue
            win[side]["on"].append(evt.window(z, a, HALF_E))
            win[side]["off"].append(evt.window(z, e, HALF_E))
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
    P = tr.mask
    inv = P & (tr.labels == dy.INVESTIGATION)
    sub_on = (C[dy.index(2)] != 0) | (C[dy.index(3)] != 0) | (C[dy.index(6)] != 0)
    cum = np.cumsum(np.sort([np.sum(inv & (Z == s)) for s in SUB])[::-1]) / inv.sum()
    cov = dict(substrate=float(sub_on[inv].mean()), f3=float((C[dy.index(3)] != 0)[inv].mean()),
               syllables_95=int(np.searchsorted(cum, 0.95) + 1) if cum[-1] >= 0.95 else None, syllables_28=float(cum[-1]))
    units = [(float(nulls.enrichment(Z == s, tr.labels, P)[dy.INVESTIGATION]), int(s), int(np.sum(P & (Z == s))))
             for s in np.unique(Z[P]) if s >= 0 and np.sum(P & (Z == s)) >= MIN_UNIT]
    best = max(units)
    best_syllable = dict(syllable=best[1], enrichment=best[0], n=best[2], share_of_behaviour=float(np.sum(inv & (Z == best[1])) / inv.sum()),
                         substantive=best[1] in SUB)
    print(f"investigation: substrate active on {cov['substrate']:.4f} of its frames; {cov['syllables_95']} syllables "
          f"cover 95%; best syllable s{best[1]} {best[0]:.2f}x ({best_syllable['share_of_behaviour']:.3f} of investigation frames)")
    return cov, best_syllable


def speeds(tr, C, Z, SUB):
    speed = np.concatenate([cf.kinematics(*dy.animals(s), calms21.NECK, calms21.HIPS, calms21.TAIL)["speed"][1:n + 1] for s, n in zip(tr.sids, tr.n)])
    ok = tr.mask & np.isfinite(speed)
    sy = sorted(((float(speed[ok & (Z == s)].mean()), int(s)) for s in SUB), reverse=True)
    ph = sorted(((float(speed[ok & (np.sign(C[dy.index(m)]) == sg)].mean()), f"{m}{'+' if sg > 0 else '-'}")
                 for m in dy.DECODED for sg in (1, -1) if np.sum(ok & (np.sign(C[dy.index(m)]) == sg)) >= 1000), reverse=True)
    print("fastest syllables: " + ", ".join(f"s{s} {v:.0f}" for v, s in sy[:4]) + "; fastest phases: "
          + ", ".join(f"f{n} {v:.0f}" for v, n in ph[:3]))
    return dict(all=float(speed[ok].mean()), attack=float(speed[ok & (tr.labels == dy.ATTACK)].mean()),
                syllables=[dict(syllable=s, mean=v) for v, s in sy], phases=[dict(phase=n, mean=v) for v, n in ph])


def compute():
    tr = dy.transitions()
    C = dy.pooled_coefficients()
    Z, _ = syl.on_transitions()
    SUB = list(syl.substantive())
    OMEGA = syl.mean_omega()
    stack = sorted(SUB, key=lambda s: OMEGA[s])
    cov, best = coverage(tr, C, Z, SUB)
    numbers = [
        dict(section="operator_types", text=f"keypoint-MoSeq has {len(SUB)} syllables above {100 * syl.USAGE_MIN:g}% usage (Fig 4b)", source="stack"),
        dict(section="co_activation", text=f"the syllable most enriched in investigation is enriched {best['enrichment']:.1f}x and covers "
                                           f"{100 * best['share_of_behaviour']:.0f}% of the investigation frames; {cov['syllables_95']} syllables are needed to cover 95% of "
                                           f"them, and the substrate operators are active on {100 * cov['substrate']:.0f}% of them (Fig 7e)",
             source="best_syllable, coverage"),
    ]
    return dict(fps=evt.FPS, half_e=HALF_E, bin=BIN, stack=stack, omega={str(s): OMEGA[s] for s in stack},
                sides=investigation_sides(tr, Z, SUB, OMEGA, stack), coverage=cov, best_syllable=best,
                speed=speeds(tr, C, Z, SUB), numbers=numbers)


def main():
    paths.write_result("timecourse_syllables", compute(), "statistics/kpms")


if __name__ == "__main__":
    main()
