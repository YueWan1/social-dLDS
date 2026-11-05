"""Do the functions of F_30 recur in the 14 dictionaries re-fitted from new random initialisations (Supp. Table S7)?  Each
function is looked for in any dictionary on its own, on the frames of dyadic.transitions(); an operator is on when its coefficient
is exactly non-zero.  Needs the re-fitted coefficients (bash reproduce.sh data, or bash fit.sh refits)."""

import numpy as np

from dlds_release.data import dyadic as dy, frames, paths
from dlds_release.methods import nulls

# P_FLOOR: the smallest p of 1,000 circular shifts
P_FLOOR, MIN_NEAR, MIN_FOLD, OTHER_P = 1 / 1001, 500, 2.0, 0.01


def forward_hold(F, Cp, on, act):
    """operators on >= 50% of frames whose leading SELF<-SELF eigenvalue, signed by the more used phase, is real and >= 0.9"""
    used = np.array([1.0 if (Cp[k][on[k]] > 0).mean() >= 0.5 else -1.0 for k in range(15)])
    lam = []
    for k in range(15):
        w = np.linalg.eigvals(F[k][dy.SELF, dy.SELF])
        lam.append(used[k] * w[np.argmax(np.abs(w))])
    hold = [k for k in range(15) if act[k] >= 0.5 and abs(lam[k].imag) < 1e-9 and lam[k].real >= 0.9]
    return dict(passed=bool(hold), ops=[k + 1 for k in hold])


def distance_gate(on, sep):
    """(result, slot of the gate): operators with P(on | separation < 150 px) <= 0.05 and P(on | > 400 px) >= 0.8; the
    dictionary's gate is the sharpest switch, passing or not"""
    near_, far_ = sep < 150, sep > 400
    diff = {k: on[k][far_].mean() - on[k][near_].mean() for k in range(15)}
    gates = [k for k in range(15) if on[k][near_].mean() <= 0.05 and on[k][far_].mean() >= 0.8]
    ig = max(gates, key=diff.get) if gates else max(diff, key=diff.get)
    return dict(passed=bool(gates), ops=[k + 1 for k in sorted(gates, key=lambda k: -diff[k])], gate_op=ig + 1), ig


def bend_substrate(Cp, tr, lat_thr):
    """(result, thresholds): phases on >= 5% of frames whose nose lateral offset from the mean input pose (px, + = left) reaches
    half of F_30's largest left / right offset; lat_thr None: F_30 itself, which sets them"""
    K = dy.self_px()
    xbar = tr.XI[:, tr.present].mean(1)
    XO = tr.XO[:, tr.present]
    lat = {}
    for k in range(15):
        for sg in (1, -1):
            m = sg * Cp[k] > 0
            if m.mean() >= 0.05:
                lat[(k, sg)] = float(K[1] * (XO[:, m].mean(1) - xbar)[1])
    if lat_thr is None:
        lat_thr = (0.5 * max(v for v in lat.values() if v > 0), 0.5 * min(v for v in lat.values() if v < 0))
    left = [ph for ph, v in lat.items() if v >= lat_thr[0]]
    right = [ph for ph, v in lat.items() if v <= lat_thr[1]]
    return dict(passed=bool(left and right), left=[[k + 1, sg, lat[(k, sg)]] for k, sg in left],
                right=[[k + 1, sg, lat[(k, sg)]] for k, sg in right]), lat_thr


def bearing_compass(F, Cp, on, act):
    """two operators >= 45 deg apart whose DIRC<-DIST block holds > 8% of |F|^2, reads the distances uniformly (> 0.9) and that
    are on > 1% of frames; each axis points to the more used phase (a line when neither phase holds 60%)"""
    axes = []
    for k in range(15):
        share = float(np.sum(F[k][dy.DIRC, dy.DIST] ** 2) / np.sum(F[k] ** 2))
        U, _, Vt = np.linalg.svd(F[k][dy.DIRC, dy.DIST])
        sg = 1 if Vt[0].sum() > 0 else -1
        u, v = U[:, 0] * sg, Vt[0] * sg
        unif = float(v.sum() / (np.sqrt(len(v)) * np.linalg.norm(v)))
        if share > 0.08 and unif > 0.9 and act[k] > 0.01:
            p_pos = float((Cp[k][on[k]] > 0).mean())
            ax = float(np.degrees(np.arctan2(u[1], u[0])))
            axes.append(dict(op=k + 1, axis=ax if p_pos >= 0.5 else (ax + 180 + 180) % 360 - 180, line=max(p_pos, 1 - p_pos) < 0.6))
    return dict(passed=any(abs((a["axis"] - b["axis"] + 90) % 180 - 90) >= 45 for i, a in enumerate(axes) for b in axes[i + 1:]), axes=axes)


def specific_phases(C, tr, near, ig):
    """Attack- / mount-specific phases on the near frames (>= MIN_NEAR, >= MIN_FOLD at P_FLOOR, other labels p >= OTHER_P,
    p <= 0.01 without the top session), each candidate with its test, and the largest near investigation enrichment"""
    spec, invest = {dy.ATTACK: [], dy.MOUNT: []}, []
    for k in range(15):
        if k == ig:
            continue
        for sg in (1, -1):
            act_k = tr.present & (sg * C[k] > 0)
            if (act_k & near).sum() < MIN_NEAR:
                continue
            r = nulls.circular_shift_enrichment(act_k, near, tr.labels, tr.bounds)
            e, mu, p = r["enrichment"], r["null_mean"], r["p_upper"]
            invest.append(dict(op=k + 1, sign=sg, enrichment=float(e[dy.INVESTIGATION]), null_mean=float(mu[dy.INVESTIGATION]),
                               p=float(p[dy.INVESTIGATION])))
            for b in (dy.ATTACK, dy.MOUNT):
                if p[b] > P_FLOOR or e[b] < MIN_FOLD:
                    continue
                others = min(p[o] for o in range(4) if o != b)
                top = int(np.bincount(tr.session[act_k & near & (tr.labels == b)], minlength=len(tr.sids)).argmax())
                p_drop = float(nulls.circular_shift_enrichment(act_k, near, tr.labels, tr.bounds, drop=top)["p_upper"][b])
                test = nulls.report(e[b], r["null"][b], f"enrichment of {dy.LABELS[b]} on the near frames", "the phase indicator, per session")
                spec[b].append(dict(op=k + 1, sign=sg, n_near=int((act_k & near).sum()), test=test, p_other_min=float(others),
                                    top_session=int(tr.sids[top]), p_without_top_session=p_drop,
                                    passed=bool(others >= OTHER_P and p_drop <= 0.01)))
    phases = {name: dict(passed=any(x["passed"] for x in spec[b]), phases=spec[b])
              for b, name in ((dy.ATTACK, "attack"), (dy.MOUNT, "mount"))}
    return phases, max(invest, key=lambda x: x["enrichment"])


def functions(F, C, tr, lat_thr=None):
    """(results per function, bend thresholds (px), slot of the dictionary's gate, its near mask) for F with C pooled as tr;
    lat_thr: the bend thresholds, calibrated on F_30 (None) and passed on to the re-fits"""
    Cp = C[:, tr.present]
    on = Cp != 0
    act = on.mean(1)
    gate, ig = distance_gate(on, tr.separation[tr.present])
    bend, lat_thr = bend_substrate(Cp, tr, lat_thr)
    near = tr.present & (C[ig] == 0)  # the near frames: the dictionary's own gate exactly zero
    phases, invest = specific_phases(C, tr, near, ig)
    out = dict(hold=forward_hold(F, Cp, on, act), gate=gate, bend=bend, compass=bearing_compass(F, Cp, on, act), investigation_max=invest,
               **phases)
    return out, lat_thr, ig, near


FUNCTIONS = ("hold", "bend", "gate", "compass", "attack", "mount")
I8, I15 = 7, 14  # f_8, f_15


def name(kind, seed):
    return "F_30" if kind == "published" else f"{kind} seed {seed}"


def unit_rows(X, mask):
    """the rows of X on the mask, centred and scaled to norm 1, so that the dot product of two rows is their Pearson r"""
    X = X[:, mask] - X[:, mask].mean(1, keepdims=True)
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def f8_in_f15(A, Au, B, PR):
    """the re-fit operator closest to |c_15|, and r of its |c| with |c_15| plus each other operator of F_30"""
    Bu = unit_rows(B, PR)
    RF = Au @ Bu.T  # canonical operator x re-fit operator
    j = int(RF[I15].argmax())

    def r_with(x):
        x = x - x.mean()
        return float(x @ Bu[j] / np.linalg.norm(x))

    gain = {k: r_with(A[I15][PR] + A[k][PR]) for k in range(15) if k != I15}
    other = max((k for k in gain if k != I8), key=gain.get)
    return dict(j15=j + 1, r15=float(RF[I15, j]), r8=float(RF[I8, j]), r15_8=gain[I8], best_other=other + 1, r15_best_other=gain[other],
                f8_rank=1 + sorted(gain, key=lambda k: -gain[k]).index(I8))


def recurrence_row(kind, seed, out, ig):
    return dict(kind=kind, seed=seed, passed={f: out[f]["passed"] for f in FUNCTIONS}, gate_op=int(ig + 1), hold=out["hold"]["ops"], gate=out["gate"]["ops"], bend={s: out["bend"][s] for s in ("left", "right")},
                compass=out["compass"]["axes"], investigation_max=out["investigation_max"])


def claims(counts, iv, f8):
    return [
        dict(id="robustness.recurrence", claim="how many of the 14 re-fits each function of F_30 recurs in",
             value=", ".join(f"{f} {counts[f]}" for f in FUNCTIONS) + f", all six {counts['all']} of 14; F_30 has all six",
             test="hold, bend, gate, compass: criteria on the matrix and the activation; attack, mount: circular shift of the phase "
                  f"indicator on the near frames, N {nulls.N_SHIFT}, at the floor p, no other label at p < {OTHER_P}, kept "
                  "with the top session left out"),
        dict(id="robustness.investigation", claim="the largest near-frame investigation enrichment of any phase in the 14 re-fits",
             value=f"{iv['enrichment']:.2f}x (f_{iv['op']}{'+' if iv['sign'] > 0 else '-'}, {iv['name']}; null mean {iv['null_mean']:.2f}, "
                   f"p {nulls.p_text(iv['p'], nulls.N_SHIFT)}), under the {MIN_FOLD:g}-fold asked of an attack or mount phase",
             test=f"circular shift of the phase indicator, N {nulls.N_SHIFT}"),
        dict(id="robustness.f8_in_f15", claim="whether f_8 is the operator that, added to |c_15|, best matches the re-fit operator closest to f_15",
             value=f"f_8 first of 14 additions in {sum(r['f8_rank'] == 1 for r in f8)} of 14 re-fits; |c_15| + |c_8| above |c_15| alone in "
                   f"{sum(r['r15_8'] > r['r15'] for r in f8)} of 14", test="descriptive"),
    ]


def compute():
    tr = dy.transitions()
    PR = tr.present
    recurrence, tests, f8 = [], {u: {} for u in ("attack", "mount")}, []
    lat_thr = None
    for kind, seed, rel in [("published", 0, None)] + dy.REFITS:
        cs_dir = None if rel is None else paths.require(dy.refit(kind, seed, rel)[1], "refits")
        F, C = dy.dictionary(cs_dir), dy.pooled_coefficients(cs_dir)
        out, lat_thr, ig, _ = functions(F, C, tr, lat_thr)
        key = name(kind, seed)
        recurrence.append(recurrence_row(kind, seed, out, ig))
        for u in tests:
            tests[u][key] = out[u]["phases"]
        if rel is None:  # F_30: the |c| the re-fits are matched against
            A = np.abs(C)
            Au = unit_rows(A, PR)
        else:
            f8.append(dict(kind=kind, seed=seed, **f8_in_f15(A, Au, np.abs(C), PR)))
        print(f"{key:<18} " + " ".join(f"{f} {'Y' if out[f]['passed'] else '.'}" for f in FUNCTIONS)
              + (f"   f_8 rank {f8[-1]['f8_rank']}/14" if rel else ""), flush=True)
    re_ = recurrence[1:]
    counts = {f: sum(r["passed"][f] for r in re_) for f in FUNCTIONS}
    counts["all"] = sum(all(r["passed"].values()) for r in re_)
    iv = max((dict(name=name(r["kind"], r["seed"]), **r["investigation_max"]) for r in re_), key=lambda x: x["enrichment"])
    print("counts over the 14 re-fits:", counts)
    return dict(
        settings=dict(frames="present transitions", threshold=frames.THRESHOLD, n_present=int(PR.sum()), n_transitions=int(PR.size),
                      dictionaries=[["published", 0, None]] + [list(r) for r in dy.REFITS], diverged_seeds=[6, 12, 13, 16],
                      criteria=dict(p_floor=P_FLOOR, min_near=MIN_NEAR, min_fold=MIN_FOLD, other_p=OTHER_P),
                      n_shift=nulls.N_SHIFT, seed=nulls.SEED),
        results=dict(bend_threshold_px=list(lat_thr), counts=counts, recurrence=recurrence, investigation_max=iv, f8_in_f15=f8),
        tests=tests, claims=claims(counts, iv, f8))


def main():
    paths.write_result("robustness", compute())


if __name__ == "__main__":
    main()
