"""Analysis: do the functions of the paper recur when the dictionary is re-fitted from a new random initialisation?

Dictionaries: F_30 and the 14 re-fits of dyadic.REFITS (two on all frames, twelve on 350 snippets per iteration; the same
hyperparameters; seeds 6, 12, 13 and 16 diverged).  No re-fit is matched to F_30 operator by operator: each function is looked for in
every dictionary on its own, and F_30 only calibrates the bend threshold.

  recurrence      forward hold, bend substrate, distance gate, bearing compass, attack- and mount-specific phase in each dictionary
                  (refits.functions, criteria in its header; Methods, Re-fitted dictionaries); the counts over the 14 re-fits
                  TEST (attack, mount): the circular-shift null of the phase indicator on the near frames (nulls.circular_shift_enrichment,
                  N = nulls.N_SHIFT, seed nulls.SEED), upper tail at the floor p; no other label at p < OTHER_P = 0.01 (at 0.05, F_30's
                  own f_15+ fails through a 1.17-fold enrichment of 'other', p = 0.035); the label still at p <= 0.01 with the session
                  that gives the phase most of its near label frames left out
  investigation   the largest near-frame investigation enrichment of any phase in the 14 re-fits (same null)
  units           the re-fits in which both units recur, ranked by the smaller action-prediction |cos| of their attack and mount phases
                  (each the passing phase of largest enrichment / null mean; action_prediction.phases of the SELF row); F_30's are f_15+, f_9+
  f_8 in f_15     in each re-fit, the operator j whose |c| best matches |c_15| (Pearson r over the pooled present transitions); r of
                  |c_j| with |c_15|, with |c_15| + |c_8| and with |c_15| plus each other canonical operator, and f_8's rank among the
                  14 additions (descriptive, no labels)
Frames: present transitions; active = exactly non-zero; near = the dictionary's own gate exactly zero; poses on x_{t+1}.
Needs the re-fitted coefficients (bash reproduce.sh refits).  Writes out/analyses/robustness.json (settings, results, tests, claims;
display: the matrices and action predictions of F_30 and of the N_DRAWN re-fits with the largest score).
"""

import numpy as np

from dlds_release.data import dyadic as dy, frames, paths
from dlds_release.methods import action_prediction as ap, nulls, refits

FUNCTIONS = ("hold", "bend", "gate", "compass", "attack", "mount")
UNITS = (("attack", dy.ATTACK), ("mount", dy.MOUNT))
I8, I9, I15 = 7, 8, 14  # f_8, f_9, f_15
N_DRAWN = 4


def name(kind, seed):
    return "F_30" if kind == "published" else f"{kind} seed {seed}"


def best(out, unit):
    """the passing phase of largest enrichment / null mean, or None"""
    ok = [x for x in out[unit]["phases"] if x["passed"]]
    return max(ok, key=lambda x: x["test"]["obs"] / x["test"]["null_mean"]) if ok else None


def unit_cell(F, C, tr, near, ph, b):
    """one dictionary's attack or mount phase: (its numbers, its matrix made positive and its action prediction for the figure)"""
    k, sg = ph["op"] - 1, ph["sign"]
    Fk, ck = F[k] * sg, C[k] * sg
    r = ap.phases(dy.prediction_block(Fk, "row"), "row", ck, tr.XI, tr.XO, tr.present, frames.THRESHOLD, frames.POSE_FRAME)
    on_near = tr.present & (ck > 0) & near
    t = ph["test"]
    summary = dict(op=k + 1, sign=sg, cos=r["+"]["cos"], n=r["+"]["n"], enrichment=t["obs"], null_mean=t["null_mean"], p=t["p"],
                   cover=float((on_near & (tr.labels == b)).sum() / (near & (tr.labels == b)).sum()))
    return summary, dict(F=Fk.tolist(), pose=r["+"]["mean"].tolist(), d_emp=r["+"]["d_emp"].tolist(), u_row=r["d_pred"].tolist())


def unit_rows(X, mask):
    """the rows of X on the mask, centred and scaled to norm 1 (a dot product of two rows is their Pearson r)"""
    X = X[:, mask] - X[:, mask].mean(1, keepdims=True)
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def f8_in_f15(A, Au, B, PR):
    """A, Au: |c| of F_30 and its unit rows; B: |c| of a re-fit.  The re-fit operator j closest to |c_15|, and r of |c_j| with |c_15|
    plus each other canonical operator"""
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
    """one dictionary's row of the recurrence table: which functions pass, and what passed"""
    return dict(kind=kind, seed=seed, passed={f: out[f]["passed"] for f in FUNCTIONS}, passed_005={u: out[u]["passed_005"] for u, _ in UNITS},
                gate_op=int(ig + 1), hold=out["hold"]["ops"], gate=out["gate"]["ops"], bend={s: out["bend"][s] for s in ("left", "right")},
                compass=out["compass"]["axes"], investigation_max=out["investigation_max"])


def units_entry(kind, seed, F, C, tr, near, a, m):
    """a dictionary in which both units recur: their numbers with the score (the smaller |cos|), and what the figure draws"""
    cells = {u: unit_cell(F, C, tr, near, ph, b) for (u, b), ph in zip(UNITS, (a, m))}
    entry = dict(kind=kind, seed=seed, score=min(cells["attack"][0]["cos"], cells["mount"][0]["cos"]), **{u: c[0] for u, c in cells.items()})
    return entry, dict(kind=kind, seed=seed, **{u: c[1] for u, c in cells.items()})


def claims(counts, iv, units, f8):
    cos = [u["score"] for u in units[1:]]
    return [
        dict(id="robustness.recurrence", claim="how many of the 14 re-fits each function of F_30 recurs in",
             value=", ".join(f"{f} {counts[f]}" for f in FUNCTIONS) + f", attack and mount both {counts['both']} of 14; F_30 has all six",
             test="hold, bend, gate, compass: criteria on the matrix and the activation; attack, mount: circular shift of the phase "
                  f"indicator on the near frames, N {nulls.N_SHIFT}, at the floor p, no other label at p < {refits.OTHER_P}, kept "
                  "with the top session left out"),
        dict(id="robustness.investigation", claim="the largest near-frame investigation enrichment of any phase in the 14 re-fits",
             value=f"{iv['enrichment']:.2f}x (f_{iv['op']}{'+' if iv['sign'] > 0 else '-'}, {iv['name']}; null mean {iv['null_mean']:.2f}, "
                   f"p {nulls.p_text(iv['p'], nulls.N_SHIFT)}), under the {refits.MIN_FOLD:g}-fold asked of an attack or mount phase",
             test=f"circular shift of the phase indicator, N {nulls.N_SHIFT}"),
        dict(id="robustness.units", claim="the action prediction of the attack and mount phases of the re-fits in which both recur",
             value=f"smaller |cos| {min(cos):.2f}-{max(cos):.2f} over {len(cos)} re-fits; F_30 f_15+ {units[0]['attack']['cos']:.2f}, "
                   f"f_9+ {units[0]['mount']['cos']:.2f}", test="descriptive"),
        dict(id="robustness.f8_in_f15", claim="whether f_8 is the operator that, added to |c_15|, best matches the re-fit operator closest to f_15",
             value=f"f_8 first of 14 additions in {sum(r['f8_rank'] == 1 for r in f8)} of 14 re-fits; |c_15| + |c_8| above |c_15| alone in "
                   f"{sum(r['r15_8'] > r['r15'] for r in f8)} of 14", test="descriptive"),
    ]


def main():
    tr = dy.transitions()
    PR = tr.present
    recurrence, tests, units, drawn, f8 = [], {u: {} for u, _ in UNITS}, [], {}, []
    lat_thr = None
    for kind, seed, rel in [("published", 0, None)] + dy.REFITS:
        cs_dir = None if rel is None else dy.refit_dir(rel)
        F, C = dy.dictionary(cs_dir), dy.pooled_coefficients(cs_dir)
        out, lat_thr, ig, near = refits.functions(F, C, tr, lat_thr)
        key = name(kind, seed)
        recurrence.append(recurrence_row(kind, seed, out, ig))
        for u, _ in UNITS:
            tests[u][key] = out[u]["phases"]
        a, m = best(out, "attack"), best(out, "mount")
        if rel is None:  # F_30: its units, and the |c| the re-fits are matched against
            assert (a["op"], a["sign"], m["op"], m["sign"]) == (I15 + 1, 1, I9 + 1, 1), "F_30's units are expected to be f_15+ and f_9+"
            A = np.abs(C)
            Au = unit_rows(A, PR)
        else:
            f8.append(dict(kind=kind, seed=seed, **f8_in_f15(A, Au, np.abs(C), PR)))
        if a and m:
            entry, drawn[key] = units_entry(kind, seed, F, C, tr, near, a, m)
            units.append(entry)
        print(f"{key:<18} " + " ".join(f"{f} {'Y' if out[f]['passed'] else '.'}" for f in FUNCTIONS)
              + (f"   f_8 rank {f8[-1]['f8_rank']}/14" if rel else ""), flush=True)
    units = units[:1] + sorted(units[1:], key=lambda u: -u["score"])
    re_ = recurrence[1:]
    counts = {f: sum(r["passed"][f] for r in re_) for f in FUNCTIONS}
    counts["both"] = len(units) - 1
    iv = max((dict(name=name(r["kind"], r["seed"]), **r["investigation_max"]) for r in re_), key=lambda x: x["enrichment"])
    print("counts over the 14 re-fits:", counts)
    print("drawn:", [name(u["kind"], u["seed"]) for u in units[1:1 + N_DRAWN]])
    paths.write_result("robustness", dict(
        settings=dict(frames="present transitions", threshold=frames.THRESHOLD, n_present=int(PR.sum()), n_transitions=int(PR.size),
                      dictionaries=[["published", 0, None]] + [list(r) for r in dy.REFITS], diverged_seeds=[6, 12, 13, 16],
                      criteria=dict(p_floor=refits.P_FLOOR, min_near=refits.MIN_NEAR, min_fold=refits.MIN_FOLD, other_p=refits.OTHER_P),
                      n_shift=nulls.N_SHIFT, seed=nulls.SEED, n_drawn=N_DRAWN),
        results=dict(bend_threshold_px=list(lat_thr), counts=counts, recurrence=recurrence, investigation_max=iv, units=units, f8_in_f15=f8),
        tests=tests, claims=claims(counts, iv, units, f8),
        display=dict(drawn=[drawn[name(u["kind"], u["seed"])] for u in units[:1 + N_DRAWN]], xbar=tr.XI[:, PR].mean(1).tolist(),
                     self_px=dy.self_px().tolist())))


if __name__ == "__main__":
    main()
