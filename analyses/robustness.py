"""Do the functions of F_30 recur in the 14 dictionaries re-fitted from new random initialisations?
Needs the re-fitted coefficients (bash reproduce.sh data, or bash fit.sh refits)."""

import numpy as np

from dlds_release.data import dyadic as dy, frames, paths
from dlds_release.methods import nulls, refits

FUNCTIONS = ("hold", "bend", "gate", "compass", "attack", "mount")
I8, I15 = 7, 14  # f_8, f_15


def name(kind, seed):
    return "F_30" if kind == "published" else f"{kind} seed {seed}"


def unit_rows(X, mask):
    """the rows of X on the mask, centred and scaled to norm 1 (a dot product of two rows is their Pearson r)"""
    X = X[:, mask] - X[:, mask].mean(1, keepdims=True)
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def f8_in_f15(A, Au, B, PR):
    """A, Au: |c| of F_30 and its unit rows; B: |c| of a re-fit.  The re-fit operator j closest to |c_15|, and r of |c_j|
    with |c_15| plus each other canonical operator"""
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
    return dict(kind=kind, seed=seed, passed={f: out[f]["passed"] for f in FUNCTIONS}, gate_op=int(ig + 1), hold=out["hold"]["ops"], gate=out["gate"]["ops"], bend={s: out["bend"][s] for s in ("left", "right")},
                compass=out["compass"]["axes"], investigation_max=out["investigation_max"])


def claims(counts, iv, f8):
    return [
        dict(id="robustness.recurrence", claim="how many of the 14 re-fits each function of F_30 recurs in",
             value=", ".join(f"{f} {counts[f]}" for f in FUNCTIONS) + f", all six {counts['all']} of 14; F_30 has all six",
             test="hold, bend, gate, compass: criteria on the matrix and the activation; attack, mount: circular shift of the phase "
                  f"indicator on the near frames, N {nulls.N_SHIFT}, at the floor p, no other label at p < {refits.OTHER_P}, kept "
                  "with the top session left out"),
        dict(id="robustness.investigation", claim="the largest near-frame investigation enrichment of any phase in the 14 re-fits",
             value=f"{iv['enrichment']:.2f}x (f_{iv['op']}{'+' if iv['sign'] > 0 else '-'}, {iv['name']}; null mean {iv['null_mean']:.2f}, "
                   f"p {nulls.p_text(iv['p'], nulls.N_SHIFT)}), under the {refits.MIN_FOLD:g}-fold asked of an attack or mount phase",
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
        cs_dir = None if rel is None else dy.refit_dir(rel)
        F, C = dy.dictionary(cs_dir), dy.pooled_coefficients(cs_dir)
        out, lat_thr, ig, _ = refits.functions(F, C, tr, lat_thr)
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
                      criteria=dict(p_floor=refits.P_FLOOR, min_near=refits.MIN_NEAR, min_fold=refits.MIN_FOLD, other_p=refits.OTHER_P),
                      n_shift=nulls.N_SHIFT, seed=nulls.SEED),
        results=dict(bend_threshold_px=list(lat_thr), counts=counts, recurrence=recurrence, investigation_max=iv, f8_in_f15=f8),
        tests=tests, claims=claims(counts, iv, f8))


def main():
    paths.write_result("robustness", compute())


if __name__ == "__main__":
    main()
