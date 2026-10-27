"""Supp. Fig. S2 (and the recurrence counts quoted in its caption, the Results and the Discussion): does each operator function recur
when the dictionary is re-fitted from a new random initialisation?

Dictionaries: the published F_30 and the 14 re-fits of dyadic.REFITS (two on all frames, twelve on 350 snippets per iteration; the
same hyperparameters; seeds 6, 12, 13 and 16 diverged).  No dictionary is matched to F_30: each function is looked for in every
dictionary by the criteria below, and F_30's own values only calibrate the bend threshold.

The functions and their criteria are in dlds_release/refits.py (Methods, Re-fitted dictionaries).  OTHER_P = 0.01 for attack and
mount (user 2026-10-26: at 0.05 F_30's own f_15+ fails through a 1.17-fold 'other' enrichment, p = 0.035).

Panels a, b (attack) and c, d (mount): F_30's f_15+ and f_9+, and four of the re-fits in which both units recur (the four whose
weaker unit has the largest pose read-out |cos|), each with its passing phase of largest enrichment / null mean.

Ported from the working-tree dLDS/pyscripts/diag_functional_recurrence.py (+ diag_mount_specific_refits_present.py,
diag_mount_refits_present.py) and supp_dictionary_robustness.py.  Writes out/statistics/S2/dictionary_robustness.json.
"""

import json

from dlds_release import dyadic as dy, frames, paths, readout, refits

I15, I9 = 14, 8  # F_30's attack- and mount-specific slots (f_15, f_9)


def cell(F, C, tr, near, k, sg, b, test):
    """one dictionary's phase for the operator panels: matrix (phase made positive), pose read-out, enrichment and coverage"""
    Fk, ck = F[k] * sg, C[k] * sg
    r = readout.readout(dy.readout_block(Fk, "row"), "row", ck, tr.XI, tr.XO, tr.present, frames.THRESHOLD, frames.POSE_FRAME)
    on_near = tr.present & (ck > 0) & near
    return dict(op=k + 1, sign=sg, F=Fk.tolist(), pose=r["+"]["mean"].tolist(), d_emp=r["+"]["d_emp"].tolist(),
                u_row=r["d_pred"].tolist(), cos=r["+"]["cos"], n=r["+"]["n"],
                cover=float((on_near & (tr.labels == b)).sum() / (near & (tr.labels == b)).sum()),
                enrichment=test["enrichment"], null_mean=test["null_mean"], p=test["p"])


def main():
    tr = dy.transitions()
    rows, lat_thr, keep = [], None, {}
    for kind, seed, rel in [("published", 0, None)] + dy.REFITS:
        cs_dir = None if rel is None else dy.refit_dir(rel)
        F, C = dy.dictionary(cs_dir), dy.pooled_coefficients(cs_dir)
        out, lat_thr, ig, near = refits.functions(F, C, tr, lat_thr)
        rows.append(dict(kind=kind, seed=seed, **{f: out[f]["passed"] for f in ("hold", "bend", "gate", "compass", "attack", "mount")},
                         attack_005=out["attack"]["passed_005"], mount_005=out["mount"]["passed_005"], gate_op=int(ig + 1), detail=out))
        keep[(kind, seed)] = (F, C, near, out)
        iv = out["investigation_max"]
        print(f"{kind:<10} seed {seed:>2}: " + " ".join(f"{f} {'Y' if rows[-1][f] else '.'}" for f in ("hold", "bend", "gate", "compass", "attack", "mount"))
              + f"   largest near investigation enrichment f_{iv['op']}{'+' if iv['sign'] > 0 else '-'} {iv['enrichment']:.2f}x", flush=True)

    def best(out, name):
        ok = [x for x in out[name]["phases"] if x["passed"]]
        return max(ok, key=lambda x: x["enrichment"] / x["null_mean"]) if ok else None

    def column(kind, seed, a, m):
        F, C, near, _ = keep[(kind, seed)]
        return dict(kind=kind, seed=seed, attack=cell(F, C, tr, near, a["op"] - 1, a["sign"], dy.ATTACK, a),
                    mount=cell(F, C, tr, near, m["op"] - 1, m["sign"], dy.MOUNT, m))

    cand = []
    for kind, seed, _ in dy.REFITS:
        a, m = best(keep[(kind, seed)][3], "attack"), best(keep[(kind, seed)][3], "mount")
        if a and m:
            col = column(kind, seed, a, m)
            cand.append((min(col["attack"]["cos"], col["mount"]["cos"]), col))
    cand.sort(key=lambda t: -t[0])
    out0 = keep[("published", 0)][3]
    a0 = next(x for x in out0["attack"]["phases"] if (x["op"], x["sign"]) == (I15 + 1, 1))
    m0 = next(x for x in out0["mount"]["phases"] if (x["op"], x["sign"]) == (I9 + 1, 1))
    assert best(out0, "attack") is a0 and best(out0, "mount") is m0, "F_30's strongest passing phases are expected to be f_15+ / f_9+"
    cells = [column("published", 0, a0, m0)] + [col for _, col in cand[:4]]
    re_ = rows[1:]
    counts = {f: sum(r[f] for r in re_) for f in ("hold", "bend", "gate", "compass", "attack", "mount")}
    counts["both"] = len(cand)
    print("counts over the 14 re-fits:", counts)
    print("drawn:", [(c["kind"], c["seed"]) for c in cells[1:]])
    out = paths.out_dir("statistics", "S2") / "dictionary_robustness.json"
    out.write_text(json.dumps(dict(bend_threshold_px=list(lat_thr), counts=counts, recurrence=rows,
                                   investigation_max_refits=max((r["detail"]["investigation_max"] for r in re_), key=lambda x: x["enrichment"]),
                                   both_units=[[c["kind"], c["seed"], sc] for sc, c in cand], cells=cells,
                                   xbar=tr.XI[:, tr.present].mean(1).tolist()), indent=1, default=float))
    print("wrote", out)


if __name__ == "__main__":
    main()
