"""Supp. Fig. S1b,c: activation rate of the 15 operators and the block-pair profile of the ten engaged ones.

b  Share of present transitions on which each operator is active (c exactly non-zero); the gap is the ratio between the
   tenth and the eleventh rate.  The |c| > 0.05 rates are kept only to check that they give the same top ten.
c  Block-pair profile pi (Methods) of the ten engaged operators, and the share of pi inside the blocks the text reads (for f_7
   and f_8, the blocks of their partners f_4 and f_15), tested against 10,000 random permutations of the operator's 27 x 27
   entries (one generator, seed 20261021, consumed in the row order below; p = (b + 1) / (N + 1)).

Ported from the working-tree dLDS/pyscripts/supp_operator_selection_v4.py / _v5.py (same numbers).
Writes out/statistics/S1/operator_selection.json.
"""

import json

import numpy as np

from dlds_release import dyadic as dy, nulls, operators as op, paths

THR, NPERM, SEED = 0.05, 10_000, 20261021
ROWS = list(dy.SUBSTRATE + dy.GEOMETRY + dy.SOCIAL) + [7, 8]


def shuffle_test(Fm, keys, rng):
    idx = [dy.BLOCK_PAIRS.index(k) for k in keys]
    return nulls.permutation_p(lambda M: op.block_profile(M)[idx].sum(), Fm, NPERM, rng)


def main():
    F = dy.dictionary()
    tr = dy.transitions()
    C = dy.pooled_coefficients()[:, tr.present]
    n_pr, n_tot = int(tr.present.sum()), int(tr.present.size)
    nz, th = 100 * (C != 0).mean(1), 100 * (np.abs(C) > THR).mean(1)
    order = np.argsort(nz)[::-1]
    assert set(order[:10]) == set(np.argsort(th)[::-1][:10]), "the two activation definitions give different top tens"
    gap = float(nz[order[9]] / nz[order[10:]].max())

    rng = np.random.default_rng(SEED)
    rows = []
    for m in ROWS:
        obs, mu, p = shuffle_test(F[m - 1], op.read_blocks(m), rng)
        rows.append(dict(op=m, profile=op.block_profile(F[m - 1]).tolist(), boxes=[f"{r}<-{s}" for r, s in op.read_blocks(m)],
                         solid=[f"{r}<-{s}" for r, s in op.READ_ROWS.get(m, [])], dashed=[f"{r}<-{s}" for r, s in op.READ_DIRC.get(m, [])],
                         partner=dy.PARTNER_OF.get(m), share=obs, null_mean=mu, p=p))
        print(f"f_{m:<3} boxes {len(op.read_blocks(m))}: share {obs:.3f}, null mean {mu:.3f}, p {p:.2e}")
    out = paths.out_dir("statistics", "S1") / "operator_selection.json"
    out.write_text(json.dumps(dict(
        present_transitions=n_pr, transitions=n_tot, activation_nonzero_pct=nz.tolist(), activation_abs_gt_005_pct=th.tolist(),
        order=[int(i) + 1 for i in order], gap_rank10_rank11=gap, vmax_99pct_abs_F=float(np.percentile(np.abs(F), 99)),
        block_pairs=[f"{r}<-{s}" for r, s in dy.BLOCK_PAIRS], nperm=NPERM, seed=SEED, profile_rows=rows), indent=1))
    print(f"present transitions {n_pr:,} of {n_tot:,}; gap rank 10 / rank 11 = {gap:.2f}x; wrote {out}")


if __name__ == "__main__":
    main()
