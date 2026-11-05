"""The dictionary: which of the 15 dyadic operators are engaged, and does each engaged operator put its weight on the blocks it is
read from?"""

import numpy as np

from dlds_release.data import dyadic as dy, frames, paths
from dlds_release.methods import nulls, operators as op

ENGAGED = list(dy.SUBSTRATE + dy.GEOMETRY + dy.SOCIAL) + [7, 8]
S, D, C = "SELF", "DIST", "DIRC"
# the output rows the text reads, as (target, source) block pairs; READ_DIRC: the DIRC rows of f_9 / f_15, dashed in the
# block-profile figure; f_7 and f_8 are read through the rows of their partners f_4 and f_15
READ_ROWS = {2: [(S, S)], 3: [(S, S)], 6: [(S, S)], 4: [(D, S), (D, D)], 11: [(C, S), (C, D)], 10: [(C, S), (C, D)],
             9: [(S, S), (S, D)], 15: [(S, S), (S, D)]}
READ_DIRC = {9: [(C, S), (C, D)], 15: [(C, S), (C, D)]}
READ_PARTNER = {7: READ_ROWS[4], 8: READ_ROWS[15] + READ_DIRC[15]}


def family(m):
    return dy.FAMILY.get(m) or (f"read through f_{dy.PARTNER_OF[m]}" if m in dy.PARTNER_OF else "unused")


def compute():
    F = dy.dictionary()
    tr = dy.transitions()
    C = dy.pooled_coefficients()[:, tr.present]
    nz = 100 * (C != 0).mean(1)
    order = np.argsort(nz)[::-1]
    gap = float(nz[order[9]] / nz[order[10:]].max())
    activation = dict(nonzero_pct=nz.tolist(), positive=(C > 0).mean(1).tolist(), negative=(C < 0).mean(1).tolist(),
                      order=[int(i) + 1 for i in order], gap_rank10_rank11=gap)
    operators = {f"f_{m}": dict(op=m, family=family(m), block_profile=op.block_profile(F[m - 1]).tolist(), active=float(np.mean(C[m - 1] != 0)),
                                positive=float(np.mean(C[m - 1] > 0)), negative=float(np.mean(C[m - 1] < 0))) for m in range(1, 16)}
    rng = np.random.default_rng(nulls.SHUFFLE_SEED)
    tests = {}
    for m in ENGAGED:
        blocks = READ_PARTNER.get(m) or READ_ROWS.get(m, []) + READ_DIRC.get(m, [])
        idx = [dy.BLOCK_PAIRS.index(k) for k in blocks]
        obs, null = nulls.shuffle(lambda M: op.block_profile(M)[idx].sum(), F[m - 1], rng)
        tests[f"f_{m}"] = nulls.report(obs, null, "share of the block profile in the read blocks", f"the 729 entries of f_{m}",
                                       seed=nulls.SHUFFLE_SEED)
        operators[f"f_{m}"].update(boxes=[f"{r}<-{s}" for r, s in blocks], solid=[f"{r}<-{s}" for r, s in READ_ROWS.get(m, [])],
                                   dashed=[f"{r}<-{s}" for r, s in READ_DIRC.get(m, [])], partner=dy.PARTNER_OF.get(m))
        print(f"f_{m:<3} active {nz[m - 1]:5.1f}%, read blocks {len(blocks)}: share {obs:.3f}, null mean {null.mean():.3f}, "
              f"p {tests[f'f_{m}']['p']:.2e}")
    print(f"gap rank 10 / rank 11 = {gap:.2f}x")
    t = lambda m: tests[f"f_{m}"]
    claims = [
        dict(id="dictionary.engaged", claim="ten operators are engaged; the other five are active on under 0.5% of transitions",
             value=f"activation of the tenth / eleventh: {nz[order[9]]:.1f}% / {nz[order[10]]:.1f}% ({gap:.1f}x gap)", test="descriptive"),
        dict(id="dictionary.concentration", claim="each engaged operator puts its weight on the blocks it is read from",
             value="; ".join(f"f_{m} {t(m)['obs']:.2f} (null {t(m)['null_mean']:.2f}, p {nulls.p_text(t(m)['p'], t(m)['n_shift'])})" for m in ENGAGED),
             test=f"shuffle of the operator's entries, N {nulls.N_SHUFFLE}"),
    ]
    return dict(
        settings=dict(frames="present transitions", threshold=frames.THRESHOLD, n_present=int(tr.present.sum()), n_transitions=int(tr.present.size),
                      n_shuffle=nulls.N_SHUFFLE, shuffle_seed=nulls.SHUFFLE_SEED,
                      block_pairs=[f"{r}<-{s}" for r, s in dy.BLOCK_PAIRS], engaged=ENGAGED),
        results=dict(activation=activation, operators=operators),
        tests=dict(block_concentration=tests), claims=claims,
        display=dict(matrices={f"f_{m}": F[m - 1].tolist() for m in range(1, 16)}))


def main():
    paths.write_result("dictionary", compute())


if __name__ == "__main__":
    main()
