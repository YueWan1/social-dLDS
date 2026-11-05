"""The dictionary of each dataset: which operators are engaged and how much of the coefficient mass they carry, and (with several
blocks) does each engaged operator put its weight on the blocks it is read from?"""

import numpy as np

from dlds_release.data import dyadic, frames, paths, single
from dlds_release.methods import nulls, operators as op


def family(ds, m):
    families, partners = getattr(ds, "FAMILY", {}), getattr(ds, "PARTNER_OF", {})
    return families.get(m) or (f"read through f_{partners[m]}" if m in partners else "unused")


def compute(ds):
    F, tr = ds.dictionary(), ds.transitions()
    C = ds.pooled_coefficients()[:, tr.mask]
    nz, usage = 100 * (C != 0).mean(1), op.usage(C)
    order, k = np.argsort(nz)[::-1], len(ds.ENGAGED)
    gap = float(nz[order[k - 1]] / nz[order[k:]].max())
    activation = dict(nonzero_pct=nz.tolist(), positive=(C > 0).mean(1).tolist(), negative=(C < 0).mean(1).tolist(),
                      order=[ds.NAMES[i] for i in order], gap=gap, usage=usage.tolist(),
                      usage_order=[ds.NAMES[i] for i in np.argsort(-usage, kind="stable")])
    operators = {f"f_{m}": dict(op=m, family=family(ds, m), active=float(np.mean(C[ds.index(m)] != 0)), positive=float(np.mean(C[ds.index(m)] > 0)),
                                negative=float(np.mean(C[ds.index(m)] < 0))) for m in ds.NAMES}
    tests = {}
    if len(ds.BLOCKS) > 1:
        rng = np.random.default_rng(nulls.SHUFFLE_SEED)
        for m in ds.NAMES:
            operators[f"f_{m}"]["block_profile"] = op.block_profile(F[ds.index(m)], ds.BLOCKS).tolist()
        for m in ds.ENGAGED:
            blocks = ds.READ_PARTNER.get(m) or ds.READ_ROWS.get(m, []) + ds.READ_DIRC.get(m, [])
            obs, null = op.concentration_test(F[ds.index(m)], ds.BLOCKS, blocks, rng)
            tests[f"f_{m}"] = nulls.report(obs, null, "share of the block profile in the read blocks", f"the {F[0].size} entries of f_{m}",
                                           seed=nulls.SHUFFLE_SEED)
            operators[f"f_{m}"].update(boxes=[f"{r}<-{s}" for r, s in blocks], solid=[f"{r}<-{s}" for r, s in ds.READ_ROWS.get(m, [])],
                                       dashed=[f"{r}<-{s}" for r, s in ds.READ_DIRC.get(m, [])], partner=ds.PARTNER_OF.get(m))
            print(f"f_{m:<3} active {nz[ds.index(m)]:5.1f}%, read blocks {len(blocks)}: share {obs:.3f}, null mean {null.mean():.3f}, "
                  f"p {tests[f'f_{m}']['p']:.2e}")
    print(f"{ds.NAME}: gap rank {k} / rank {k + 1} = {gap:.2f}x; usage of the engaged: "
          + ", ".join(f"f_{m} {100 * usage[ds.index(m)]:.1f}%" for m in ds.ENGAGED))
    claims = [
        dict(id="dictionary.engaged", claim=f"{k} of the {len(ds.NAMES)} operators are engaged",
             value=f"activation of rank {k} / {k + 1}: {nz[order[k - 1]]:.1f}% / {nz[order[k]]:.1f}% ({gap:.1f}x gap)", test="descriptive"),
        dict(id="dictionary.usage", claim="the share of the coefficient mass the engaged operators carry",
             value=", ".join(f"f_{m} {100 * usage[ds.index(m)]:.1f}%" for m in ds.ENGAGED), test="descriptive"),
    ]
    if tests:
        t = lambda m: tests[f"f_{m}"]
        claims.append(dict(id="dictionary.concentration", claim="each engaged operator puts its weight on the blocks it is read from",
                           value="; ".join(f"f_{m} {t(m)['obs']:.2f} (null {t(m)['null_mean']:.2f}, p {nulls.p_text(t(m)['p'], t(m)['n_shift'])})"
                                           for m in ds.ENGAGED), test=f"shuffle of the operator's entries, N {nulls.N_SHUFFLE}"))
    return dict(
        settings=dict(frames=ds.FRAMES, threshold=frames.THRESHOLD, n_present=int(tr.mask.sum()), n_transitions=int(tr.mask.size),
                      n_shuffle=nulls.N_SHUFFLE, shuffle_seed=nulls.SHUFFLE_SEED, block_pairs=[f"{r}<-{s}" for r in ds.BLOCKS for s in ds.BLOCKS],
                      engaged=list(ds.ENGAGED)),
        results=dict(activation=activation, operators=operators),
        tests=dict(block_concentration=tests), claims=claims,
        display=dict(matrices={f"f_{m}": F[ds.index(m)].tolist() for m in ds.NAMES}))


def main():
    for ds in (dyadic, single):
        paths.write_result(f"{ds.NAME}/dictionary", compute(ds))


if __name__ == "__main__":
    main()
