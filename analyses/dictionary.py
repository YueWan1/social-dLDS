import numpy as np
from dlds_release.data import dyadic, frames, paths, single
from dlds_release.methods import nulls, operators


def family(dataset, operator_number):
    families, partner_of = getattr(dataset, "FAMILY", {}), getattr(dataset, "PARTNER_OF", {})
    return families.get(operator_number) or (f"read through f_{partner_of[operator_number]}" if operator_number in partner_of else "unused")


def compute(dataset):
    dictionary, transitions = dataset.dictionary(), dataset.transitions()
    masked_coefficients = dataset.pooled_coefficients()[:, transitions.mask]
    active_percent, usage = 100 * (masked_coefficients != 0).mean(1), operators.usage(masked_coefficients)
    activation_order, n_engaged = np.argsort(active_percent)[::-1], len(dataset.ENGAGED)
    activation_gap = float(active_percent[activation_order[n_engaged - 1]] / active_percent[activation_order[n_engaged:]].max())
    activation = dict(nonzero_pct=active_percent.tolist(), positive=(masked_coefficients > 0).mean(1).tolist(),
                      negative=(masked_coefficients < 0).mean(1).tolist(), order=[dataset.NAMES[slot] for slot in activation_order],
                      gap=activation_gap, usage=usage.tolist(),
                      usage_order=[dataset.NAMES[slot] for slot in np.argsort(-usage, kind="stable")])
    operator_results = {}
    for operator_number in dataset.NAMES:
        coefficients = masked_coefficients[dataset.index(operator_number)]
        operator_results[f"f_{operator_number}"] = dict(op=operator_number, family=family(dataset, operator_number),
                                                        active=float(np.mean(coefficients != 0)), positive=float(np.mean(coefficients > 0)),
                                                        negative=float(np.mean(coefficients < 0)))
    tests = {}
    if len(dataset.BLOCKS) > 1:
        rng = np.random.default_rng(nulls.SHUFFLE_SEED)
        for operator_number in dataset.NAMES:
            operator_results[f"f_{operator_number}"]["block_profile"] = operators.block_profile(
                dictionary[dataset.index(operator_number)], dataset.BLOCKS).tolist()
        for operator_number in dataset.ENGAGED:
            key = f"f_{operator_number}"
            read_blocks = (dataset.READ_PARTNER.get(operator_number)
                           or dataset.READ_ROWS.get(operator_number, []) + dataset.READ_DIRC.get(operator_number, []))
            observed, null = operators.concentration_test(dictionary[dataset.index(operator_number)], dataset.BLOCKS, read_blocks, rng)
            tests[key] = nulls.report(observed, null, "share of the block profile in the read blocks",
                                      f"the {dictionary[0].size} entries of {key}", seed=nulls.SHUFFLE_SEED)
            operator_results[key].update(boxes=[f"{target}<-{source}" for target, source in read_blocks],
                                         solid=[f"{target}<-{source}" for target, source in dataset.READ_ROWS.get(operator_number, [])],
                                         dashed=[f"{target}<-{source}" for target, source in dataset.READ_DIRC.get(operator_number, [])],
                                         partner=dataset.PARTNER_OF.get(operator_number))
            print(f"{key:<5} active {active_percent[dataset.index(operator_number)]:5.1f}%, read blocks {len(read_blocks)}: "
                  f"share {observed:.3f}, null mean {null.mean():.3f}, p {tests[key]['p']:.2e}")
    print(f"{dataset.NAME}: gap rank {n_engaged} / rank {n_engaged + 1} = {activation_gap:.2f}x; usage of the engaged: "
          + ", ".join(f"f_{operator_number} {100 * usage[dataset.index(operator_number)]:.1f}%" for operator_number in dataset.ENGAGED))
    claims = [
        dict(id="dictionary.engaged", claim=f"{n_engaged} of the {len(dataset.NAMES)} operators are engaged",
             value=f"activation of rank {n_engaged} / {n_engaged + 1}: {active_percent[activation_order[n_engaged - 1]]:.1f}% / "
                   f"{active_percent[activation_order[n_engaged]]:.1f}% ({activation_gap:.1f}x gap)", test="descriptive"),
        dict(id="dictionary.usage", claim="the share of the coefficient mass the engaged operators carry",
             value=", ".join(f"f_{operator_number} {100 * usage[dataset.index(operator_number)]:.1f}%" for operator_number in dataset.ENGAGED),
             test="descriptive"),
    ]
    if tests:
        test_of = lambda operator_number: tests[f"f_{operator_number}"]
        claims.append(dict(id="dictionary.concentration", claim="each engaged operator puts its weight on the blocks it is read from",
                           value="; ".join(f"f_{operator_number} {test_of(operator_number)['obs']:.2f} (null {test_of(operator_number)['null_mean']:.2f}, "
                                           f"p {nulls.format_p(test_of(operator_number)['p'], test_of(operator_number)['n_shift'])})"
                                           for operator_number in dataset.ENGAGED),
                           test=f"shuffle of the operator's entries, N {nulls.N_SHUFFLES}"))
    return dict(
        settings=dict(threshold=frames.THRESHOLD, n_transitions=int(transitions.mask.sum()), n_shuffle=nulls.N_SHUFFLES,
                      shuffle_seed=nulls.SHUFFLE_SEED,
                      block_pairs=[f"{target}<-{source}" for target in dataset.BLOCKS for source in dataset.BLOCKS],
                      engaged=list(dataset.ENGAGED)),
        results=dict(activation=activation, operators=operator_results),
        tests=dict(block_concentration=tests), claims=claims,
        display=dict(matrices={f"f_{operator_number}": dictionary[dataset.index(operator_number)].tolist()
                               for operator_number in dataset.NAMES}))


def main():
    for dataset in (dyadic, single):
        paths.write_result(f"{dataset.NAME}/dictionary", compute(dataset))


if __name__ == "__main__":
    main()
