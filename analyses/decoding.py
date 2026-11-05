import numpy as np
from dlds_release.data import dyadic, paths
from dlds_release.methods import decoders

BEHAVIOURS = (dyadic.ATTACK, dyadic.MOUNT, dyadic.INVESTIGATION)


def compute():
    cache = decoders.Cache(paths.OUT / "analyses" / "decoding_cache.json")
    transitions = dyadic.transitions()
    masked_coefficients = dyadic.pooled_coefficients()[:, transitions.mask]
    labels, session_ids = transitions.labels[transitions.mask], transitions.session[transitions.mask]
    results, tests = {}, {}
    rng = np.random.default_rng(decoders.PAIRED_BOOTSTRAP_SEED)
    for behaviour in BEHAVIOURS:
        behaviour_name = dyadic.LABELS[behaviour]
        fold_sessions = decoders.eligible(labels, session_ids, behaviour, dyadic.ELIGIBLE[behaviour])

        def evaluate(operator_numbers):
            operator_numbers = sorted(operator_numbers)
            key = f"{behaviour_name}|" + "+".join(f"f{operator_number}" for operator_number in operator_numbers)
            features = masked_coefficients[[dyadic.index(operator_number) for operator_number in operator_numbers]].T
            return cache.get(key, features, labels, session_ids, behaviour, fold_sessions)

        print(f"{behaviour_name}: {len(fold_sessions)} sessions", flush=True)
        rungs = decoders.greedy_minimum(evaluate, dyadic.DECODED)
        rung_aucs = [evaluate(tuple(rung["ops"]))[0] for rung in rungs]
        weights = evaluate(tuple(rungs[-1]["ops"]))[1]
        bootstrap_indices = rng.integers(0, len(fold_sessions), size=(decoders.N_PAIRED_BOOTSTRAP, len(fold_sessions)))  # shared by every comparison
        tests[behaviour_name] = dict(steps=[dict(op=rungs[rung_index]["op"], **decoders.paired_difference(rung_aucs[rung_index], rung_aucs[rung_index - 1],
                                                                                                            weights, bootstrap_indices))
                                            for rung_index in range(1, len(rungs))])
        results[behaviour_name] = dict(code=behaviour, sessions=[transitions.sids[session] for session in fold_sessions],
                                       n_sessions=len(fold_sessions), rungs=rungs,
                                       per_session=dict(weights=weights.tolist(), rungs=[aucs.tolist() for aucs in rung_aucs]))
        print("  ladder: " + " -> ".join(f"f{rung['op']} {rung['auc']:.3f}" for rung in rungs))
        for step in tests[behaviour_name]["steps"]:
            print(f"    +f{step['op']:<3} {step['diff']:+.3f} [{step['lo']:+.3f}, {step['hi']:+.3f}]")
    behaviour_names = [dyadic.LABELS[behaviour] for behaviour in BEHAVIOURS]
    last_rung = lambda behaviour_name: results[behaviour_name]["rungs"][-1]
    gains_above_zero = lambda behaviour_name: [step for step in tests[behaviour_name]["steps"] if step["lo"] > 0]
    claims = [
        dict(id="decoding.all_eight", claim="how well all eight operators decode each behaviour",
             value="; ".join(f"{behaviour_name} AUC {last_rung(behaviour_name)['auc']:.3f} ± {last_rung(behaviour_name)['sd']:.3f} ({results[behaviour_name]['n_sessions']} sessions)"
                             for behaviour_name in behaviour_names),
             test=f"leave-one-session-out logistic regression; ± the s.d. over {decoders.N_BOOTSTRAP} resamples of the sessions"),
        dict(id="decoding.steps", claim="the greedy steps whose gain in AUC is above zero (paired 95% interval)",
             value="; ".join(f"{behaviour_name}: " + (", ".join(f"+f_{step['op']} {step['diff']:+.3f} [{step['lo']:+.3f}, {step['hi']:+.3f}]"
                                                      for step in gains_above_zero(behaviour_name)) or "none")
                             + " (ladder " + " -> ".join(f"f_{rung['op']}" for rung in results[behaviour_name]["rungs"]) + ")" for behaviour_name in behaviour_names),
             test=f"paired session bootstrap, N {decoders.N_PAIRED_BOOTSTRAP}"),
    ]
    return dict(
        settings=dict(label="produced frame", protocol=decoders.CACHE_PROTOCOL, candidates=list(dyadic.DECODED),
                      eligible={dyadic.LABELS[behaviour]: min_share for behaviour, min_share in dyadic.ELIGIBLE.items()},
                      model="StandardScaler + logistic regression (balanced classes, max_iter 500), leave one session out",
                      auc="held-out sessions' AUCs weighted by n_pos x n_neg", n_boot=decoders.N_BOOTSTRAP, boot_seed=0,
                      n_paired=decoders.N_PAIRED_BOOTSTRAP, paired_seed=decoders.PAIRED_BOOTSTRAP_SEED),
        results=results, tests=tests, claims=claims)


def main():
    paths.write_result("dyadic/decoding", compute())


if __name__ == "__main__":
    main()
