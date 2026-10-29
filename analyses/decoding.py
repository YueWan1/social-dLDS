"""Analysis: how well the operators decode attack, mount and investigation, and which operators the decoding needs.

  decoding        one behaviour against the rest, from the signed coefficients of the eight candidate operators (decoding.CANDIDATES:
                  the seven analysed operators and f_10) on the present transitions, label of the produced frame; leave one session
                  out (StandardScaler + logistic regression with balanced classes), on the sessions where the behaviour fills at
                  least decoding.ELIGIBLE of the transitions; AUC = the held-out sessions' AUCs weighted by n_pos x n_neg, its error
                  the s.d. over decoding.N_BOOT resamples of the sessions (seed 0)
  ladder          greedy minimum (decoding.greedy_minimum): the single operator with the lowest AUC first (f_10 when within one
                  bootstrap s.d. of the lowest), then at each step the addition that gives the lowest AUC, until all eight are in
  comparisons     TEST: paired session bootstrap (decoding.N_PAIRED resamples of the sessions, seed decoding.PAIRED_SEED, one resample
                  matrix per behaviour, shared by every comparison of that behaviour): each greedy step (rung against the rung before)
                  and every rung against all eight; the difference in weighted AUC, its 95% interval, P(difference >= 0) and the
                  share of sessions where the larger set is higher.  Not a null test: it asks how sure the difference is.
Per-set per-session AUCs are cached in out/analyses/decoding_cache.json (decoding.cache(); without it the fits take about 100 s with
decoding.N_JOBS = 12 workers).
The keypoint-MoSeq references (kpms/analyses/decoding_syllables.py) read this analysis.  Writes out/analyses/decoding.json
(settings, results, tests, claims).
"""

import numpy as np

from dlds_release.data import dyadic as dy, paths
from dlds_release.methods import decoding as dec

BEHAVIOURS = (dy.ATTACK, dy.MOUNT, dy.INVESTIGATION)


def main():
    cache = dec.cache()
    tr = dy.transitions()
    C = dy.pooled_coefficients()[:, tr.present]
    labels, session = tr.labels[tr.present], tr.session[tr.present]
    results, tests = {}, {}
    rng = np.random.default_rng(dec.PAIRED_SEED)
    for b in BEHAVIOURS:
        name = dy.LABELS[b]
        sessions = dec.eligible(labels, session, len(tr.sids), b)

        def evaluate(ops):
            ops = sorted(ops)
            return cache.get(f"{name}|" + "+".join(f"f{o}" for o in ops), C[[o - 1 for o in ops]].T, labels, session, sessions, b)

        print(f"{name}: {len(sessions)} sessions", flush=True)
        rungs, note = dec.greedy_minimum(evaluate)
        A = [evaluate(tuple(g["ops"]))[0] for g in rungs]
        W = evaluate(tuple(rungs[-1]["ops"]))[1]
        idx = dec.paired_draws(rng, len(sessions))
        tests[name] = dict(steps=[dict(op=rungs[r]["op"], **dec.paired_difference(A[r], A[r - 1], W, idx)) for r in range(1, len(rungs))],
                           to_all=[dict(rung=r + 1, **dec.paired_difference(A[-1], A[r], W, idx)) for r in range(len(rungs) - 1)])
        results[name] = dict(code=b, sessions=[tr.sids[s] for s in sessions], n_sessions=len(sessions), rungs=rungs, tie_rule=note,
                             per_session=dict(weights=W.tolist(), rungs=[a.tolist() for a in A]))
        print("  ladder: " + " -> ".join(f"f{g['op']} {g['auc']:.3f}" for g in rungs) + (f"  ({note})" if note else ""))
        for d in tests[name]["steps"]:
            print(f"    +f{d['op']:<3} {d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]")
    names = [dy.LABELS[b] for b in BEHAVIOURS]
    last = lambda n: results[n]["rungs"][-1]
    up = lambda n: [d for d in tests[n]["steps"] if d["lo"] > 0]
    claims = [
        dict(id="decoding.all_eight", claim="how well all eight operators decode each behaviour",
             value="; ".join(f"{n} AUC {last(n)['auc']:.3f} ± {last(n)['sd']:.3f} ({results[n]['n_sessions']} sessions)" for n in names),
             test=f"leave-one-session-out logistic regression; ± the s.d. over {dec.N_BOOT} resamples of the sessions"),
        dict(id="decoding.steps", claim="the greedy steps whose gain in AUC is above zero (paired 95% interval)",
             value="; ".join(f"{n}: " + (", ".join(f"+f_{d['op']} {d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]" for d in up(n)) or "none")
                             + " (ladder " + " -> ".join(f"f_{g['op']}" for g in results[n]["rungs"]) + ")" for n in names),
             test=f"paired session bootstrap, N {dec.N_PAIRED}"),
    ]
    paths.write_result("decoding", dict(
        settings=dict(frames="present transitions", label="produced frame", protocol=dec.PROTOCOL, candidates=list(dec.CANDIDATES),
                      first=dec.FIRST, eligible={dy.LABELS[b]: v for b, v in dec.ELIGIBLE.items()},
                      model="StandardScaler + logistic regression (balanced classes, max_iter 500), leave one session out",
                      auc="held-out sessions' AUCs weighted by n_pos x n_neg", n_boot=dec.N_BOOT, boot_seed=0, n_paired=dec.N_PAIRED,
                      paired_seed=dec.PAIRED_SEED),
        results=results, tests=tests, claims=claims))


if __name__ == "__main__":
    main()
