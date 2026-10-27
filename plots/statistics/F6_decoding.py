"""Fig 6f and result_8:49-60: decoding attack, mount and investigation from the operators (greedy-minimum ladder) and from the
keypoint-MoSeq syllables, on the frames of the Methods (decoding.py: present transitions, label of the produced frame).

  f   per behaviour, the greedy-minimum ladder over the eight candidate operators (AUC and bootstrap s.d. of every rung, and of every
      candidate tried at each rung); the syllable references: the substantive syllables enriched in the behaviour (syllables.py, z > 2)
      and all 28, one-hot
  text  paired session bootstrap (N_PAIRED resamples, seed 20261022; one resample matrix per behaviour for every quantity): all eight
      operators against each syllable set (difference, 95% interval, P(difference >= 0), share of sessions where the syllables score
      higher); every greedy step; every rung against all eight

Ported from figure 6/make_decoder_ladder_greedy_figs.py, make_decoder_ladder_within_figs.py and decoder_greedy_claims_bootstrap.py,
which paired c_t with the label of frame t on all frames with cleaned labels.  Per-set per-session AUCs are cached in
out/statistics/F6/decoding_cache.json (delete it to recompute; about 15 min on 12 cores).  Writes out/statistics/F6/decoding.json.
"""

# regression: slow (about 15 min without the cache)
# requires: moseq_dyadic
import json

import numpy as np

from dlds_release import decoding as dec, dyadic as dy, paths, syllables as syl

N_PAIRED, PAIRED_SEED = 10000, 20261022
BEHAVIOURS = (dy.ATTACK, dy.MOUNT, dy.INVESTIGATION)
PROTOCOL = "present, label t+1, v2"


def main():
    out_dir = paths.out_dir("statistics", "F6")
    cache_path = out_dir / "decoding_cache.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    if cache.get("protocol") != PROTOCOL:
        cache = {"protocol": PROTOCOL}
    tr = dy.transitions()
    C = dy.pooled_coefficients()[:, tr.present]
    labels, session = tr.labels[tr.present], tr.session[tr.present]
    Z = syl.on_transitions()[0][tr.present]
    SUB = list(syl.substantive())
    out = dict(protocol=PROTOCOL, candidates=list(dec.CANDIDATES), substantive=SUB, behaviours={})
    rng = np.random.default_rng(PAIRED_SEED)
    for b in BEHAVIOURS:
        name = dy.LABELS[b]
        sessions = dec.eligible(labels, session, len(tr.sids), b)

        def run(key, X):
            ck = f"{name}|{key}"
            if ck not in cache:
                cache[ck] = dec.per_session(X, labels, session, sessions, b)
                cache_path.write_text(json.dumps(cache))
                print(f"  {ck:<40} AUC {dec.weighted([a for _, a, _ in cache[ck]], [w for _, _, w in cache[ck]]):.3f}", flush=True)
            r = np.array(cache[ck])
            assert list(r[:, 0].astype(int)) == sessions, ck
            return r[:, 1], r[:, 2]

        def evaluate(ops):
            ops = sorted(ops)
            return run("+".join(f"f{o}" for o in ops), C[[o - 1 for o in ops]].T)

        print(f"{name}: {len(sessions)} sessions", flush=True)
        rungs, note = dec.greedy_minimum(evaluate)
        enr = syl.enrichment(b)
        spec = sorted(s for s, e in enr.items() if e["z"] > syl.Z_ENRICHED)
        refs = {}
        for key, cols in (("enriched", spec), ("substantive", SUB)):
            X = np.stack([(Z == s).astype(float) for s in cols], 1)
            a, w = run(f"syllables_{key}_" + "_".join(map(str, cols)), X)
            refs[key] = dict(syllables=cols, n=len(cols), auc=dec.weighted(a, w), sd=dec.boot_sd(a, w), per_session=a.tolist())
        # paired bootstrap on the per-session AUCs
        A = {f"rung{r + 1}": evaluate(tuple(g["ops"]))[0] for r, g in enumerate(rungs)}
        W = evaluate(tuple(rungs[-1]["ops"]))[1]
        A.update({k: np.asarray(v["per_session"]) for k, v in refs.items()})
        idx = rng.integers(0, len(sessions), size=(N_PAIRED, len(sessions)))
        boot = {k: (v[idx] * W[idx]).sum(1) / W[idx].sum(1) for k, v in A.items()}
        obs = {k: dec.weighted(v, W) for k, v in A.items()}

        def diff(k1, k0):
            d = boot[k1] - boot[k0]
            return dict(diff=obs[k1] - obs[k0], lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)),
                        p_nonneg=float(np.mean(d >= 0)), sessions_higher=float(np.mean(A[k1] > A[k0])))

        top = f"rung{len(rungs)}"
        claims = dict(syllables_vs_all=dict(enriched=diff("enriched", top), substantive=diff("substantive", top)),
                      steps=[dict(op=rungs[r]["op"], **diff(f"rung{r + 1}", f"rung{r}")) for r in range(1, len(rungs))],
                      to_all=[dict(rung=r + 1, **diff(top, f"rung{r + 1}")) for r in range(len(rungs) - 1)])
        out["behaviours"][name] = dict(code=b, sessions=[tr.sids[s] for s in sessions], n_sessions=len(sessions), rungs=rungs,
                                       tie_rule=note, references=refs,
                                       syllable_enrichment={str(s): e for s, e in enr.items()}, claims=claims,
                                       per_session_weights=W.tolist())
        print("  ladder: " + " -> ".join(f"f{g['op']} {g['auc']:.3f}" for g in rungs) + (f"  ({note})" if note else ""))
        print(f"  syllables: enriched {spec} {refs['enriched']['auc']:.3f}, 28 {refs['substantive']['auc']:.3f}")
        for k, d in claims["syllables_vs_all"].items():
            print(f"  {k} - all 8: {d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}], P(>=0) {d['p_nonneg']:.4f}, "
                  f"sessions higher {d['sessions_higher']:.0%}")
        for d in claims["steps"]:
            print(f"    +f{d['op']:<3} {d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]")
    path = out_dir / "decoding.json"
    path.write_text(json.dumps(out))
    print("wrote", path)


if __name__ == "__main__":
    main()
