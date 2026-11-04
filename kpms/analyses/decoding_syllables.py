"""How well do the keypoint-MoSeq syllables decode attack, mount and investigation, compared with all eight operators?
Reads the result of analyses/decoding.py and its cache."""

# regression: slow (about 2 min without the cache)
import numpy as np

from dlds_release.data import dyadic as dy, paths
from dlds_release.methods import decoding as dec

from kpms import syllables as syl

BEHAVIOURS = (dy.ATTACK, dy.MOUNT, dy.INVESTIGATION)


def compute():
    dc = paths.read_result("decoding")["results"]
    cache = dec.cache()
    tr = dy.transitions()
    labels, session = tr.labels[tr.present], tr.session[tr.present]
    Z = syl.on_transitions()[0][tr.present]
    SUB = list(syl.substantive())
    out = dict(protocol=dec.PROTOCOL, substantive=SUB, behaviours={})
    rng = np.random.default_rng(dec.PAIRED_SEED)
    for b in BEHAVIOURS:
        name = dy.LABELS[b]
        sessions = dec.eligible(labels, session, len(tr.sids), b)
        d = dc[name]
        assert d["sessions"] == [tr.sids[s] for s in sessions], name
        W, top = np.asarray(d["per_session"]["weights"]), np.asarray(d["per_session"]["rungs"][-1])
        idx = dec.paired_draws(rng, len(sessions))
        enr = syl.enrichment(b)
        spec = sorted(s for s, e in enr.items() if e["p"] < syl.P_ENRICHED)
        refs, vs = {}, {}
        for key, cols in (("enriched", spec), ("substantive", SUB)):
            X = np.stack([(Z == s).astype(float) for s in cols], 1)
            a, w = cache.get(f"{name}|syllables_{key}_" + "_".join(map(str, cols)), X, labels, session, sessions, b)
            refs[key] = dict(syllables=cols, n=len(cols), auc=dec.weighted(a, w), sd=dec.boot_sd(a, w), per_session=a.tolist())
            vs[key] = dec.paired_difference(a, top, W, idx)
        out["behaviours"][name] = dict(references=refs, syllable_enrichment={str(s): e for s, e in enr.items()}, syllables_vs_all=vs)
        print(f"{name}: syllables enriched {spec} {refs['enriched']['auc']:.3f}, 28 {refs['substantive']['auc']:.3f}")
        for k, v in vs.items():
            print(f"  {k} - all 8: {v['diff']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}], P(>=0) {v['p_nonneg']:.4f}, "
                  f"sessions higher {v['sessions_higher']:.0%}")
    return out


def main():
    paths.write_statistics("kpms", "decoding_syllables", compute())


if __name__ == "__main__":
    main()
