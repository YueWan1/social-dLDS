"""How well do the keypoint-MoSeq syllables decode attack, mount and investigation, compared with all eight operators?
Reads the result of analyses/decoding.py and its cache."""

import numpy as np

from dlds_release.data import dyadic as dy, paths
from dlds_release.methods import decoders as dec

from kpms import syllables as syl

BEHAVIOURS = (dy.ATTACK, dy.MOUNT, dy.INVESTIGATION)


def compute():
    dc = paths.read_result("dyadic/decoding")["results"]
    cache = dec.Cache(paths.OUT / "analyses" / "decoding_cache.json")
    tr = dy.transitions()
    labels, session = tr.labels[tr.mask], tr.session[tr.mask]
    Z = syl.on_transitions()[0][tr.mask]
    SUB = list(syl.substantive())
    out = dict(protocol=dec.CACHE_PROTOCOL, substantive=SUB, behaviours={})
    rng = np.random.default_rng(dec.PAIRED_BOOTSTRAP_SEED)
    for b in BEHAVIOURS:
        name = dy.LABELS[b]
        sessions = dec.eligible(labels, session, b, dy.ELIGIBLE[b])
        d = dc[name]
        assert d["sessions"] == [tr.sids[s] for s in sessions], name
        W, top = np.asarray(d["per_session"]["weights"]), np.asarray(d["per_session"]["rungs"][-1])
        idx = rng.integers(0, len(sessions), size=(dec.N_PAIRED_BOOTSTRAP, len(sessions)))  # shared by every comparison
        enr = syl.enrichment(b)
        spec = sorted(s for s, e in enr.items() if e["p"] < syl.P_ENRICHED)
        refs, vs = {}, {}
        for key, cols in (("enriched", spec), ("substantive", SUB)):
            X = np.stack([(Z == s).astype(float) for s in cols], 1)
            a, w = cache.get(f"{name}|syllables_{key}_" + "_".join(map(str, cols)), X, labels, session, b, sessions)
            refs[key] = dict(syllables=cols, n=len(cols), auc=dec.weighted_auc(a, w), sd=dec.bootstrap_sd(a, w), per_session=a.tolist())
            vs[key] = dec.paired_difference(a, top, W, idx)
        out["behaviours"][name] = dict(references=refs, syllable_enrichment={str(s): e for s, e in enr.items()}, syllables_vs_all=vs)
        print(f"{name}: syllables enriched {spec} {refs['enriched']['auc']:.3f}, 28 {refs['substantive']['auc']:.3f}")
        for k, v in vs.items():
            print(f"  {k} - all 8: {v['diff']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}]")
    out["numbers"] = [dict(section="co_activation", text=f"the {len(SUB)} syllables decode "
                                                       + ", ".join(f"{name} with AUC {value['references']['substantive']['auc']:.2f}"
                                                                   for name, value in out["behaviours"].items()) + " (Fig 7f)",
                           source="behaviours.<behaviour>.references.substantive.auc")]
    return out


def main():
    paths.write_result("decoding_syllables", compute(), "statistics/kpms")


if __name__ == "__main__":
    main()
