# requires: moseq_single
"""Fig 1c (usage plot), result_2:6 and Methods (keypoint-MoSeq settings): the share of all frames of the five single-mouse sessions
labelled with each keypoint-MoSeq syllable (syllables.usage, the kappa = 5000 fit), ranked, the syllables at or above
syllables.USAGE_MIN = 0.5% (21 of 72), and the ratios between consecutive syllables of the ranking (Methods: the threshold does not
cut at a gap).

Ported from figure 1/fig_moseq_syllable_usage_standalone.py (same 21 of 72).  Writes out/statistics/F1/syllable_usage.json.
"""

import numpy as np

from dlds_release.data import paths, single
from dlds_release.methods import syllables


def largest(ratios, upto):
    """the largest ratio between consecutive ranks among the first `upto` pairs, and the rank before it (1-based)"""
    i = int(np.argmax(ratios[:upto]))
    return dict(ratio=float(ratios[i]), rank=i + 1)


def main():
    u = syllables.usage(np.concatenate([single.syllables(s) for s in single.sessions()]))
    used = np.flatnonzero(u > 0)
    order = used[np.argsort(-u[used], kind="stable")]
    share = u[order]
    n_above = int((share >= syllables.USAGE_MIN).sum())
    ratios = share[:-1] / share[1:]
    paths.write_statistics("F1", "syllable_usage", dict(
        threshold=syllables.USAGE_MIN, n=int(share.size), n_above=n_above,
        syllable=[int(s) for s in order], share=[float(v) for v in share],
        ratio_at_threshold=float(ratios[n_above - 1]),
        # over the substantive syllables and the pair across the threshold, and over the whole ranking
        largest_ratio_substantive=largest(ratios, n_above), largest_ratio=largest(ratios, ratios.size)), indent=1)


if __name__ == "__main__":
    main()
