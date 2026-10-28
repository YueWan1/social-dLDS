"""Fig 1d (usage plot) and result_2:7-9: the share of the pooled coefficient mass carried by each single-mouse operator
(operators.usage over all transitions of the five sessions), ranked, and the operators at or above the threshold Fig 1c applies to
the syllables (syllables.USAGE_MIN = 0.5%).  Needs no keypoint-MoSeq output (the syllable side is F1_syllable_usage.py).

Ported from figure 1/fig_dlds_operator_usage_standalone.py (same numbers: f_14, f_2, f_6 at 94.3%, 3.3%, 2.3%).
Writes out/statistics/F1/operator_usage.json.
"""

import numpy as np

from dlds_release.data import paths, single
from dlds_release.methods import operators, syllables


def main():
    u = operators.usage(single.pooled_coefficients())
    order = np.argsort(-u, kind="stable")
    share = u[order]
    n_above = int((share >= syllables.USAGE_MIN).sum())
    paths.write_statistics("F1", "operator_usage", dict(
        threshold=syllables.USAGE_MIN, n=int(u.size), n_above=n_above,
        operator=[int(m) for m in order], share=[float(v) for v in share],
        # the last operator above the threshold over the first below it (result_2, commented: 70x)
        ratio_at_threshold=float(share[n_above - 1] / share[n_above])), indent=1)


if __name__ == "__main__":
    main()
