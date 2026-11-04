"""Decoding the labelled behaviours from the coefficients (or the keypoint-MoSeq syllables): leave-one-session-out AUC on the
present transitions (labels of t + 1), the greedy-minimum ladder and the session bootstrap."""

from __future__ import annotations

import json

import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..data import dyadic as dy, paths

ELIGIBLE = {dy.ATTACK: 0.005, dy.MOUNT: 0.01, dy.INVESTIGATION: 0.02}
CANDIDATES = (4, 2, 3, 6, 9, 15, 11, 10)  # the seven analysed operators and f_10 (f_7 is not a candidate)
# f_10 starts the ladder when within one bootstrap s.d. of the lowest AUC (it was left out of the operator analysis as impure)
FIRST = 10
N_BOOT, N_JOBS = 200, 12
N_PAIRED, PAIRED_SEED = 10000, 20261022  # the paired session bootstrap of the comparisons in the text
PROTOCOL = "present, label t+1, v2"  # stamps the cache: a cache written under another protocol is discarded


def eligible(labels, session, n_sessions, behaviour):
    """sessions (indices) in which the behaviour fills at least ELIGIBLE[behaviour] of the given frames"""
    return [i for i in range(n_sessions) if np.mean(labels[session == i] == behaviour) >= ELIGIBLE[behaviour]]


def _fold(X, y, session, held, train_sessions):
    tr = np.isin(session, train_sessions)
    te = session == held
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, class_weight="balanced"))
    p = model.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    yt = y[te]
    npos = int(yt.sum())
    return held, float(roc_auc_score(yt, p)), float(npos * (yt.size - npos))


def per_session(X, labels, session, sessions, behaviour, n_jobs=N_JOBS):
    """[(held-out session, AUC, n_pos x n_neg)] over the eligible sessions, leave one session out"""
    y = (labels == behaviour).astype(int)
    out = Parallel(n_jobs=n_jobs)(delayed(_fold)(X, y, session, h, [s for s in sessions if s != h]) for h in sessions)
    return sorted(out)


def weighted(auc, w):
    auc, w = np.asarray(auc), np.asarray(w, float)
    return float(np.sum(auc * w) / np.sum(w))


def boot_sd(auc, w, n_boot=N_BOOT, seed=0):
    rng = np.random.default_rng(seed)
    auc, w = np.asarray(auc), np.asarray(w, float)
    return float(np.std([weighted(auc[i], w[i]) for i in (rng.integers(0, auc.size, auc.size) for _ in range(n_boot))], ddof=1))


def greedy_minimum(evaluate, candidates=CANDIDATES, first=FIRST):
    """Rungs from the single operator with the lowest AUC, each step adding the one that gives the lowest AUC, and a note
    when f_first was put first; evaluate(ops) -> (per-session AUC, weight)"""
    cur, rem, rungs, note = [], list(candidates), [], None
    while rem:
        res = {o: evaluate(tuple(cur + [o])) for o in rem}
        auc = {o: weighted(*res[o]) for o in rem}
        op = min(rem, key=lambda o: auc[o])
        if not cur and first in rem and op != first:
            sd = boot_sd(*res[op])
            if auc[first] - auc[op] <= sd:
                note = f"f_{first} {auc[first]:.3f} within one bootstrap s.d. ({sd:.3f}) of f_{op} {auc[op]:.3f}: f_{first} first"
                op = first
        cur.append(op)
        rem.remove(op)
        rungs.append(dict(op=op, ops=list(cur), auc=auc[op], sd=boot_sd(*res[op]), candidates={str(o): auc[o] for o in res}))
    return rungs, note


def cache():
    """the AUC cache shared by analyses/decoding.py and the keypoint-MoSeq references: out/analyses/decoding_cache.json"""
    return Cache(paths.out_dir("analyses") / "decoding_cache.json")


class Cache:
    """Per-session AUCs of feature sets in a json file, keyed by 'behaviour|feature set' (the fits take about 100 s);
    delete the file to refit"""

    def __init__(self, path):
        self.path = path
        data = json.loads(path.read_text()) if path.exists() else {}
        self.data = data if data.get("protocol") == PROTOCOL else {"protocol": PROTOCOL}

    def get(self, key, X, labels, session, sessions, behaviour):
        """(per-session AUC, per-session weight) of the features X, fitted once"""
        if key not in self.data:
            self.data[key] = per_session(X, labels, session, sessions, behaviour)
            self.path.write_text(json.dumps(self.data))
            print(f"  {key:<40} AUC {weighted(*np.array(self.data[key])[:, 1:].T):.3f}", flush=True)
        r = np.array(self.data[key])
        assert list(r[:, 0].astype(int)) == sessions, key
        return r[:, 1], r[:, 2]


def paired_draws(rng, n_sessions, n=N_PAIRED):
    """(n, n_sessions) session indices: the resamples that every comparison of one behaviour shares"""
    return rng.integers(0, n_sessions, size=(n, n_sessions))


def paired_difference(a1, a0, w, idx):
    """weighted AUC of a1 minus a0 (same sessions, weights w) with its paired bootstrap over idx: 95% interval, P(difference >= 0)
    and the share of sessions where a1 is higher"""
    a1, a0 = np.asarray(a1), np.asarray(a0)
    d = (a1[idx] * w[idx]).sum(1) / w[idx].sum(1) - (a0[idx] * w[idx]).sum(1) / w[idx].sum(1)
    return dict(diff=weighted(a1, w) - weighted(a0, w), lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)),
                p_nonneg=float(np.mean(d >= 0)), sessions_higher=float(np.mean(a1 > a0)))
