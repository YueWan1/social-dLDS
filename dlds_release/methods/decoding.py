"""Decoding the labelled behaviours from the operators or the syllables (Methods, Behavior enrichment of an operator phase, last
paragraph; Fig 7f).

Frames: the present transitions; a transition's features (signed coefficients c_t, or the one-hot syllable of the produced frame) are
paired with the label of the produced frame (frames.py).  One-vs-rest for one behaviour at a time, on the sessions in which the
behaviour fills at least ELIGIBLE of the present transitions; leave one of those sessions out at a time; StandardScaler + logistic
regression with balanced class weights (max_iter 500) fitted on the others.  The AUC of a feature set is the mean of the held-out
sessions' AUCs weighted by n_pos x n_neg, which counts only pairs of a behaviour frame and another frame from the same session; its
error is the s.d. over N_BOOT resamples of the sessions (seed 0).
Greedy-minimum ladder (advisor, 2026-10-14): start from the single operator with the lowest AUC; at each step add the remaining
operator whose addition gives the lowest AUC, until all CANDIDATES are in.  Tie rule at the first step (user 2026-10-15): f_10 starts
the ladder when its AUC is within one bootstrap s.d. of the lowest (it was left out of the operator analysis as impure).
"""

from __future__ import annotations

import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..data import dyadic as dy

ELIGIBLE = {dy.ATTACK: 0.005, dy.MOUNT: 0.01, dy.INVESTIGATION: 0.02}
CANDIDATES = (4, 2, 3, 6, 9, 15, 11, 10)  # the seven analysed operators and f_10 (f_7 is not a candidate, user 2026-10-14)
FIRST = 10
N_BOOT, N_JOBS = 200, 12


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
    """The ladder: evaluate(ops) -> (auc array, weight array) per session.  Returns the rungs, each dict(op, ops, auc, sd, candidates
    = {op: AUC of the current set plus op}), and a note when the tie rule was applied."""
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
