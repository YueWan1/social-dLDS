from __future__ import annotations
import json
import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_BOOTSTRAP, N_PARALLEL_JOBS = 200, 12
N_PAIRED_BOOTSTRAP, PAIRED_BOOTSTRAP_SEED = 10000, 20261022
CACHE_PROTOCOL = "label t+1, v3"


def eligible(labels, session_ids, behaviour, min_share):
    return [int(session) for session in np.unique(session_ids) if np.mean(labels[session_ids == session] == behaviour) >= min_share]


def _held_out_fold(features, targets, session_ids, held_out_session, train_sessions):
    train_rows = np.isin(session_ids, train_sessions)
    test_rows = session_ids == held_out_session
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, class_weight="balanced"))
    predicted_probability = model.fit(features[train_rows], targets[train_rows]).predict_proba(features[test_rows])[:, 1]
    test_targets = targets[test_rows]
    n_positive = int(test_targets.sum())
    return held_out_session, float(roc_auc_score(test_targets, predicted_probability)), float(n_positive * (test_targets.size - n_positive))


def leave_one_session_out(features, labels, session_ids, behaviour, fold_sessions, n_parallel_jobs=N_PARALLEL_JOBS):
    """[(held-out session, AUC, n_pos x n_neg)] over the eligible sessions"""
    targets = (labels == behaviour).astype(int)
    folds = Parallel(n_jobs=n_parallel_jobs)(
        delayed(_held_out_fold)(features, targets, session_ids, held_out, [session for session in fold_sessions if session != held_out])
        for held_out in fold_sessions)
    return sorted(folds)


def weighted_auc(aucs, weights):
    aucs, weights = np.asarray(aucs), np.asarray(weights, float)
    return float(np.sum(aucs * weights) / np.sum(weights))


def bootstrap_sd(aucs, weights, n_bootstrap=N_BOOTSTRAP, seed=0):
    rng = np.random.default_rng(seed)
    aucs, weights = np.asarray(aucs), np.asarray(weights, float)
    return float(np.std([weighted_auc(aucs[resample], weights[resample])
                         for resample in (rng.integers(0, aucs.size, aucs.size) for _ in range(n_bootstrap))], ddof=1))


def greedy_minimum(evaluate, candidates):
    chosen, remaining, rungs = [], list(candidates), []
    while remaining:
        fits = {candidate: evaluate(tuple(chosen + [candidate])) for candidate in remaining}
        aucs = {candidate: weighted_auc(*fits[candidate]) for candidate in remaining}
        lowest = min(remaining, key=lambda candidate: aucs[candidate])
        chosen.append(lowest)
        remaining.remove(lowest)
        rungs.append(dict(op=lowest, ops=list(chosen), auc=aucs[lowest], sd=bootstrap_sd(*fits[lowest]),
                          candidates={str(candidate): aucs[candidate] for candidate in fits}))
    return rungs


class Cache:
    def __init__(self, path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        data = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.data = data if data.get("protocol") == CACHE_PROTOCOL else {"protocol": CACHE_PROTOCOL}

    def get(self, key, features, labels, session_ids, behaviour, fold_sessions):
        if key not in self.data:
            self.data[key] = leave_one_session_out(features, labels, session_ids, behaviour, fold_sessions)
            self.path.write_text(json.dumps(self.data))
            print(f"  {key:<40} AUC {weighted_auc(*np.array(self.data[key])[:, 1:].T):.3f}", flush=True)
        stored = np.array(self.data[key])
        assert list(stored[:, 0].astype(int)) == fold_sessions, key
        return stored[:, 1], stored[:, 2]


def paired_difference(aucs, baseline_aucs, weights, bootstrap_indices):
    """weighted AUC of aucs minus baseline_aucs (same sessions and weights) with the 95% interval of its paired bootstrap over
    bootstrap_indices"""
    aucs, baseline_aucs = np.asarray(aucs), np.asarray(baseline_aucs)
    resampled_weights = weights[bootstrap_indices]
    resampled_differences = ((aucs[bootstrap_indices] * resampled_weights).sum(1) / resampled_weights.sum(1)
                             - (baseline_aucs[bootstrap_indices] * resampled_weights).sum(1) / resampled_weights.sum(1))
    return dict(diff=weighted_auc(aucs, weights) - weighted_auc(baseline_aucs, weights),
                lo=float(np.percentile(resampled_differences, 2.5)), hi=float(np.percentile(resampled_differences, 97.5)))
