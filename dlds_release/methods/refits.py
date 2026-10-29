"""Methods, Re-fitted dictionaries: the functions of the paper looked for in any dictionary, each on its own.

On the frames of the main analyses (dyadic.transitions(): present transitions, an operator on when its coefficient is exactly
non-zero, poses and labels on the produced frame, separation on the input frame; near = the dictionary's own distance gate exactly
zero):
  forward hold     an operator on >= 50% of frames whose leading SELF<-SELF eigenvalue, signed by its more used phase, is real and >= 0.9
  bend substrate   a left-bend and a right-bend phase, each on >= 5% of frames: the phase's mean nose lateral offset from the mean
                   input pose (px; + = left) at least half of F_30's largest left / right offset
  distance gate    an operator with P(on | separation < 150 px) <= 0.05 and P(on | separation > 400 px) >= 0.8 (the sharpest switch
                   is the dictionary's gate; when none passes, its sharpest distance switch defines the near frames)
  bearing compass  two operators >= 45 deg apart whose DIRC<-DIST block holds > 8% of |F|^2, reads the distances uniformly (> 0.9)
                   and that are on > 1% of frames; each axis points to the more used phase (a line when neither phase holds 60%)
  attack / mount   a phase on >= 500 near frames whose label is enriched >= 2-fold at the floor p (1 / 1,001) against 1,000
  -specific        per-session circular shifts of the phase indicator (nulls.circular_shift_enrichment, reference = near frames), no other
                   label enriched at p < OTHER_P = 0.01, and the label still p <= 0.01 with the session that gives the phase most of
                   its near label frames left out; each phase that passes the first two conditions keeps its test (nulls.report)
"""

from __future__ import annotations

import numpy as np

from ..data import dyadic as dy

from . import nulls
from .angles import line_distance_deg, wrap_deg

P_FLOOR, MIN_NEAR, MIN_FOLD, OTHER_P = 1 / 1001, 500, 2.0, 0.01


def forward_hold(F, Cp, on, act):
    """operators on >= 50% of frames whose leading SELF<-SELF eigenvalue, signed by the more used phase, is real and >= 0.9"""
    used = np.array([1.0 if (Cp[k][on[k]] > 0).mean() >= 0.5 else -1.0 for k in range(15)])
    lam = []
    for k in range(15):
        w = np.linalg.eigvals(F[k][dy.SELF, dy.SELF])
        lam.append(used[k] * w[np.argmax(np.abs(w))])
    hold = [k for k in range(15) if act[k] >= 0.5 and abs(lam[k].imag) < 1e-9 and lam[k].real >= 0.9]
    return dict(passed=bool(hold), ops=[k + 1 for k in hold])


def distance_gate(on, sep):
    """operators off when the animals are close (P(on | separation < 150 px) <= 0.05) and on when they are far (P(on | > 400 px)
    >= 0.8); the result and the slot of the dictionary's gate (the sharpest switch, passing or not)"""
    near_, far_ = sep < 150, sep > 400
    diff = {k: on[k][far_].mean() - on[k][near_].mean() for k in range(15)}
    gates = [k for k in range(15) if on[k][near_].mean() <= 0.05 and on[k][far_].mean() >= 0.8]
    ig = max(gates, key=diff.get) if gates else max(diff, key=diff.get)
    return dict(passed=bool(gates), ops=[k + 1 for k in sorted(gates, key=lambda k: -diff[k])], gate_op=ig + 1), ig


def bend_substrate(Cp, tr, lat_thr):
    """a left-bend and a right-bend phase: the nose's lateral offset (px) of every phase on >= 5% of frames against the thresholds,
    half of F_30's largest left / right offset (lat_thr None: F_30 itself, which sets them); the result and the thresholds"""
    K = dy.self_px()
    xbar = tr.XI[:, tr.present].mean(1)
    XO = tr.XO[:, tr.present]
    lat = {}
    for k in range(15):
        for sg in (1, -1):
            m = sg * Cp[k] > 0
            if m.mean() >= 0.05:
                lat[(k, sg)] = float(K[1] * (XO[:, m].mean(1) - xbar)[1])
    if lat_thr is None:
        lat_thr = (0.5 * max(v for v in lat.values() if v > 0), 0.5 * min(v for v in lat.values() if v < 0))
    left = [ph for ph, v in lat.items() if v >= lat_thr[0]]
    right = [ph for ph, v in lat.items() if v <= lat_thr[1]]
    return dict(passed=bool(left and right), left=[[k + 1, sg, lat[(k, sg)]] for k, sg in left],
                right=[[k + 1, sg, lat[(k, sg)]] for k, sg in right]), lat_thr


def bearing_compass(F, Cp, on, act):
    """two operators >= 45 deg apart whose DIRC<-DIST block holds > 8% of |F|^2, reads the distances uniformly (> 0.9) and that are
    on > 1% of frames; each axis points to the more used phase (a line when neither phase holds 60%)"""
    axes = []
    for k in range(15):
        share = float(np.sum(F[k][dy.DIRC, dy.DIST] ** 2) / np.sum(F[k] ** 2))
        U, _, Vt = np.linalg.svd(F[k][dy.DIRC, dy.DIST])
        sg = 1 if Vt[0].sum() > 0 else -1
        u, v = U[:, 0] * sg, Vt[0] * sg
        unif = float(v.sum() / (np.sqrt(len(v)) * np.linalg.norm(v)))
        if share > 0.08 and unif > 0.9 and act[k] > 0.01:
            p_pos = float((Cp[k][on[k]] > 0).mean())
            ax = float(np.degrees(np.arctan2(u[1], u[0])))
            axes.append(dict(op=k + 1, axis=ax if p_pos >= 0.5 else wrap_deg(ax + 180), line=max(p_pos, 1 - p_pos) < 0.6))
    return dict(passed=any(line_distance_deg(a["axis"], b["axis"]) >= 45 for i, a in enumerate(axes) for b in axes[i + 1:]), axes=axes)


def specific_phases(C, tr, near, ig):
    """attack- and mount-specific phases on the near frames (criteria in the header), each candidate with its test, and the largest
    near investigation enrichment of any phase"""
    spec, invest = {dy.ATTACK: [], dy.MOUNT: []}, []
    for k in range(15):
        if k == ig:
            continue
        for sg in (1, -1):
            act_k = tr.present & (sg * C[k] > 0)
            if (act_k & near).sum() < MIN_NEAR:
                continue
            r = nulls.circular_shift_enrichment(act_k, near, tr.labels, tr.bounds)
            e, mu, p = r["enrichment"], r["null_mean"], r["p_upper"]
            invest.append(dict(op=k + 1, sign=sg, enrichment=float(e[dy.INVESTIGATION]), null_mean=float(mu[dy.INVESTIGATION]),
                               p=float(p[dy.INVESTIGATION])))
            for b in (dy.ATTACK, dy.MOUNT):
                if p[b] > P_FLOOR or e[b] < MIN_FOLD:
                    continue
                others = min(p[o] for o in range(4) if o != b)
                top = int(np.bincount(tr.session[act_k & near & (tr.labels == b)], minlength=len(tr.sids)).argmax())
                p_drop = float(nulls.circular_shift_enrichment(act_k, near, tr.labels, tr.bounds, drop=top)["p_upper"][b])
                test = nulls.report(e[b], r["null"][b], f"enrichment of {dy.LABELS[b]} on the near frames", "the phase indicator, per session")
                spec[b].append(dict(op=k + 1, sign=sg, n_near=int((act_k & near).sum()), test=test, p_other_min=float(others),
                                    top_session=int(tr.sids[top]), p_without_top_session=p_drop,
                                    passed=bool(others >= OTHER_P and p_drop <= 0.01), passed_005=bool(others >= 0.05 and p_drop <= 0.01)))
    phases = {name: dict(passed=any(x["passed"] for x in spec[b]), passed_005=any(x["passed_005"] for x in spec[b]), phases=spec[b])
              for b, name in ((dy.ATTACK, "attack"), (dy.MOUNT, "mount"))}
    return phases, max(invest, key=lambda x: x["enrichment"])


def functions(F, C, tr, lat_thr=None):
    """The five functions looked for in one dictionary (F, its coefficients C pooled as dyadic.transitions() tr); returns (results
    per function, the bend thresholds in px, the slot of the dictionary's own distance gate, its near mask).  lat_thr: the bend
    thresholds, calibrated on F_30 (None) and passed on to the re-fits."""
    Cp = C[:, tr.present]
    on = Cp != 0
    act = on.mean(1)
    gate, ig = distance_gate(on, tr.separation[tr.present])
    bend, lat_thr = bend_substrate(Cp, tr, lat_thr)
    near = tr.present & (C[ig] == 0)  # the near frames: the dictionary's own gate exactly zero
    phases, invest = specific_phases(C, tr, near, ig)
    out = dict(hold=forward_hold(F, Cp, on, act), gate=gate, bend=bend, compass=bearing_compass(F, Cp, on, act), investigation_max=invest,
               **phases)
    return out, lat_thr, ig, near
