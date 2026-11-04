"""Analysis: what the two social operators f_9 and f_15 select in the behaviour: which labels their phases are enriched in, where the
intruder is when they are active, how the two animals are arranged on the near frames, and how attack depends on the distance.
The resident's action in each phase (the SELF row) is in analyses/action_prediction.py.

  enrichment      each phase (f_9+, f_9-, f_15+, f_15-) over all present transitions and over the near frames (c_4 = 0):
                  E_b = P(label b | phase) / P(label b) for every label (Methods, Behavior enrichment)
                  TEST: the circular-shift null of the phase indicator (nulls.circular_shift_enrichment, N = nulls.N_SHIFT, seed
                  nulls.SEED; the labels and the reference set stay in place), upper tail for an enrichment, lower for a depletion
  bearing         the DIRC row of each operator: its axis u'_k (operators.output_axis), the bearing it predicts (+u'_k for c > 0, -u'_k
                  for c < 0), the circular mean and R of the intruder's bearing on the phase's frames, their difference, and the
                  share of frames whose intruder lies on the predicted side (sign(c) u'_k . x^DIRC > 0)
  scalars         the SELF and DIRC rows of f_9 and f_15: the signs of z_k, s_k and z_k + s_k on the active frames (operators.scalar_signs)
  headings        each phase on the near frames in the four relative-heading groups (geometry.py: same heading, faces left,
                  opposite, faces right): share of the phase and of all near frames, R of the intruder's position and of the
                  relative heading, enrichment of every label, the two animals' mean shapes, the resident's deviation from the mean
                  shape of all present frames; for f_9+ the same-heading group with mount and for f_15+ the group most enriched in
                  attack, TEST: the circular-shift null of that group's indicator
  attack_distance P(attack) in 10 px bins of the centroid distance (|DIRC| on the produced frame) over all present transitions and
                  over the positive phases of BEHIND; P(attack | f_k+) / P(attack) in 25 px bins from 50 to 200 px
Frames: present transitions; active = exactly non-zero; labels, positions and shapes on the produced frame x_{t+1}; scalars on x_t.
Writes out/analyses/social.json (settings, results, tests, claims; display: up to N_DOTS intruder centres per heading group of the
positive phases, drawn with one generator per phase from seed 0).
"""

import numpy as np

from dlds_release.data import dyadic as dy, frames, paths
from dlds_release.methods import angles as ang, configuration as cf, nulls, operators as op

PHASES = (("f_9+", 9, 1), ("f_9-", 9, -1), ("f_15+", 15, 1), ("f_15-", 15, -1))
DRAWN = {"f_9+": dy.MOUNT, "f_15+": dy.ATTACK}  # the positive phases' group tested, with the label it is tested for
ROWS = ((9, "SELF", dy.SELF), (9, "DIRC", dy.DIRC), (15, "SELF", dy.SELF), (15, "DIRC", dy.DIRC))
BEHIND = (15, 9, 6, 3, 2)  # attack_distance: the positive phases compared (the social and substrate operators)
N_DOTS, MIN_BIN = 3000, 100
DIST_EDGES, FOLD_EDGES = np.arange(0, 701, 10), np.arange(50, 201, 25)


def enrichment(tr, C, near):
    P = tr.present
    results, tests = {}, {}
    for key, m, sg in PHASES:
        phase = P & (sg * C[m - 1] > 0)
        results[key], tests[key] = dict(op=m, sign=sg, n_present=int(phase.sum()), n_near=int((phase & near).sum())), {}
        for ref_name, ref in (("present", P), ("near", near)):
            r = nulls.circular_shift_enrichment(phase & ref, ref, tr.labels, tr.bounds)
            results[key][ref_name] = {k: v.tolist() for k, v in r.items() if k != "null"}
            tests[key][ref_name] = nulls.enrichment_reports(r, dy.LABELS, "the phase indicator, per session")
        print(f"{key}: " + "; ".join(f"{ref} " + ", ".join(f"{dy.LABELS[b]} {results[key][ref]['enrichment'][b]:.2f}x" for b in range(4))
                                     for ref in ("present", "near")))
    labels = dict(present=[float(np.mean(tr.labels[P] == b)) for b in range(4)], near=[float(np.mean(tr.labels[near] == b)) for b in range(4)])
    return labels, results, tests


def bearing(tr, F, C):
    P, bear, XO27 = tr.present, dy.intruder_bearing("next"), dy.produced_state()
    out = {}
    for m in (9, 15):
        ud = op.output_axis(F[m - 1][dy.DIRC, dy.INPUT], C[m - 1], tr.X27[dy.INPUT], P)
        a_u = float(np.arctan2(ud[1], ud[0]))
        for sg, tag in ((1, "+"), (-1, "-")):
            sel = P & (sg * C[m - 1] > 0)
            a_pred = a_u if sg > 0 else float(ang.wrap(a_u + np.pi))
            R, a_emp = ang.resultant(bear[sel])
            out[f"f_{m}{tag}"] = dict(axis=ud.tolist(), dirc_pred_deg=float(np.degrees(a_pred)), dirc_emp_deg=float(np.degrees(a_emp)), dirc_R=R,
                                      dirc_delta_deg=float(np.degrees(abs(ang.wrap(a_emp - a_pred)))),
                                      dirc_side=float(np.mean(sg * (ud @ XO27[dy.DIRC][:, sel]) > 0)))
            e = out[f"f_{m}{tag}"]
            print(f"f_{m}{tag}: bearing predicted {e['dirc_pred_deg']:+.1f}, measured {e['dirc_emp_deg']:+.1f} (R {R:.2f}), Delta "
                  f"{e['dirc_delta_deg']:.1f} deg, predicted side {e['dirc_side']:.3f}")
    return out


def scalars(tr, F, C):
    m_hat, trk = dy.mean_pose_direction(), dy.tracked()
    out = {}
    for m, name, R in ROWS:
        u, S, v = op.row_svd(F[m - 1][R, dy.INPUT], m_hat)
        out[f"f_{m} {name}"] = dict(op=m, rows=name, **op.scalar_signs(v, C[m - 1], tr.X27[dy.INPUT], tr.present, trk),
                                    v_s_angle_to_mean_pose=ang.line_angle(v[:14], m_hat))
    return out


def headings(tr, C, near):
    geo = cf.two_animals()
    global_shape = geo.resident[tr.present].mean(0)
    results, tests, dots = {}, {}, {}
    for key, m, sg in PHASES:
        phase = near & (sg * C[m - 1] > 0)
        h_R, h_mean = ang.resultant(geo.heading[phase])
        rng = np.random.default_rng(0)
        groups, pts = [], []
        for g, name in enumerate(cf.GROUPS):
            sel = phase & (geo.group == g)
            idx = np.flatnonzero(sel)
            cell = cf.resident_centred(geo, idx)
            groups.append(dict(name=name, n=int(idx.size), share=float(idx.size / phase.sum()), share_near=float(np.mean(geo.group[near] == g)),
                               position_R=cell["position_R"], position_mean_deg=float(np.degrees(cell["position_mean"])), heading_R=cell["heading_R"],
                               folds=nulls.enrichment(tr.labels, sel, near).tolist(), intruder=cell["intruder"].tolist(),
                               intruder_centre=cell["dots"].mean(0).tolist(), resident=cell["resident"].tolist(),
                               deviation=(cell["resident"] - global_shape).tolist()))
            if sg > 0:
                pts.append(cell["dots"][np.sort(rng.choice(idx.size, min(N_DOTS, idx.size), replace=False))].round(1).tolist())
        results[key] = dict(op=m, sign=sg, n=int(phase.sum()), heading_R=h_R, heading_mean_deg=float(np.degrees(h_mean)), groups=groups,
                            resident_phase=cf.resident_centred(geo, np.flatnonzero(phase))["resident"].tolist())
        if key in DRAWN:
            label = DRAWN[key]
            draw = 0 if m == 9 else int(np.argmax([gr["folds"][label] for gr in groups]))
            r = nulls.circular_shift_enrichment(phase & (geo.group == draw), near, tr.labels, tr.bounds)
            results[key].update(drawn=draw, drawn_label=label)
            tests[key] = nulls.report(r["enrichment"][label], r["null"][label], f"enrichment of {dy.LABELS[label]} in the {cf.GROUPS[draw]} group",
                                      "the group's indicator, per session")
            dots[key] = pts
        print(f"{key} near: n {phase.sum():,}, heading R {h_R:.2f}; " + ", ".join(
            f"{gr['name']} {gr['share']:.3f} (near {gr['share_near']:.3f}; attack {gr['folds'][0]:.2f}x, mount {gr['folds'][2]:.2f}x)" for gr in groups)
              + (f"; tested {cf.GROUPS[results[key]['drawn']]} {tests[key]['obs']:.2f}x p {tests[key]['p']:.3f}" if key in DRAWN else ""))
    return results, tests, dots


def attack_distance(tr, C):
    P, atk = tr.present, tr.labels == dy.ATTACK
    dist = np.hypot(*dy.intruder_position("next").T)
    bins = list(zip(DIST_EDGES[:-1], DIST_EDGES[1:]))

    def curve(sel):
        n = np.array([np.sum(sel & (dist >= lo) & (dist < hi)) for lo, hi in bins])
        p = np.array([atk[sel & (dist >= lo) & (dist < hi)].mean() if k else np.nan for (lo, hi), k in zip(bins, n)])
        se = np.sqrt(p * (1 - p) / np.maximum(n, 1))
        return dict(p=np.where(np.isnan(p), None, p.round(5)).tolist(), se=np.where(np.isnan(se), None, se.round(5)).tolist(), n=n.tolist())

    folds = {}
    for m in BEHIND:
        on = P & (C[m - 1] > 0)
        folds[str(m)] = [float(atk[on & b].mean() / atk[P & b].mean()) for b in ((dist >= lo) & (dist < hi) for lo, hi in zip(FOLD_EDGES[:-1], FOLD_EDGES[1:]))
                         if np.sum(on & b) >= MIN_BIN]
    out = dict(edges=DIST_EDGES.tolist(), all=curve(P), phases={str(m): curve(P & (C[m - 1] > 0)) for m in BEHIND},
               share_below_200=float(np.mean(dist[P & atk] < 200)), share_50_200=float(np.mean((dist[P & atk] >= 50) & (dist[P & atk] < 200))),
               folds_50_200=folds)
    print(f"attack vs distance: {out['share_below_200']:.3f} of attack frames below 200 px; f_15+ / all {min(folds['15']):.1f}-{max(folds['15']):.1f}x")
    return out


def claims(R, T):
    E, H, B, A = R["enrichment"], R["headings"], R["bearing"], R["attack_distance"]
    p = lambda t: nulls.p_text(t["p"], t["n_shift"])

    def top(key, ref):
        b = int(np.argmax(E[key][ref]["enrichment"]))
        t = T["enrichment"][key][ref][dy.LABELS[b]]
        return f"{key} {dy.LABELS[b]} {t['obs']:.2f}x (null {t['null_mean']:.2f}, p {p(t)})"

    drawn = lambda key: f"{key} {cf.GROUPS[H[key]['drawn']]} group {T['headings'][key]['obs']:.2f}x {dy.LABELS[H[key]['drawn_label']]} " \
                        f"(null {T['headings'][key]['null_mean']:.2f}, p {p(T['headings'][key])})"
    shares = lambda key: [g["share"] for g in H[key]["groups"]]
    base = [g["share_near"] for g in H["f_15+"]["groups"]]
    g9 = H["f_9+"]["groups"][H["f_9+"]["drawn"]]
    return [
        dict(id="social.enrichment_near", claim="the label each social phase is most enriched in, on the near frames (c_4 = 0)",
             value="; ".join(top(k, "near") for k, _, _ in PHASES), test=f"circular-shift null of the phase indicator, N {nulls.N_SHIFT}"),
        dict(id="social.enrichment_present", claim="the label each social phase is most enriched in, over all present transitions",
             value="; ".join(top(k, "present") for k, _, _ in PHASES), test=f"circular-shift null of the phase indicator, N {nulls.N_SHIFT}"),
        dict(id="social.bearing", claim="the DIRC row of each social phase predicts the side the intruder is on",
             value="; ".join(f"{k} {100 * B[k]['dirc_side']:.1f}% on the predicted side (Delta {B[k]['dirc_delta_deg']:.0f} deg)" for k, _, _ in PHASES),
             test="descriptive"),
        dict(id="social.headings_f9", claim="f_9+ sits in one relative heading of the two animals, where mount is enriched",
             value=f"{g9['name']} {100 * g9['share']:.0f}% of the f_9+ near frames (all near frames {100 * g9['share_near']:.0f}%); {drawn('f_9+')}",
             test=f"circular-shift null of the group indicator, N {nulls.N_SHIFT}"),
        dict(id="social.headings_f15", claim="f_15+ has no dominant relative heading",
             value=f"groups {100 * min(shares('f_15+')):.0f}-{100 * max(shares('f_15+')):.0f}% of the f_15+ near frames (all near frames "
                   f"{100 * min(base):.0f}-{100 * max(base):.0f}%, largest difference {100 * max(abs(a - b) for a, b in zip(shares('f_15+'), base)):.1f} "
                   f"points), heading R {H['f_15+']['heading_R']:.2f}; most attack-enriched group: {drawn('f_15+')}",
             test=f"descriptive; circular-shift null of the group indicator, N {nulls.N_SHIFT}"),
        dict(id="social.attack_distance", claim="f_15+ raises P(attack) at every close distance",
             value=f"P(attack | f_15+) / P(attack) {min(A['folds_50_200']['15']):.1f}-{max(A['folds_50_200']['15']):.1f}x at 50-200 px; "
                   f"{100 * A['share_below_200']:.0f}% of attack frames are below 200 px", test="descriptive"),
        dict(id="social.sign", claim="z_k + s_k > 0 on the active frames of the social rows",
             value="; ".join(f"{k} {100 * v['zs_pos']:.2f}% ({v['zs_nonpos']} exceptions)" for k, v in R["scalars"].items()), test="descriptive"),
    ]


def main():
    tr = dy.transitions()
    F, C = dy.dictionary(), dy.pooled_coefficients()
    near = dy.near(C)
    labels, enr, enr_tests = enrichment(tr, C, near)
    head, head_tests, dots = headings(tr, C, near)
    results = dict(labels=labels, enrichment=enr, bearing=bearing(tr, F, C), scalars=scalars(tr, F, C), headings=head,
                   attack_distance=attack_distance(tr, C))
    tests = dict(enrichment=enr_tests, headings=head_tests)
    paths.write_result("social", dict(
        settings=dict(frames="present transitions; near = present with c_4 = 0; labels and geometry on x_{t+1}, scalars on x_t",
                      threshold=frames.THRESHOLD, n_present=int(tr.present.sum()), n_near=int(near.sum()), n_shift=nulls.N_SHIFT, seed=nulls.SEED,
                      labels=list(dy.LABELS), groups=list(cf.GROUPS), behind=list(BEHIND), n_dots=N_DOTS, min_bin=MIN_BIN),
        results=results, tests=tests, claims=claims(results, tests), display=dict(dots=dots)))


if __name__ == "__main__":
    main()
