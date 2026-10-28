"""Fig 6 and result_7:29-76: the social operators f_9 and f_15 (one row each, a and b; c, attack against the separation), read
through their SELF row (the resident's action) and DIRC row (where the intruder is), and the two animals' configuration on the near
frames.  Present transitions, c exactly non-zero, poses, labels and geometry on the produced frame (Methods, Analysis Frames); near =
c_4 = 0 (dyadic.near).

  a, b, first and second cells  each phase of f_9 and f_15: the SELF-row read-out of Supp. Fig. S4 (readout.readout, 'row'): mean
        pose, d_emp, the predicted direction and |cos|; the DIRC row: its axis u'_k (operators.output_axis), the predicted bearing (+u'_k
        for c > 0, -u'_k for c < 0), the circular mean and R of the intruder's bearing on the phase's frames, their difference Delta, and
        the share of frames on the predicted side (sign(c) u'_k . x^DIRC > 0, normalised).  Text: the head angle (neck -> nose, + = left)
        of the phase's mean pose and of the mean pose, |d_emp| in px over all keypoints and over the body and nose (ears left out)
  a, b, third cells  f_9+ and f_15+ on the near frames, in the four relative-heading groups of geometry.py (as Supp. Fig. S6c):
        share, position R, heading R, enrichment of each label over the near frames (nulls.enrichment); the drawn group (f_9+: same
        heading; f_15+: the group with the largest attack enrichment) with its p against 1,000 per-session circular shifts
        (nulls.label_enrichment, reference = near), the resident's mean shape and its deviation from the mean shape of all present
        frames (px), the intruder's mean shape at the group's mean position and heading, up to N_DOTS intruder centres (random, seed
        0; display only).  The whole phase's enrichment over the near frames, with p
  a, b, fourth cells  f_9- and f_15- on the near frames in the four heading groups (share, position R, heading R, label enrichments,
        the intruder's mean shape); the heading R over all the phase's near frames; the phase's enrichment over the near frames with
        p
  c     P(attack) in 10 px bins of the centroid distance (|DIRC| of the produced frame, 0 to 700 px) over all present frames and
        over the frames with c_k > 0 for k in BEHIND (binomial s.e.).  Text: the share of attack frames below 200 px and between 50 and
        200 px; in 25 px bins from 50 to 200 px (>= MIN_BIN frames of the phase), P(attack | f_k+) / P(attack), the range for f_15+ and
        the largest for the other phases

Ported from figure 5/panels_v2/make_fig5_skeletons_unified.py (panels c-f of Fig 5 before it was split in two, 2026-10-27; the
f_15+ near-frame cell was the k-means cluster of the resident around the intruder, replaced by the heading groups, user 2026-10-27),
make_fig6_f15_attack_vs_distance.py --present --compare --c11 --fine, and
pyscripts/paragraph_f9f15_numbers_present.py, paragraph_neg_phases_present.py.  Writes out/statistics/F6/social_operators.json.
"""

import numpy as np

from dlds_release.data import dyadic as dy, frames, paths

from dlds_release.methods import geometry as gm, nulls, operators as op, readout

N_DOTS = 3000
BEHIND = (15, 9, 6, 3, 2)  # c: the positive phases compared (the social and substrate operators)
MIN_BIN = 100
BODY = [0, 1, 6, 7, 8, 9, 10, 11, 12, 13]  # SELF dimensions of nose, neck, hips and tail base (the ears left out)


def head_angle(pose14):
    """the angle of neck -> nose (deg, + = the resident's left) of a pose in px"""
    p = np.asarray(pose14).reshape(7, 2)
    return float(gm.angle_deg(p[0] - p[3]))


def groups(geo, phase, near, labels, global_shape, rng, draw_group=None):
    """the four heading groups of one phase's near frames"""
    out = []
    for g, name in enumerate(gm.GROUPS):
        sel = phase & (geo.group == g)
        idx = np.flatnonzero(sel)
        cell = gm.resident_centred(geo, idx)
        folds = nulls.enrichment(labels, sel, near)
        e = dict(name=name, n=int(idx.size), share=float(idx.size / phase.sum()), position_R=cell["position_R"], heading_R=cell["heading_R"],
                 folds=folds.tolist(), intruder=cell["intruder"].tolist(), intruder_centre=cell["dots"].mean(0).tolist())
        if draw_group is not None and g == draw_group:
            dots = cell["dots"][np.sort(rng.choice(idx.size, min(N_DOTS, idx.size), replace=False))]
            e.update(resident=cell["resident"].tolist(), deviation=(cell["resident"] - global_shape).tolist(), dots=dots.round(1).tolist())
        out.append(e)
    return out


def main():
    tr = dy.transitions()
    F, C = dy.dictionary(), dy.pooled_coefficients()
    P = tr.present
    K = dy.self_px()
    XO27 = dy.produced_state()
    bearing = dy.intruder_bearing("next")
    near = dy.near(C)
    out = dict(self_px=K.tolist(), readouts={}, near={}, attack_distance={})

    # a, b, first and second cells: SELF and DIRC rows of f_9 and f_15
    for m in (9, 15):
        kind = dy.READOUT_KIND[m]
        ro = readout.readout(dy.readout_block(F[m - 1], kind), kind, C[m - 1], tr.XI, tr.XO, P, frames.THRESHOLD, frames.POSE_FRAME)
        out["xbar"] = ro["mean_input"].tolist()
        ud = op.output_axis(F[m - 1][dy.DIRC, dy.INPUT], C[m - 1], tr.X27[dy.INPUT], P)
        a_u = float(np.arctan2(ud[1], ud[0]))
        for sg, tag in ((1, "+"), (-1, "-")):
            sel = P & (sg * C[m - 1] > 0)
            a_pred = a_u if sg > 0 else float(gm.wrap(a_u + np.pi))
            R, a_emp = gm.resultant(bearing[sel])
            d_px = K * ro[tag]["d_emp"]
            e = dict(op=m, sign=sg, n=ro[tag]["n"], cos=ro[tag]["cos"], pose=ro[tag]["mean"].tolist(), d_emp=ro[tag]["d_emp"].tolist(),
                     u_row=(sg * ro["d_pred"]).tolist(), dirc_pred_deg=float(np.degrees(a_pred)), dirc_emp_deg=float(np.degrees(a_emp)),
                     dirc_R=R, dirc_delta_deg=float(np.degrees(abs(gm.wrap(a_emp - a_pred)))),
                     dirc_side=float(np.mean(sg * (ud @ XO27[dy.DIRC][:, sel]) > 0)),
                     head_deg=head_angle(K * ro[tag]["mean"]), d_px=float(np.linalg.norm(d_px)), d_px_body=float(np.linalg.norm(d_px[BODY])))
            out["readouts"][f"f_{m}{tag}"] = e
            print(f"f_{m}{tag}: n {e['n']:,}, |cos| {e['cos']:.3f}; DIRC predicted {e['dirc_pred_deg']:+.1f}, measured {e['dirc_emp_deg']:+.1f} "
                  f"(R {R:.2f}), Delta {e['dirc_delta_deg']:.1f} deg, predicted side {e['dirc_side']:.3f}; head {e['head_deg']:+.0f} deg; "
                  f"|d_emp| {e['d_px']:.1f} px (body + nose {e['d_px_body']:.1f})")
    out["head_deg_mean_pose"] = head_angle(K * np.asarray(out["xbar"]))

    # a, b, third and fourth cells: the near frames by relative heading
    geo = gm.geometry()
    global_shape = geo.resident[P].mean(0)
    rng = np.random.default_rng(0)
    for m, sg in ((9, 1), (15, 1), (9, -1), (15, -1)):
        phase = near & (sg * C[m - 1] > 0)
        whole = nulls.label_enrichment(phase, near, tr.labels, tr.bounds)
        h_R, h_mean = gm.resultant(geo.heading[phase])
        first = groups(geo, phase, near, tr.labels, global_shape, rng)
        draw = None
        if sg > 0:
            draw = 0 if m == 9 else int(np.argmax([g["folds"][dy.ATTACK] for g in first]))
        gr = groups(geo, phase, near, tr.labels, global_shape, np.random.default_rng(0), draw) if draw is not None else first
        e = dict(op=m, sign=sg, n=int(phase.sum()), heading_R=h_R, heading_mean_deg=float(np.degrees(h_mean)), groups=gr,
                 resident_phase=gm.resident_centred(geo, np.flatnonzero(phase))["resident"].tolist(),
                 folds=whole["enrichment"].tolist(), p_upper=whole["p_upper"].tolist(), p_lower=whole["p_lower"].tolist())
        if draw is not None:
            label = dy.MOUNT if m == 9 else dy.ATTACK
            r = nulls.label_enrichment(phase & (geo.group == draw), near, tr.labels, tr.bounds)
            e.update(drawn=draw, drawn_label=label, drawn_fold=float(r["enrichment"][label]), drawn_p=float(r["p_upper"][label]),
                     drawn_null_mean=float(r["null_mean"][label]))
        out["near"][f"f_{m}{'+' if sg > 0 else '-'}"] = e
        print(f"f_{m}{'+' if sg > 0 else '-'} near: n {e['n']:,}, heading R {h_R:.2f}; " + ", ".join(
            f"{g['name']} {g['share']:.3f} (pos R {g['position_R']:.2f}, attack {g['folds'][0]:.2f}x, mount {g['folds'][2]:.2f}x)" for g in gr)
              + "; phase " + ", ".join(f"{dy.LABELS[k]} {e['folds'][k]:.2f}x (p {e['p_upper'][k]:.3f} / {e['p_lower'][k]:.3f})" for k in range(4))
              + (f"; drawn {gm.GROUPS[draw]} {e['drawn_fold']:.2f}x p {e['drawn_p']:.3f}" if draw is not None else ""))

    # c: attack against the separation
    dist = np.hypot(*dy.intruder_position("next").T)
    atk = tr.labels == dy.ATTACK
    edges = np.arange(0, 701, 10)

    def curve(sel):
        n = np.array([np.sum(sel & (dist >= lo) & (dist < hi)) for lo, hi in zip(edges[:-1], edges[1:])])
        p = np.array([atk[sel & (dist >= lo) & (dist < hi)].mean() if k else np.nan for (lo, hi), k in zip(zip(edges[:-1], edges[1:]), n)])
        se = np.sqrt(p * (1 - p) / np.maximum(n, 1))
        return dict(p=np.where(np.isnan(p), None, p.round(5)).tolist(), se=np.where(np.isnan(se), None, se.round(5)).tolist(), n=n.tolist())

    ae = out["attack_distance"]
    ae.update(edges=edges.tolist(), all=curve(P), phases={str(m): curve(P & (C[m - 1] > 0)) for m in BEHIND},
              share_below_200=float(np.mean(dist[P & atk] < 200)), share_50_200=float(np.mean((dist[P & atk] >= 50) & (dist[P & atk] < 200))))
    e25 = np.arange(50, 201, 25)
    folds = {}
    for m in BEHIND:
        on = P & (C[m - 1] > 0)
        f_ = []
        for lo, hi in zip(e25[:-1], e25[1:]):
            b = (dist >= lo) & (dist < hi)
            if np.sum(on & b) >= MIN_BIN:
                f_.append(float(atk[on & b].mean() / atk[P & b].mean()))
        folds[str(m)] = f_
    ae["folds_50_200"] = folds
    print(f"attack vs distance: {ae['share_below_200']:.3f} of attack frames below 200 px, {ae['share_50_200']:.3f} at 50-200 px; f_15+ / all "
          f"{min(folds['15']):.1f}-{max(folds['15']):.1f}x; largest of the others " + ", ".join(f"f_{m}+ {max(folds[str(m)]):.2f}x" for m in BEHIND[1:]))
    paths.write_statistics("F6", "social_operators", out)


if __name__ == "__main__":
    main()
