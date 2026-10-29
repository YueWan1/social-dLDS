"""Analysis: what the three geometry operators f_4, f_11 and f_10 read from the state, and how f_4 gates on the separation of the two
animals while f_11 and f_10 orient towards the intruder.

Each operator is read through one output row M_k = f_k[R, SELF u DIST] (R = DIST for f_4, DIRC for f_11 and f_10) and its leading
singular triple (u_k, sigma_k, v_k), v_k = [v_{k,s}; v_{k,d}] signed so that v_{k,s} points along the mean pose (operators.row_svd).
Then u_k . M_k x = sigma_k (z_k + s_k) with z_k = v_{k,s} . x^SELF and s_k = v_{k,d} . x^DIST (operators.scalar_inputs).

  rows         rank one: the share of the output c_k M_k x on the active frames that lies along u_k (operators.output_share); v_{k,s}
               against the mean pose and v_{k,d} (for f_4 also -u_4) against the uniform vector 1/sqrt(11): acute angles
  scalars      on the active frames, the signs of z_k, s_k and z_k + s_k (and how many frames with z_k + s_k <= 0 have all seven resident
               keypoints at confidence >= 0.5); z_k and s_k against the separation (mean of the eleven distances) in SCALAR_EDGES bins
               (>= MIN_BIN frames): the quartiles, the range of the z medians over their mean, r(s_k, separation) on all frames
  level_form   output = c_k sigma_k (z_k + s_k) frame by frame: Pearson r between w_t = c_k sigma_k v_k . x_t and y_t = u_k . x_{t+1}
               on the active frames, pooled and per session (sessions with >= operators.MIN_SESSION active frames)
               TEST: the circular-shift null (nulls.circular_shift, N = nulls.N_SHIFT, seed nulls.SEED; c_k shifted within each
               session, the active set follows the shifted c), upper-tail p for the pooled r and for the median of the per-session r,
               reported with the null mean (no z)
  gate         f_4 opens with the separation, whatever the bearing: P(c_4 != 0) in GATE_EDGES bins of the separation by the eight
               bearing octants of the intruder (centred ahead; cells >= MIN_BIN frames), the share of its frame-weighted variance
               left to the bearing within a separation bin, the separation where P(c_4 != 0) = 0.5; the same against the centroid
               distance (10 px bins, >= 100 frames) as a radius, and the share of the c_4 != 0 frames inside it and within 100 px;
               the sign of c_4; the labelled behaviours against |c_4| (c_4 = 0, then N_STRENGTH equal-count bins of |c_4| > 0)
  compass      the signs of c_11 and c_10 select the intruder's side: the bearing axis of each DIRC row (operators.output_axis); with
               one of the two active, the share of frames whose intruder lies on the side sign(c_k) u_k selects; with both active,
               the share in the quadrant both select; the eight sign groups
Frames: present transitions; active = coefficient exactly non-zero (frames.py); the separation, the intruder's position (DIRC features)
and the scalars on the input frame x_t, the next pose y_t on x_{t+1}.  Descriptive results carry no test.

Writes out/analyses/geometry.json: settings, results, tests, claims, and display (frame samples and histograms for figures).
"""

import numpy as np

from dlds_release.data import dyadic as dy, frames, paths
from dlds_release.methods import angles as ang, nulls, operators as op

SCALAR_EDGES = np.arange(200, 776, 25)
GATE_EDGES = np.arange(100, 521, 20)
OCTANTS = ("behind", "behind-right", "right", "ahead-right", "ahead", "ahead-left", "left", "behind-left")  # from -180 deg
MIN_BIN, N_STRENGTH = 200, 8
RADIUS_STEP, RADIUS_MIN_BIN, NEAR_PX = 10, 100, 100
DISPLAY, GRID = 40000, 70  # frames drawn per scatter (display only); bins of the level-form histograms


def crossing(x, p, level=0.5):
    """the first x at which p reaches the level, interpolated between bins"""
    i = int(np.flatnonzero(p >= level)[0])
    return float(x[i - 1] + (x[i] - x[i - 1]) * (level - p[i - 1]) / (p[i] - p[i - 1]))


def row_results(F, C, tr, m_hat):
    """rows (rank one, the two vectors), scalars (signs, against the separation), level form with its circular-shift test"""
    X, XO, P, sep = tr.X27, dy.produced_state(), tr.present, tr.separation
    one, trk = np.ones(11) / np.sqrt(11), dy.tracked()
    xc = (SCALAR_EDGES[:-1] + SCALAR_EDGES[1:]) / 2
    rows, scalars, level, tests, hist = {}, {}, {}, {}, {}
    for m, (name, R) in dy.GEOMETRY_ROWS.items():
        key, M, c = f"f_{m}", F[m - 1][R, dy.INPUT], C[m - 1]
        u, S, v = op.row_svd(M, m_hat)
        rows[key] = dict(op=m, rows=name, M=M.tolist(), singular_values=S.tolist(), sigma1_sq_share=float(S[0] ** 2 / np.sum(S ** 2)),
                         output_share=op.output_share(M, c, X[dy.INPUT], P), u=u.tolist(), v_s=v[:14].tolist(), v_d=v[14:].tolist(),
                         angle_vs_mean_pose=ang.line_angle(v[:14], m_hat), angle_vd_uniform=ang.line_angle(v[14:], one))
        if name == "DIST":
            rows[key].update(angle_u_uniform=ang.line_angle(u, one), u_dot_one_sign=float(np.sign(u @ one)))
        else:
            rows[key]["u_angle_deg"] = float(ang.angle_deg(u))
        z, s = op.scalar_inputs(v, X[dy.INPUT])
        act = P & (c != 0)
        q = {n: [np.quantile(val[b], [0.25, 0.5, 0.75]).tolist() if b.sum() >= MIN_BIN else [None] * 3
                 for b in (P & (sep >= lo) & (sep < hi) for lo, hi in zip(SCALAR_EDGES[:-1], SCALAR_EDGES[1:]))] for n, val in (("z", z), ("s", s))}
        ok = np.array([r[1] is not None for r in q["s"]])
        zm, sm = (np.array([r[1] for r in q[n] if r[1] is not None]) for n in ("z", "s"))
        scalars[key] = dict(**op.scalar_signs(v, c, X[dy.INPUT], P, trk), **q, z_range_over_mean=float(np.ptp(zm) / zm.mean()),
                            z_median_range=[float(zm.min()), float(zm.max())], s_median_range=[float(sm.min()), float(sm.max())],
                            r_s_separation=float(np.corrcoef(s[P], sep[P])[0, 1]), s_slope_per_100px=float(np.polyfit(xc[ok], sm, 1)[0] * 100))
        sg, y = S[0] * (v @ X[dy.INPUT]), u @ XO[R]
        rs, med, pooled, W, Y = op.level_form(c, sg, y, P, tr.bounds)
        null = nulls.circular_shift(lambda cs: op.level_form(cs, sg, y, P, tr.bounds)[1:3], c, tr.bounds)
        level[key] = dict(n_frames=int(W.size), n_sessions=len(rs), session_r=rs.tolist(), median_r=med, pooled_r=pooled)
        tests[key] = {stat: nulls.report(obs, nl, f"{stat} Pearson r", "c_k, per session")
                      for stat, obs, nl in (("median", med, null[:, 0]), ("pooled", pooled, null[:, 1]))}
        flip = -1.0 if name == "DIST" else 1.0  # f_4: both axes negated, so that they read as separations
        Wd, Yd = flip * W, flip * Y
        xe, ye = (np.linspace(*np.percentile(a, [0.1, 99.9]), GRID + 1) for a in (Wd, Yd))
        H2 = np.histogram2d(Wd, Yd, bins=[xe, ye])[0]
        hist[key] = dict(flip=flip, hist=H2.T.tolist(), xedges=xe.tolist(), yedges=ye.tolist(), line=[float(a) for a in np.polyfit(Wd, Yd, 1)])
        print(f"{key} ({name} {M.shape[0]}x25): output share {rows[key]['output_share']:.4f}; v_s to mean pose {rows[key]['angle_vs_mean_pose']:.1f} deg, "
              f"v_d to uniform {rows[key]['angle_vd_uniform']:.1f} deg; z + s > 0 on {scalars[key]['zs_pos']:.5f} of {act.sum():,}; "
              f"r(s, separation) {scalars[key]['r_s_separation']:.3f}; level form r {pooled:.3f} pooled (p {tests[key]['pooled']['p']:.4f}), "
              f"{med:.3f} median (p {tests[key]['median']['p']:.4f})")
    return rows, scalars, level, tests, hist


def gate_results(C, tr, pos, rng):
    """the gate of f_4: against the separation by bearing octant, as a radius, its sign, and against the labels"""
    P, sep, on4 = tr.present, tr.separation, C[3] != 0
    octant = np.floor(((ang.angle_deg(pos) + 180 + 22.5) % 360) / 45).astype(int)
    nb = len(GATE_EDGES) - 1
    Pg, N = np.full((nb, 8), np.nan), np.zeros((nb, 8))
    for i, (lo, hi) in enumerate(zip(GATE_EDGES[:-1], GATE_EDGES[1:])):
        for o in range(8):
            b = P & (sep >= lo) & (sep < hi) & (octant == o)
            N[i, o] = b.sum()
            if b.sum() >= MIN_BIN:
                Pg[i, o] = on4[b].mean()
    p_all = np.array([on4[P & (sep >= lo) & (sep < hi)].mean() for lo, hi in zip(GATE_EDGES[:-1], GATE_EDGES[1:])])
    spread = np.nanmax(Pg, 1) - np.nanmin(Pg, 1)
    grand = np.nansum(N * Pg) / np.nansum(N[~np.isnan(Pg)])
    bearing_share = float(np.nansum(N * (Pg - np.nanmean(Pg, 1, keepdims=True)) ** 2) / np.nansum(N * (Pg - grand) ** 2))
    d = np.hypot(pos[:, 0], pos[:, 1])
    m4 = P & on4
    ed = np.arange(0, 880, RADIUS_STEP)
    pr = np.array([on4[b].mean() if b.sum() > RADIUS_MIN_BIN else np.nan for b in (P & (d >= lo) & (d < lo + RADIUS_STEP) for lo in ed[:-1])])
    radius = crossing(ed[:-1] + RADIUS_STEP / 2, np.nan_to_num(pr))
    idx = np.flatnonzero(m4)
    show = np.sort(rng.choice(idx, min(DISPLAY, idx.size), replace=False))
    c4, lab, sp = np.abs(C[3][P]), tr.labels[P], sep[P]
    social = lab != dy.OTHER
    edges = np.quantile(c4[c4 > 0], np.linspace(0, 1, N_STRENGTH + 1))
    edges[-1] += 1e-9
    masks = [c4 == 0] + [(c4 > 0) & (c4 >= edges[i]) & (c4 < edges[i + 1]) for i in range(N_STRENGTH)]
    gate = dict(p=np.where(np.isnan(Pg), None, Pg.round(5)).tolist(), p_all=p_all.round(5).tolist(), n=N.astype(int).tolist(),
                spread=spread.round(4).tolist(), weighted_spread=float(np.nansum(spread * N.sum(1)) / N.sum()), bearing_share=bearing_share,
                half_separation=crossing((GATE_EDGES[:-1] + GATE_EDGES[1:]) / 2, p_all),
                n_on=int(m4.sum()), radius=radius, inside_radius=float(np.mean(d[m4] < radius)),
                on_within_near=float(np.mean(on4[P & (d < NEAR_PX)])), of_on_within_near=float(np.mean(d[m4] < NEAR_PX)),
                positive=int((P & (C[3] > 0)).sum()), negative=int((P & (C[3] < 0)).sum()),
                social_near=float(np.mean(c4[social] == 0)), other_far=float(np.mean(lab[c4 > 0] == dy.OTHER)),
                label_near=[float(np.mean(c4[lab == k] == 0)) for k in range(4)],
                strength_edges=edges.tolist(), strength_bins=[dict(n=int(mk.sum()), social=float(social[mk].mean()),
                                                                   median_separation=float(np.median(sp[mk])),
                                                                   label_shares=[float(np.mean(lab[mk] == k)) for k in range(4)]) for mk in masks])
    print(f"gate: P(c_4 != 0) = 0.5 at {gate['half_separation']:.0f} px separation (bearing share {bearing_share:.4f}) and {radius:.0f} px "
          f"centroid distance ({gate['inside_radius']:.3f} of the {m4.sum():,} active frames inside; within {NEAR_PX} px "
          f"{gate['on_within_near']:.4f} active, {gate['of_on_within_near']:.4f} of the active); c_4 > 0 on {gate['positive']} frames; "
          f"social frames with c_4 = 0 {gate['social_near']:.3f}, 'other' among c_4 != 0 {gate['other_far']:.3f}")
    return gate, pos[show].round(1).tolist()


def compass_results(F, C, tr, pos, rng):
    """the bearing axes of f_11 and f_10 and the sides their signs select"""
    P, X = tr.present, tr.X27
    on11, on10, s11, s10 = C[10] != 0, C[9] != 0, np.sign(C[10]), np.sign(C[9])
    axes = {m: op.output_axis(F[m - 1][dy.DIRC, dy.INPUT], C[m - 1], X[dy.INPUT], P) for m in (11, 10)}
    k_dirc = dy.median_px()[dy.DIRC]
    ax_px = {m: (k_dirc * a / np.linalg.norm(k_dirc * a)) for m, a in axes.items()}
    proj = {m: axes[m] @ X[dy.DIRC] for m in (11, 10)}
    alone11, alone10, both = P & on11 & ~on10, P & on10 & ~on11, P & on11 & on10
    drawn = P & (on11 | on10)
    groups = [("f11+", P & (s11 > 0) & ~on10), ("f11-", P & (s11 < 0) & ~on10), ("f10+", P & (s10 > 0) & ~on11), ("f10-", P & (s10 < 0) & ~on11),
              ("f11+f10+", P & (s11 > 0) & (s10 > 0)), ("f11+f10-", P & (s11 > 0) & (s10 < 0)), ("f11-f10+", P & (s11 < 0) & (s10 > 0)),
              ("f11-f10-", P & (s11 < 0) & (s10 < 0))]
    out = dict(n=int(drawn.sum()), axes={str(m): dict(angle_deg=float(ang.angle_deg(a)), angle_px_deg=float(ang.angle_deg(ax_px[m])),
                                                       px=ax_px[m].tolist()) for m, a in axes.items()},
               alone_side={"11": float(np.mean(s11[alone11] * proj[11][alone11] > 0)), "10": float(np.mean(s10[alone10] * proj[10][alone10] > 0))},
               both_quadrant=float(np.mean((s11[both] * proj[11][both] > 0) & (s10[both] * proj[10][both] > 0))), groups=[])
    points = {}
    for name, g in groups:
        gi = np.flatnonzero(g)
        sh = np.sort(rng.choice(gi, min(int(round(DISPLAY * gi.size / drawn.sum())), gi.size), replace=False))
        out["groups"].append(dict(name=name, n=int(gi.size), share=float(gi.size / drawn.sum()), mean=pos[gi].mean(0).tolist()))
        points[name] = pos[sh].round(1).tolist()
    print(f"compass: axes u_11 {out['axes']['11']['angle_deg']:+.1f} deg, u_10 {out['axes']['10']['angle_deg']:+.1f} deg; one active, on its side: "
          f"f_11 {out['alone_side']['11']:.3f}, f_10 {out['alone_side']['10']:.3f}; both, in their quadrant {out['both_quadrant']:.3f}")
    return out, points


def claims(r, t):
    """the conclusions this analysis supports, one line each, with their test (analyses/conclusions.py collects them)"""
    k = ("f_4", "f_11", "f_10")
    three = lambda f: " / ".join(f(x) for x in k)
    g, cp = r["gate"], r["compass"]
    return [
        dict(id="geometry.rank_one", claim="each geometry operator's output row is rank one on its active frames",
             value="output share along u_k " + three(lambda x: f"{r['rows'][x]['output_share']:.4f}"), test="descriptive"),
        dict(id="geometry.v_s", claim="the SELF part of v_k is the mean pose",
             value="angle " + three(lambda x: f"{r['rows'][x]['angle_vs_mean_pose']:.1f}") + " deg", test="descriptive"),
        dict(id="geometry.v_d", claim="the DIST part of v_k weighs the eleven distances evenly",
             value="angle to 1/sqrt(11) " + three(lambda x: f"{r['rows'][x]['angle_vd_uniform']:.1f}") + " deg", test="descriptive"),
        dict(id="geometry.sign", claim="z_k + s_k > 0 on the active frames",
             value=three(lambda x: f"{100 * r['scalars'][x]['zs_pos']:.3f}%") + " (exceptions " + three(lambda x: str(r['scalars'][x]['zs_nonpos'])) + ")",
             test="descriptive"),
        dict(id="geometry.scalars", claim="z_k is flat in the separation, s_k grows with it",
             value="z range/mean " + three(lambda x: f"{100 * r['scalars'][x]['z_range_over_mean']:.1f}%") + "; r(s, separation) "
                   + three(lambda x: f"{r['scalars'][x]['r_s_separation']:.2f}"), test="descriptive"),
        dict(id="geometry.level_form", claim="the output is c_k sigma_k (z_k + s_k) along u_k, frame by frame",
             value="pooled r " + three(lambda x: f"{r['level_form'][x]['pooled_r']:.3f}") + "; median session r "
                   + three(lambda x: f"{r['level_form'][x]['median_r']:.3f}"),
             test=f"circular-shift null of c_k, N {nulls.N_SHIFT}: p " + three(lambda x: nulls.p_text(t['level_form'][x]['pooled']['p'], nulls.N_SHIFT))),
        dict(id="geometry.gate_bearing", claim="f_4 opens with the separation, not with the intruder's bearing",
             value=f"bearing share of the variance {g['bearing_share']:.4f}; P(c_4 != 0) = 0.5 at {g['half_separation']:.0f} px separation",
             test="descriptive"),
        dict(id="geometry.gate_radius", claim="f_4 is off when the intruder is close",
             value=f"radius {g['radius']:.0f} px centroid distance; {100 * g['inside_radius']:.1f}% of the active frames inside; within "
                   f"{NEAR_PX} px {100 * g['on_within_near']:.1f}% of frames active", test="descriptive"),
        dict(id="geometry.gate_sign", claim="c_4 takes one sign",
             value=f"{g['negative']:,} negative, {g['positive']} positive active frames", test="descriptive"),
        dict(id="geometry.gate_behaviour", claim="the labelled social behaviours happen with the gate closed",
             value=f"social frames with c_4 = 0 {100 * g['social_near']:.1f}%; 'other' among c_4 != 0 {100 * g['other_far']:.1f}%",
             test="descriptive"),
        dict(id="geometry.compass", claim="the signs of c_11 and c_10 select the intruder's side",
             value=f"one active, on the selected side: f_11 {100 * cp['alone_side']['11']:.1f}%, f_10 {100 * cp['alone_side']['10']:.1f}%; "
                   f"both active, in the selected quadrant {100 * cp['both_quadrant']:.1f}%", test="descriptive"),
    ]


def main():
    tr = dy.transitions()
    F, C = dy.dictionary(), dy.pooled_coefficients()
    pos = dy.intruder_position("input")
    m_hat = dy.mean_pose_direction()
    rng = np.random.default_rng(0)  # display samples only: the f_4 frames first, then the eight compass groups
    rows, scalars, level, tests, hist = row_results(F, C, tr, m_hat)
    gate, f4_points = gate_results(C, tr, pos, rng)
    compass, compass_points = compass_results(F, C, tr, pos, rng)
    results = dict(rows=rows, scalars=scalars, level_form=level, gate=gate, compass=compass)
    out = dict(
        settings=dict(frames="present transitions; read quantities on x_t, the next pose on x_{t+1}", threshold=frames.THRESHOLD,
                      n_present=int(tr.present.sum()), n_shift=nulls.N_SHIFT, seed=nulls.SEED, min_session=op.MIN_SESSION, min_bin=MIN_BIN,
                      scalar_edges=SCALAR_EDGES.tolist(), gate_edges=GATE_EDGES.tolist(), octants=list(OCTANTS), radius_step=RADIUS_STEP,
                      near_px=NEAR_PX, n_strength=N_STRENGTH),
        results=results, tests=dict(level_form=tests), claims=claims(results, dict(level_form=tests)),
        display=dict(f4_points=f4_points, compass_points=compass_points, level_form=hist, mean_pose=tr.X27[dy.SELF][:, tr.present].mean(1).tolist(),
                     self_px=dy.self_px().tolist(), dist_order=list(dy.DIST_ORDER), dist_names=list(dy.DIST_NAMES)))
    paths.write_result("geometry", out)


if __name__ == "__main__":
    main()
