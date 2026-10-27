"""Fig 5a, b and result_6:23-48: what the geometry operators f_4, f_11 and f_10 read, and where the intruder is when they are active.
Present transitions; everything an operator reads is taken on the input frame x_t (Methods, Analysis Frames): the scalars z and s, the
separation (mean of the eleven distances, px) and the intruder's position (DIRC features, dyadic.intruder_position('input')).

  a left   z_k = v_{k,s} . x^SELF and s_k = v_{k,d} . x^DIST of f_4 (DIST row), f_11 and f_10 (DIRC rows) (operators.row_svd oriented by
           the mean pose, operators.scalar_inputs), in 25 px bins of the separation from 200 to 775 px: 25th, 50th and 75th percentiles
           (bins with >= 200 frames).  Text: the range of the z medians over their mean, r(s_k, separation) on all present frames
  a right  P(c_4 != 0) in 20 px bins of the separation from 100 to 520 px, for each of the eight bearing octants of the intruder
           (bins with >= 200 frames) and over all bearings; the octant spread per bin, the share of the bin-by-octant variance of
           P(c_4 != 0) that is left once distance is taken out (due to bearing), and the separation where P(c_4 != 0) = 0.5
  b left   the intruder's position on the frames with c_4 != 0 (a random DISPLAY of them, seed 0, display only); the centroid distance
           at which P(c_4 != 0) = 0.5 (10 px bins, >= 100 frames) and the share of c_4 != 0 frames inside it
  b right  the frames with c_11 or c_10 != 0 in eight groups: c_11 alone (+, -), c_10 alone (+, -), both (four sign pairs); each group's
           share and mean position, a random display sample in proportion; the bearing axes u_11 and u_10 (operators.output_axis of
           their DIRC rows), drawn in px (pixels_per_unit of the two DIRC dimensions, median over sessions).  Text: on frames with one of
           the two active, the share whose intruder lies on the side its sign selects (sign(c_k) u_k . x^DIRC > 0, normalised space);
           on co-active frames, the share in the quadrant both signs select

Ported from dLDS/pyscripts/fig_scalars_vs_distance.py (clean frames, f_4 and f_11), diag_f4_bearing_independence.py (clean),
fig_f4_c7silent.py --no-c7 --present and fig_c11_with_f7f10.py --both4top --no-c7 --present --pct (present on the input frame only).
Writes out/statistics/F5/geometry_operators.json.
"""

import numpy as np

from dlds_release.data import dyadic as dy, paths

from dlds_release.methods import geometry as gm, operators as op

Z_EDGES = np.arange(200, 776, 25)
GATE_EDGES = np.arange(100, 521, 20)
OCTANTS = ("behind", "behind-right", "right", "ahead-right", "ahead", "ahead-left", "left", "behind-left")  # from -180 deg
DISPLAY = 40000


def crossing(x, p, level=0.5):
    """the first x at which p reaches the level, interpolated between bins"""
    i = int(np.flatnonzero(p >= level)[0])
    return float(x[i - 1] + (x[i] - x[i - 1]) * (level - p[i - 1]) / (p[i] - p[i - 1]))


def main():
    tr = dy.transitions()
    F, C = dy.dictionary(), dy.pooled_coefficients()
    P = tr.present
    X = tr.X27
    sep = tr.separation
    pos = dy.intruder_position("input")
    rng = np.random.default_rng(0)
    out = dict(z_edges=Z_EDGES.tolist(), gate_edges=GATE_EDGES.tolist(), octants=list(OCTANTS), scalars={})

    # a left: the two scalars of each geometry row against the separation
    xc = (Z_EDGES[:-1] + Z_EDGES[1:]) / 2
    for m, (rows_name, rows) in dy.GEOMETRY_ROWS.items():
        u, S, v = op.row_svd(F[m - 1][rows, dy.INPUT], dy.mean_pose_direction())
        z, s = op.scalar_inputs(v, X[dy.INPUT])
        q = {}
        for name, val in (("z", z), ("s", s)):
            q[name] = [np.quantile(val[b], [0.25, 0.5, 0.75]).tolist() if b.sum() >= 200 else [None] * 3
                       for b in (P & (sep >= lo) & (sep < hi) for lo, hi in zip(Z_EDGES[:-1], Z_EDGES[1:]))]
        ok = np.array([r[1] is not None for r in q["s"]])
        zm = np.array([r[1] for r in q["z"] if r[1] is not None])
        sm = np.array([r[1] for r in q["s"] if r[1] is not None])
        out["scalars"][f"f_{m}"] = dict(op=m, rows=rows_name, **q, z_range_over_mean=float(np.ptp(zm) / zm.mean()),
                                        z_median_range=[float(zm.min()), float(zm.max())], s_median_range=[float(sm.min()), float(sm.max())],
                                        r_s_separation=float(np.corrcoef(s[P], sep[P])[0, 1]),
                                        s_slope_per_100px=float(np.polyfit(xc[ok], sm, 1)[0] * 100))
        e = out["scalars"][f"f_{m}"]
        print(f"f_{m}: z bin medians {e['z_median_range'][0]:.2f}-{e['z_median_range'][1]:.2f} (range / mean {e['z_range_over_mean']:.2f}); "
              f"s {e['s_median_range'][0]:.2f}-{e['s_median_range'][1]:.2f}, r(s, separation) {e['r_s_separation']:.3f}")

    # a right: the gate against the separation, by the intruder's bearing octant
    on4 = C[3] != 0
    deg = gm.angle_deg(pos)
    octant = np.floor(((deg + 180 + 22.5) % 360) / 45).astype(int)
    nb = len(GATE_EDGES) - 1
    Pg, N = np.full((nb, 8), np.nan), np.zeros((nb, 8))
    for i, (lo, hi) in enumerate(zip(GATE_EDGES[:-1], GATE_EDGES[1:])):
        for o in range(8):
            b = P & (sep >= lo) & (sep < hi) & (octant == o)
            N[i, o] = b.sum()
            if b.sum() >= 200:
                Pg[i, o] = on4[b].mean()
    p_all = np.array([on4[P & (sep >= lo) & (sep < hi)].mean() for lo, hi in zip(GATE_EDGES[:-1], GATE_EDGES[1:])])
    xg = (GATE_EDGES[:-1] + GATE_EDGES[1:]) / 2
    spread = np.nanmax(Pg, 1) - np.nanmin(Pg, 1)
    mean_bin = np.nanmean(Pg, 1, keepdims=True)
    grand = np.nansum(N * Pg) / np.nansum(N[~np.isnan(Pg)])
    bearing_share = float(np.nansum(N * (Pg - mean_bin) ** 2) / np.nansum(N * (Pg - grand) ** 2))
    out["gate"] = dict(p=np.where(np.isnan(Pg), None, Pg.round(5)).tolist(), p_all=p_all.round(5).tolist(), n=N.astype(int).tolist(),
                       spread=spread.round(4).tolist(), weighted_spread=float(np.nansum(spread * N.sum(1)) / N.sum()),
                       bearing_share=bearing_share, half_separation=crossing(xg, p_all))
    g = out["gate"]
    print(f"gate: P(c_4 != 0) = 0.5 at {g['half_separation']:.0f} px of mean separation; octant spread {g['weighted_spread']:.3f} "
          f"(weighted); variance left to bearing {bearing_share:.3f}")

    # b left: where the intruder is when f_4 is on
    d = np.hypot(pos[:, 0], pos[:, 1])
    m4 = P & on4
    ed = np.arange(0, 880, 10)
    pr = np.array([on4[b].mean() if b.sum() > 100 else np.nan for b in (P & (d >= lo) & (d < lo + 10) for lo in ed[:-1])])
    r_gate = crossing(ed[:-1] + 5, np.nan_to_num(pr))
    idx = np.flatnonzero(m4)
    show = np.sort(rng.choice(idx, min(DISPLAY, idx.size), replace=False))
    out["f4_positions"] = dict(n=int(m4.sum()), gate_radius=r_gate, inside=float(np.mean(d[m4] < r_gate)),
                               points=pos[show].round(1).tolist())
    print(f"b left: c_4 != 0 on {m4.sum():,} present transitions; P(c_4 != 0) = 0.5 at {r_gate:.0f} px centroid distance; "
          f"{out['f4_positions']['inside']:.3f} of them inside")

    # b right: the compass of f_11 and f_10
    on11, on10 = C[10] != 0, C[9] != 0
    xdirc = X[dy.DIRC]
    axes = {m: op.output_axis(F[m - 1][dy.DIRC, dy.INPUT], C[m - 1], X[dy.INPUT], P) for m in (11, 10)}
    k_dirc = dy.median_px()[dy.DIRC]
    ax_px = {m: (k_dirc * a / np.linalg.norm(k_dirc * a)) for m, a in axes.items()}
    s11, s10 = np.sign(C[10]), np.sign(C[9])
    groups = [("f11+", P & (s11 > 0) & ~on10), ("f11-", P & (s11 < 0) & ~on10), ("f10+", P & (s10 > 0) & ~on11), ("f10-", P & (s10 < 0) & ~on11),
              ("f11+f10+", P & (s11 > 0) & (s10 > 0)), ("f11+f10-", P & (s11 > 0) & (s10 < 0)), ("f11-f10+", P & (s11 < 0) & (s10 > 0)),
              ("f11-f10-", P & (s11 < 0) & (s10 < 0))]
    drawn = P & (on11 | on10)
    proj = {m: axes[m] @ xdirc for m in (11, 10)}
    alone11, alone10, both = P & on11 & ~on10, P & on10 & ~on11, P & on11 & on10
    out["compass"] = dict(n=int(drawn.sum()), axes={str(m): dict(angle_deg=float(gm.angle_deg(a)),
                                                                   angle_px_deg=float(gm.angle_deg(ax_px[m])),
                                                                   px=ax_px[m].tolist()) for m, a in axes.items()},
                          alone_side={"11": float(np.mean(s11[alone11] * proj[11][alone11] > 0)), "10": float(np.mean(s10[alone10] * proj[10][alone10] > 0))},
                          both_quadrant=float(np.mean((s11[both] * proj[11][both] > 0) & (s10[both] * proj[10][both] > 0))),
                          groups=[])
    for name, g in groups:
        gi = np.flatnonzero(g)
        k = int(round(DISPLAY * gi.size / drawn.sum()))
        sh = np.sort(rng.choice(gi, min(k, gi.size), replace=False))
        out["compass"]["groups"].append(dict(name=name, n=int(gi.size), share=float(gi.size / drawn.sum()), mean=pos[gi].mean(0).tolist(),
                                             points=pos[sh].round(1).tolist()))
    cp = out["compass"]
    print(f"b right: {cp['n']:,} frames with c_11 or c_10 != 0; axes u_11 {cp['axes']['11']['angle_deg']:+.1f} deg (px {cp['axes']['11']['angle_px_deg']:+.1f}), "
          f"u_10 {cp['axes']['10']['angle_deg']:+.1f} (px {cp['axes']['10']['angle_px_deg']:+.1f}); one alone, on its side: f_11 "
          f"{cp['alone_side']['11']:.3f}, f_10 {cp['alone_side']['10']:.3f}; both, in their quadrant {cp['both_quadrant']:.3f}")
    print("   groups: " + ", ".join(f"{g['name']} {g['share']:.3f}" for g in cp["groups"]))
    paths.write_statistics("F5", "geometry_operators", out)


if __name__ == "__main__":
    main()
