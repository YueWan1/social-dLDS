"""Supp. Fig. S5 (and the f_4 / f_11 / f_10 numbers of result_6): the geometry operators read through one output row each.

Read-out block (result_6, Eq. general): M_k = f_k[rows, SELF u DIST] with rows DIST for f_4 (11 x 25) and DIRC for f_11, f_10
(2 x 25); leading singular triple (u_k, sigma_k, v_k), v_k = [v_{k,s}; v_{k,d}] oriented so that v_{k,s} . m_hat > 0 (m_hat = unit
mean SELF pose over present transitions), u_k carrying the sign.

  a  M_k itself, and the share of its output on the active frames that lies along u_k (operators.output_share; the rank-one check,
     eta_1 of Methods; the singular values and sigma_1^2 / sum sigma^2 kept for reference)
  b  -u_4 and v_{k,d} against the uniform vector 1 / sqrt(11): weights and angles (normalised space)
  c  v_{k,s} against the mean pose: vector and angle
  d  the gate: present frames binned by |c_4| (c_4 = 0, then eight equal-count bins of |c_4| > 0); per bin the shares of 'other' and
     of labelled social frames (attack, investigation, mount; raw label of the produced frame) and the median separation (mean of
     the eleven distances on the input frame, px); the share of social frames with c_4 = 0 and of 'other' among c_4 != 0 (result_6)
  e  level form: w_t = c_k(t) sigma_k v_k . x_t against y_t = u_k . x_{t+1} (rows of M_k) on present transitions with c_k(t) != 0;
     pooled Pearson r, drawn as a 2-D histogram with the least-squares line (all frames; f_4 with both axes negated so that they
     read as separations); per-session r (sessions with >= 50 such frames) and its median for the caption; null: 1,000
     per-session circular shifts of c_k (the active set follows the shifted c; nulls.statistic_null, seed 0)

Ported from dLDS/pyscripts/fig_s0_unified_four_ops.py 4 11 10 --present, fig_f4_ubar_px.py, fig_gate_social_boundary.py --present
and fig_level_form_pearson_present.py (supp_08b_geometry_ops_present/numbers.txt).  Differences: the gate's separation is read on
the input frame as everywhere else (the old script used t + 1); the null uses nulls.session_lags (every session shifted with its
whole series, then the present mask applied).  Writes out/statistics/S5/geometry_readout.json.
"""

import json

import numpy as np

from dlds_release import dyadic as dy, nulls, operators as op, paths
from dlds_release.geometry import line_angle, unit

OPERATORS = {4: ("DIST", dy.DIST), 11: ("DIRC", dy.DIRC), 10: ("DIRC", dy.DIRC)}
N_BINS, GRID = 8, 70


def main():
    tr = dy.transitions()
    F, C = dy.dictionary(), dy.pooled_coefficients()
    X = tr.X27
    XO = np.concatenate([dy.normalise(dy.features_raw(s))[:, 1:k + 1] for s, k in zip(tr.sids, tr.n)], 1)  # produced frame, all 27
    m_hat = unit(X[dy.SELF][:, tr.present].mean(1))
    one = np.ones(11) / np.sqrt(11)
    res = {}
    for m, (rows_name, rows) in OPERATORS.items():
        M = F[m - 1][rows, dy.INPUT]
        u, S, v = op.row_svd(M, m_hat)
        c = C[m - 1]
        e = dict(op=m, rows=rows_name, M=M.tolist(), singular_values=S.tolist(), sigma1_sq_share=float(S[0] ** 2 / np.sum(S ** 2)),
                 output_share=op.output_share(M, c, X[dy.INPUT], tr.present), u=u.tolist(), v_s=v[:14].tolist(), v_d=v[14:].tolist(),
                 angle_vs_mean_pose=line_angle(v[:14], m_hat), angle_vd_uniform=line_angle(v[14:], one))
        if rows_name == "DIST":
            e["angle_u_uniform"] = line_angle(u, one)
            e["u_dot_one_sign"] = float(np.sign(u @ one))
        else:
            e["u_angle_deg"] = float(np.degrees(np.arctan2(u[1], u[0])))  # x = forward, y = left
        sg = S[0] * (v @ X[dy.INPUT])
        y = u @ XO[rows]
        rs, med, pooled, W, Y = op.level_form(c, sg, y, tr.present, tr.bounds)
        null = nulls.statistic_null(lambda cs: op.level_form(cs, sg, y, tr.present, tr.bounds)[1:3], c, tr.bounds)
        flip = -1.0 if rows_name == "DIST" else 1.0  # f_4: both axes negated, so that they read as separations
        Wd, Yd = flip * W, flip * Y
        xe = np.linspace(*np.percentile(Wd, [0.1, 99.9]), GRID + 1)
        ye = np.linspace(*np.percentile(Yd, [0.1, 99.9]), GRID + 1)
        H2, _, _ = np.histogram2d(Wd, Yd, bins=[xe, ye])
        slope, icpt = np.polyfit(Wd, Yd, 1)
        e["level_form"] = dict(
            session_r=rs.tolist(), n_sessions=len(rs), median_r=med, pooled_r=pooled, n_frames=int(W.size),
            median_null=[float(null[:, 0].mean()), float(null[:, 0].std(ddof=1))], pooled_null=[float(null[:, 1].mean()), float(null[:, 1].std(ddof=1))],
            z_median=nulls.z_score(med, null[:, 0]), p_median=nulls.p_upper(med, null[:, 0]),
            z_pooled=nulls.z_score(pooled, null[:, 1]), p_pooled=nulls.p_upper(pooled, null[:, 1]),
            flip=flip, hist=H2.T.tolist(), xedges=xe.tolist(), yedges=ye.tolist(), line=[float(slope), float(icpt)])
        lf = e["level_form"]
        print(f"f_{m} ({rows_name} {M.shape[0]}x25): sigma {S[:3].round(3)}, sigma1^2 share {e['sigma1_sq_share']:.3f}, output share "
              f"{e['output_share']:.3f}; v_s to mean pose {e['angle_vs_mean_pose']:.1f} deg, v_d to uniform {e['angle_vd_uniform']:.1f} deg"
              + (f"; u to uniform {e['angle_u_uniform']:.1f} deg (sign {e['u_dot_one_sign']:+.0f})" if rows_name == "DIST" else f"; u at {e['u_angle_deg']:+.1f} deg"))
        print(f"   level form: median r {med:.3f} over {len(rs)} sessions (z {lf['z_median']:.1f}, p {lf['p_median']:.4f}); pooled r {pooled:.3f} "
              f"over {W.size:,} frames (null {lf['pooled_null'][0]:.3f} +/- {lf['pooled_null'][1]:.3f}, z {lf['z_pooled']:.1f}, p {lf['p_pooled']:.4f}); "
              f"per-session 5-95% [{np.percentile(rs, 5):.2f}, {np.percentile(rs, 95):.2f}], min {rs.min():.2f}")
        res[f"f_{m}"] = e
    # gate
    PR = tr.present
    c4, lab, sep = np.abs(C[3][PR]), tr.labels[PR], tr.separation[PR]
    social = lab != dy.OTHER
    edges = np.quantile(c4[c4 > 0], np.linspace(0, 1, N_BINS + 1))
    edges[-1] += 1e-9
    masks = [c4 == 0] + [(c4 > 0) & (c4 >= edges[i]) & (c4 < edges[i + 1]) for i in range(N_BINS)]
    gate = dict(edges=edges.tolist(), bins=[dict(n=int(mk.sum()), social=float(social[mk].mean()), median_separation=float(np.median(sep[mk])),
                                                 label_shares=[float(np.mean(lab[mk] == k)) for k in range(4)]) for mk in masks],
                social_near=float(np.mean(c4[social] == 0)), other_far=float(np.mean(lab[c4 > 0] == dy.OTHER)),
                label_near=[float(np.mean(c4[lab == k] == 0)) for k in range(4)], n_present=int(PR.sum()))
    print(f"gate: social frames with c_4 = 0 {gate['social_near']:.3f}; 'other' among c_4 != 0 {gate['other_far']:.3f}; by label "
          + ", ".join(f"{dy.LABELS[k]} {gate['label_near'][k]:.3f}" for k in range(4)))
    for i, b in enumerate(gate["bins"]):
        print(f"   bin {i}: n {b['n']:,} social {b['social']:.3f} median separation {b['median_separation']:.0f} px")
    out = paths.out_dir("statistics", "S5") / "geometry_readout.json"
    out.write_text(json.dumps(dict(n_shift=nulls.N_SHIFT, seed=nulls.SEED, min_session=op.MIN_SESSION, mean_pose=X[dy.SELF][:, PR].mean(1).tolist(),
                                   self_px=dy.self_px().tolist(), dist_order=list(dy.DIST_ORDER), dist_names=list(dy.DIST_NAMES),
                                   operators=res, gate=gate)))
    print("wrote", out)


if __name__ == "__main__":
    main()
