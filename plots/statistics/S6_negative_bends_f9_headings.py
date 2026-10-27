"""Supp. Fig. S6 (and result_5:38, result_7:50-53): the negative phases of the two bends, and f_9+ on the near frames by relative
heading.

  a, b  f_2- and f_6-: the pose read-out of Supp. Fig. S4 (readout.readout on SELF<-SELF, 'eig2'; present transitions, c exactly
        non-zero, produced frame): the phase's mean pose, d_emp, the prediction -d_pred (the negative phase moves the other way), |cos|
  c     f_9+ on the near frames (present, c_4 = 0, c_9 > 0), in the four relative-heading groups (geometry.py): share of the phase's
        near frames, n, R of the intruder's bearing in the resident frame (position R) and of the relative heading, mount enrichment
        P(mount | group) / P(mount | near) with the raw label of the produced frame; the resident's and the intruder's mean shapes
        (resident frame) and up to 3,000 intruder centres per group (random, seed 0; display only).  The old panel c (intruder
        positions of +/- f_9 on the far frames) is removed (user 2026-10-27: not cited).

Ported from figure 5/panels_v2/make_fig5_skeletons_unified.py (substrate_f{2,6}_neg with |c| >= 0.05 on x_t; suppf9_pos_heading_*
with the present mask on the input frame only).  Writes out/statistics/S6/negative_bends_f9_headings.json.
"""

import json

import numpy as np

from dlds_release import dyadic as dy, frames, geometry as gm, paths, readout

N_DOTS = 3000


def main():
    tr = dy.transitions()
    F, C = dy.dictionary(), dy.pooled_coefficients()
    out = dict(self_px=dy.self_px().tolist(), bends={}, headings={})
    for m in (2, 6):
        ro = readout.readout(F[m - 1][dy.SELF, dy.SELF], "eig2", C[m - 1], tr.XI, tr.XO, tr.present, frames.THRESHOLD, frames.POSE_FRAME)
        out["xbar"] = ro["mean_input"].tolist()
        out["bends"][f"f_{m}"] = dict(op=m, sign=-1, n=ro["-"]["n"], cos=ro["-"]["cos"], pose=ro["-"]["mean"].tolist(),
                                      d_emp=ro["-"]["d_emp"].tolist(), u_row=(-ro["d_pred"]).tolist())
        print(f"f_{m}-: n {ro['-']['n']:,}, |cos| {ro['-']['cos']:.3f}")
    geo = gm.geometry()
    near = tr.present & (C[3] == 0)
    mount_near = np.mean(tr.labels[near] == dy.MOUNT)
    phase = near & (C[8] > 0)
    rng = np.random.default_rng(0)
    out["headings"] = dict(op=9, sign=1, n=int(phase.sum()), mount_fold_phase=float(np.mean(tr.labels[phase] == dy.MOUNT) / mount_near),
                           groups=[])
    print(f"f_9+ near: n {phase.sum():,}, mount {out['headings']['mount_fold_phase']:.2f}x the near frames")
    for g, name in enumerate(gm.GROUPS):
        idx = np.flatnonzero(phase & (geo.group == g))
        cell = gm.resident_centred(geo, idx)
        dots = cell["dots"][np.sort(rng.choice(idx.size, min(N_DOTS, idx.size), replace=False))]
        e = dict(name=name, n=int(idx.size), share=idx.size / phase.sum(), position_R=cell["position_R"], heading_R=cell["heading_R"],
                 mount_fold=float(np.mean(tr.labels[idx] == dy.MOUNT) / mount_near),
                 label_folds=[float(np.mean(tr.labels[idx] == k) / np.mean(tr.labels[near] == k)) for k in range(4)],
                 resident=cell["resident"].tolist(), intruder=cell["intruder"].tolist(), dots=dots.round(1).tolist(),
                 intruder_centre=cell["dots"].mean(0).tolist())
        out["headings"]["groups"].append(e)
        print(f"   {name:<13} n {e['n']:>6,} ({e['share']:.3f}); position R {e['position_R']:.2f}, heading R {e['heading_R']:.2f}; "
              + ", ".join(f"{dy.LABELS[k]} {e['label_folds'][k]:.2f}x" for k in range(4)) + " near")
    path = paths.out_dir("statistics", "S6") / "negative_bends_f9_headings.json"
    path.write_text(json.dumps(out))
    print("wrote", path)


if __name__ == "__main__":
    main()
