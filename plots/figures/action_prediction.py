"""The tests of the action predictions of f_2, f_3, f_6, f_9 and f_15 (out/analyses/action_prediction.json,
analyses/action_prediction.py: results "operators", tests "circular_shift", display "plane" and "null").  One file per panel, in
out/figures/action_prediction_tests/, one column per operator:

  spectra.pdf          the spectrum of the block the prediction uses: eigenvalues of SELF<-SELF in the complex plane (f_2, f_3, f_6;
                       the one or two the prediction uses in green, with their values) or singular values of the SELF output row
                       (f_9, f_15; sigma_1 in green, with the share of the row's output on its active frames along u_1)
  leading_planes.pdf   the active frames in the leading plane coloured by c, with d_pred, the measured deviation d_emp of each phase
                       and the leading directions v_1, v_2 (f_2, f_6); the in-plane share of each d_emp and r(|c|, |proj|)
  alignment_nulls.pdf  per phase (top c > 0, bottom c < 0), the alignment |cos(d_pred, d_emp)| (red) against its per-session
                       circular-shift null, with p; a phase without a test says why

The draw_* functions draw the data of a panel on an axes, with the same calls as the print layout of the paper's figure (kept by
the authors, not in the release); everything else here is the plain layout of this release.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colormaps
from matplotlib.lines import Line2D

from dlds_release.data import paths
from dlds_release.plotting import labels as lb, panels as pn, skeleton as sk, style

OPS = [("f_2", 2), ("f_3", 3), ("f_6", 6), ("f_9", 9), ("f_15", 15)]
BLOCK = {"eig2": r"SELF$\leftarrow$SELF, two leading eigenvectors", "eig1": r"SELF$\leftarrow$SELF, leading eigenvector",
         "row": f"SELF output row, {lb.vec('u', 1)}"}  # the block each kind of prediction is read from


def view(G):
    """one entry per operator: the results, its plane and its tests with their null"""
    R, T, D = G["results"]["operators"], G["tests"]["circular_shift"], G["display"]
    return {k: dict(R[k], plane=D["plane"][k], tests={t: dict(T[k][t], null=D["null"][k][t]) for t in T[k]}) for k in R}


# ---- the data of each panel ----------------------------------------------------------------------------------------------------
def n_used(e):
    """how many eigenvalues of SELF<-SELF the prediction uses (two for f_2 and f_6, one for f_3)"""
    return 2 if e["kind"] == "eig2" else 1


def draw_spectrum(ax, e):
    """the eigenvalues of SELF<-SELF in the complex plane with the unit circle, the ones the prediction uses in green, or (an
    output-row operator) the singular values of the SELF output row as bars, sigma_1 in green"""
    if e["kind"] == "row":
        pn.singular_values(ax, e["singular_values"])
    else:
        pn.eigenvalues(ax, e["eigenvalues"], n_used(e))


def spectrum_numbers(e):
    """the values written on a spectrum: lambda_k of the eigenvalues used, or sigma_1 and the output share on u_1"""
    if e["kind"] == "row":
        s = e["singular_values"]
        return [lb.singular_value(1, s[0])] + ([lb.output_on(e["output_share"])] if "output_share" in e else [])
    return [lb.eigenvalue(k + 1, e["eigenvalues"][k][0]) for k in range(n_used(e))]


def plane_limit(st, ops=OPS):
    """one axis range for every leading plane: 1.1 x the largest 95th percentile of the points' distance from 0 (at least 1.15)"""
    return max(1.15, 1.1 * max(float(np.percentile(np.hypot(*np.asarray(st[k]["plane"]["points"]).T), 95)) for k, _ in ops))


def draw_plane(ax, e, lim):
    """the active frames in the leading plane (coolwarm by c), v_1, v_2 (grey; f_2, f_6), d_pred (green) and the unit measured
    deviation of each phase (dark red +, navy -), unlabelled, on -lim..lim"""
    pl = e["plane"]
    pn.eigenplane_cloud(ax, pl["points"], pl["c"], pl["d_pred"], axes_vectors=pl["vectors"] if e["kind"] == "eig2" else (),
                        phases={k: v["unit"] for k, v in pl["phases"].items()}, lim=lim, labels=False)


def plane_numbers(e):
    """the values written under a leading plane: the in-plane share of each d_emp and, with both phases, r(|c|, |proj|)"""
    pl = e["plane"]
    lines = [lb.in_plane(v["in_plane"], k) for k, v in pl["phases"].items()]
    return lines + ([lb.r(pl["corr_absc_absproj"], of=lb.R_ABSC_PROJ)] if len(pl["phases"]) == 2 else [])


def draw_null(ax, t, floor):
    """one phase's circular-shift null (grey) with the observed |cos| (red), |cos| and p written at the top left"""
    pn.null_histogram(ax, t["null"], t["obs"], f"{lb.cos(t['obs'])}\n{lb.p_label(t['p'], floor)}")


def untested(e, tag):
    """why a phase has no test: it covers almost every frame, or it has too few frames"""
    frac = e["frac"][tag]
    return lb.not_tested(frac=frac) if frac > 0.5 else lb.not_tested(n=e["n"][tag])


def plane_key():
    """legend handles of a leading plane (draw_plane)"""
    cmap = colormaps["coolwarm"]
    return [Line2D([], [], color=sk.PREDICTED, lw=1.2, label=lb.D_PRED),
            Line2D([], [], color=pn.PHASE_COLOUR["+"], lw=1.1, label=lb.d_emp("+")),
            Line2D([], [], color=pn.PHASE_COLOUR["-"], lw=1.1, label=lb.d_emp("-")),
            Line2D([], [], color=pn.AXIS_GREY, lw=0.6, label=f"{lb.vec('v', 1)}, {lb.vec('v', 2)}"),
            Line2D([], [], color=cmap(1.0), ls="", marker="o", ms=4, label="active frame, $c > 0$"),
            Line2D([], [], color=cmap(0.0), ls="", marker="o", ms=4, label="active frame, $c < 0$")]


# ---- the release panels --------------------------------------------------------------------------------------------------------
def main():
    G = paths.read_result("action_prediction")
    st = view(G)
    n_shift = G["settings"]["n_shift"]
    out = paths.out_dir("figures", "action_prediction_tests")

    fig, axes = plt.subplots(1, len(OPS), figsize=(14, 3.6), layout="constrained")
    for ax, (key, m) in zip(axes, OPS):
        e = st[key]
        draw_spectrum(ax, e)
        ax.set_title(f"{lb.op(m)}: {BLOCK[e['kind']]}", fontsize=9)
        if e["kind"] == "row":
            ax.set_xlabel("index $i$")
            ax.set_ylabel(r"$\sigma_i$")
            ax.text(0.97, 0.97, "\n".join(spectrum_numbers(e)), transform=ax.transAxes, ha="right", va="top")
        else:
            ax.set_xlabel(r"Re $\lambda$")
            ax.set_ylabel(r"Im $\lambda$")
            ax.text(0.97, 0.03, "\n".join(spectrum_numbers(e)), transform=ax.transAxes, ha="right", va="bottom")
    fig.suptitle("spectrum of the block each action prediction uses: eigenvalues of SELF$\\leftarrow$SELF and the unit circle, or "
                 "singular values of the SELF output row; green, the values the prediction uses")
    style.save_panel(fig, out / "spectra.pdf")

    lim = plane_limit(st)
    fig, axes = plt.subplots(1, len(OPS), figsize=(14, 3.9), layout="constrained")
    for ax, (key, m) in zip(axes, OPS):
        e = st[key]
        draw_plane(ax, e, lim)
        name = "u" if e["kind"] == "row" else "v"
        ax.set_xlabel(f"along {lb.vec(name, 1)}")
        ax.set_ylabel(f"along {lb.vec(name, 2)}")
        ax.set_title("\n".join([lb.op(m)] + plane_numbers(e)), fontsize=9)
    fig.legend(handles=plane_key(), loc="outside lower center", ncol=6, frameon=False)
    fig.suptitle("active frames of each operator in its leading plane, coloured by $c$, with the prediction and the measured "
                 "deviation of each phase (unit length)")
    style.save_panel(fig, out / "leading_planes.pdf")

    floor = 1 / (n_shift + 1)
    fig, axes = plt.subplots(2, len(OPS), figsize=(14, 5.4), layout="constrained")
    for row, tag in zip(axes, ("+", "-")):
        for j, (ax, (key, m)) in enumerate(zip(row, OPS)):
            e = st[key]
            t = e["tests"].get(tag)
            if t is None:
                ax.set_axis_off()
                ax.text(0.5, 0.5, f"{lb.phase(m, tag)}\n{untested(e, tag)}", transform=ax.transAxes, ha="center", va="center")
                continue
            draw_null(ax, t, floor)
            ax.texts[-1].set_fontsize(9)  # |cos| and p, at the size of this layout
            ax.set_title(lb.phase(m, tag))
            ax.set_xlabel(lb.COS_PRED_EMP)
            if j == 0:
                ax.set_ylabel("null count")
    fig.suptitle(f"alignment of each phase (red) against {n_shift:,} per-session circular shifts of $c$ (grey); top $c > 0$, "
                 f"bottom $c < 0$")
    style.save_panel(fig, out / "alignment_nulls.pdf")


if __name__ == "__main__":
    main()
