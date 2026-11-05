"""The tests of the action prediction of each pose operator (Fig 2a and Supp. Fig. S2a for the single mouse, S2b, c for the dyadic
operators), from out/analyses/<dataset>/action_prediction.json; one pdf per panel in out/figures/action_prediction_tests/<dataset>/."""

import matplotlib.pyplot as plt

from dlds_release.data import paths
from dlds_release.plotting import labels as lb, panels as pn, style

DATASETS = ("dyadic", "single")
BLOCK = {"eig2": r"SELF$\leftarrow$SELF, two leading eigenvectors", "eig1": r"SELF$\leftarrow$SELF, leading eigenvector",
         "row": f"SELF output row, {lb.vec('u', 1)}"}  # the block each kind of prediction is read from


def ops(G):
    return [(k, e["op"]) for k, e in G["results"]["operators"].items()]


def view(G):
    R, T, D = G["results"]["operators"], G["tests"]["circular_shift"], G["display"]
    return {k: dict(R[k], tests={t: dict(T[k][t], null=D["null"][k][t]) for t in T[k]}) for k in R}


def n_used(e):
    return 2 if e["kind"] == "eig2" else 1


def draw_spectrum(ax, e):
    if e["kind"] == "row":
        pn.singular_values(ax, e["singular_values"])
    else:
        pn.eigenvalues(ax, e["eigenvalues"], n_used(e))


def spectrum_numbers(e):
    if e["kind"] == "row":
        s = e["singular_values"]
        return [lb.singular_value(1, s[0])] + ([lb.output_on(e["output_share"])] if "output_share" in e else [])
    return [lb.eigenvalue(k + 1, e["eigenvalues"][k][0]) for k in range(n_used(e))]


def draw_null(ax, t, floor):
    pn.null_histogram(ax, t["null"], t["obs"], f"{lb.cos(t['obs'])}\n{lb.p_label(t['p'], floor)}")


def untested(e, tag):
    frac = e["frac"][tag]
    return lb.not_tested(frac=frac) if frac > 0.5 else lb.not_tested(n=e["n"][tag])


def draw(ds):
    G = paths.read_result(f"{ds}/action_prediction")
    st = view(G)
    n_shift = G["settings"]["n_shift"]
    out, OPS = paths.out_dir("figures", "action_prediction_tests", ds), ops(G)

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


def main():
    for ds in DATASETS:
        draw(ds)


if __name__ == "__main__":
    main()
