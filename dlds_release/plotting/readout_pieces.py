"""The pieces of the pose read-out figures (Supp. Figs S3 and S4), one column per operator, drawn from readout.summary entries.

  spectra   eigenvalues of a square block in the complex plane, or singular values of a row with its output share on u_1
  planes    the active frames in the leading plane, coloured by c, with d_pred, d_emp of each phase and the leading directions; below
            each plot the in-plane share of each d_emp and r(|c|, |proj|); one arrow key beside the title
  nulls     per phase, |cos(d_pred, d_emp)| against its circular-shift null; +c phases on the top row, -c phases below; a phase
            without a test says why

A figure script gives the operators, a Columns geometry, the piece sizes, the panel letter and a heading (keypoint-MoSeq style:
what the plots show, lowercase, regular weight, centred over the columns); every word and number format comes from labels.py.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import labels as lb, panels as pn, style


@dataclass
class Columns:
    """one column per operator: left edge of the first, width (= height) of each plot, gap between them (mm)"""
    x0: float
    size: float
    gap: float

    def x(self, j):
        return self.x0 + j * (self.size + self.gap)

    def centre(self, j):
        return self.x(j) + self.size / 2


def _axis_names(kind):
    return ("u", "u") if kind == "row" else ("v", "v")


def _head(fig, W, H, cols, n, letter, heading, y=None):
    """the panel letter at the top left and the heading centred over the n columns"""
    pn.letter(fig, W, H, 0.5, H - 0.3, letter)
    pn.heading(fig, W, H, (cols.x(0) + cols.x(n - 1) + cols.size) / 2, H - 0.6 if y is None else y, heading)


def spectra(st, ops, cols, path, letter, heading, H=35.0, y=7.0, W=style.TEXTWIDTH_MM):
    """ops: [(key in st, m)]; st: {key: summary entry}"""
    fig = style.figure(W, H)
    _head(fig, W, H, cols, len(ops), letter, heading)
    first_row = True
    for j, (key, m) in enumerate(ops):
        e = st[key]
        ax = pn.axes_mm(fig, W, H, cols.x(j), y, cols.size, cols.size)
        ax.set_title(lb.op(m), fontsize=style.BASE_PT, pad=2)
        if e["kind"] == "row":
            s = e["singular_values"]
            pn.singular_values(ax, s)
            ax.set_xlabel("index $i$", labelpad=1)
            ax.set_yticks([0, 1])
            if first_row:
                ax.set_yticklabels(["0", "1"])
                ax.set_ylabel(r"$\sigma_i$", labelpad=0)
                first_row = False
            else:
                ax.set_yticklabels([])
            txt = [lb.singular_value(1, s[0])] + ([lb.output_on(e["output_share"])] if "output_share" in e else [])
            ax.text(0.97, 0.97, "\n".join(txt), transform=ax.transAxes, ha="right", va="top", fontsize=style.MIN_PT)
        else:
            used = 2 if e["kind"] == "eig2" else 1
            pn.eigenvalues(ax, e["eigenvalues"], used)
            ax.set_xlabel(r"Re $\lambda$", labelpad=1)
            if j == 0:
                ax.set_ylabel(r"Im $\lambda$", labelpad=0)
            else:
                ax.set_yticklabels([])
            ax.text(0.97, 0.03, "\n".join(lb.eigenvalue(k + 1, e["eigenvalues"][k][0]) for k in range(used)), transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=style.MIN_PT)
    style.save(fig, path, W, H)


def planes(st, ops, cols, path, letter, heading, H, y, key_x, W=style.TEXTWIDTH_MM, line=2.9, text_gap=7.2):
    """the leading-plane clouds on one axis range; below each, the in-plane share of each d_emp and, for operators with both
    phases, r(|c|, |proj|); the arrow key on the line under the heading"""
    fig = style.figure(W, H)
    _head(fig, W, H, cols, len(ops), letter, heading)
    pn.arrow_key(fig, W, H, key_x, H - 4.6, [(pn.sk.PREDICTED, lb.D_PRED), (pn.PHASE_COLOUR["+"], lb.d_emp("+")),
                                            (pn.PHASE_COLOUR["-"], lb.d_emp("-")), (pn.AXIS_GREY, f"{lb.vec('v', 1)}, {lb.vec('v', 2)}")])
    lim = max(1.15, 1.1 * max(float(np.percentile(np.hypot(*np.asarray(st[k]["plane"]["points"]).T), 95)) for k, _ in ops))
    for j, (key, m) in enumerate(ops):
        e = st[key]
        pl = e["plane"]
        ax = pn.axes_mm(fig, W, H, cols.x(j), y, cols.size, cols.size)
        pn.eigenplane_cloud(ax, pl["points"], pl["c"], pl["d_pred"], axes_vectors=pl["vectors"] if e["kind"] == "eig2" else (),
                            phases={k: v["unit"] for k, v in pl["phases"].items()}, lim=lim, labels=False)
        ax.set_title(lb.op(m), fontsize=style.BASE_PT, pad=2)
        ticks = [-1, 0, 1] if lim < 2 else [-2, 0, 2]
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        if j > 0:
            ax.set_yticklabels([])
        a, b = _axis_names(e["kind"])
        ax.set_xlabel(f"along {lb.vec(a, 1)}", labelpad=1)
        if j == 0 or _axis_names(st[ops[j - 1][0]]["kind"]) != (a, b):  # the y axis is named once per kind of plane
            ax.set_ylabel(f"along {lb.vec(b, 2)}", labelpad=0 if j == 0 else 1)
        lines = [lb.in_plane(v["in_plane"], k) for k, v in pl["phases"].items()]
        if len(pl["phases"]) == 2:
            lines.append(lb.r(pl["corr_absc_absproj"], of=lb.R_ABSC_PROJ))
        for i, s in enumerate(lines):
            pn.text(fig, W, H, cols.centre(j), y - text_gap - i * line, s, ha="center", va="top")
    style.save(fig, path, W, H)


def nulls(st, ops, cols, path, letter, heading, n_shift, H=50.0, top=29.5, h=12.0, step=20.5, W=style.TEXTWIDTH_MM):
    """per phase, |cos| and p against the circular-shift null; +c on the top row, -c below; untested phases say why"""
    fig = style.figure(W, H)
    _head(fig, W, H, cols, len(ops), letter, heading)
    floor = 1 / (n_shift + 1)
    for r, tag in enumerate(("+", "-")):
        y = top - r * step
        labelled = False
        for j, (key, m) in enumerate(ops):
            e = st[key]
            t = e["tests"].get(tag)
            if t is None:
                frac = e["frac"][tag]
                note = lb.not_tested(frac=frac) if frac > 0.5 else lb.not_tested(n=e["n"][tag])
                pn.text(fig, W, H, cols.centre(j), y + h / 2, f"{lb.phase(m, tag)}\n{note}", ha="center", va="center")
                continue
            ax = pn.axes_mm(fig, W, H, cols.x(j), y, cols.size, h)
            pn.null_histogram(ax, t["null"], t["obs"], f"{lb.cos(t['obs'])}\n{lb.p_label(t['p'], floor)}")
            ax.set_title(lb.phase(m, tag), fontsize=style.BASE_PT, pad=2)
            if not labelled:
                ax.set_ylabel("null count", labelpad=1)
                labelled = True
            if r == 1:
                ax.set_xlabel(lb.COS_PRED_EMP, labelpad=1)
    style.save(fig, path, W, H)
