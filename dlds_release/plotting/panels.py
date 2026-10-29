"""Drawing primitives shared by the figure scripts.  Every word and number format comes from labels.py.  All text is black;
colour is kept for data (operator matrices: RdBu_r; skeletons: see skeleton.py).  Building blocks:

  operator_matrix                one operator (or a block of one) on a symmetric RdBu_r scale with thin block edges
  prediction_cells / prediction_box    prediction cells in px (mean pose, measured deviation, SELF-row prediction) and one common box
  draw_prediction                one prediction cell: mean pose dashed grey, the animal's pose, prediction (green), measurement (red);
                                 the animal drawn as a skeleton.Body (the resident by default)
  prediction_key                 the legend handles of a prediction cell
  despine                        remove the top and right frame lines of a plot
  two_animal_cell                the two animals in the resident's frame: dots, intruder shape(s), mean shape, resident, deviation
  histogram / null_histogram     values on a fixed range with one marked value and a label; a null with the observed value
  eigenvalues / singular_values  the spectrum of the block a prediction uses (eigenvalues in the complex plane / singular values as bars), the
                                 values the reading uses in green
  eigenplane_cloud               an operator's active frames in its leading plane with d_pred and the measured deviations
"""

from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D

from . import labels as lb, skeleton as sk, style

BLACK = "black"
BLOCK_EDGES = {27: (13.5, 24.5), 25: (13.5,), 14: (), 11: (), 2: ()}  # SELF | DIST | DIRC boundaries by matrix side


def despine(ax, sides=("top", "right")):
    """remove these frame lines of a plot (by default the top and the right one)"""
    for side in sides:
        ax.spines[side].set_visible(False)


def operator_matrix(ax, M, vmax=None, row_labels=False, lw=0.3):
    """an operator or one of its blocks; block edges drawn from the matrix shape (27 x 27, 11 x 25, ...)"""
    M = np.asarray(M)
    vmax = float(np.abs(M).max()) if vmax is None else vmax
    im = ax.imshow(M, cmap="RdBu_r", vmin=-vmax, vmax=vmax, interpolation="nearest", aspect="equal")
    for b in BLOCK_EDGES.get(M.shape[0], ()):
        ax.axhline(b, color=BLACK, lw=lw)
    for b in BLOCK_EDGES.get(M.shape[1], ()):
        ax.axvline(b, color=BLACK, lw=lw)
    ax.set_xticks([])
    ax.set_yticks([])
    if row_labels and M.shape[0] == 27:
        ax.set_yticks([6.5, 19, 26])
        ax.set_yticklabels(["SELF", "DIST", "DIRC"])
        ax.tick_params(length=0, pad=1.0)
    for sp in ax.spines.values():
        sp.set_linewidth(0.4)
        sp.set_color(BLACK)
    return im


def prediction_cells(cells, K, xbar):
    """cells: dicts with normalised 'pose', 'd_emp', 'u_row' (14); adds page coordinates in px ('_pose', '_emp', '_pred'); the
    prediction is drawn along K * u_row at the length of the measured deviation.  Returns the mean pose in page coordinates."""
    for c in cells:
        emp = K * np.asarray(c["d_emp"])
        pred = K * np.asarray(c["u_row"])
        c["_pose"] = sk.to_page(K * np.asarray(c["pose"]))
        c["_emp"] = sk.to_page(emp)
        c["_pred"] = sk.to_page(pred / np.linalg.norm(pred) * np.linalg.norm(emp))
    return sk.to_page(K * np.asarray(xbar))


def prediction_box(cells, mean_xy, pad=6.0):
    """one (half width, y bottom, y top) box in px that holds every cell, so all cells share one scale"""
    pts = np.concatenate([np.concatenate([c["_pose"], mean_xy] + [c["_pose"] + sk.ARROW_GAIN * c[k] for k in ("_emp", "_pred")
                                                                   if c[k] is not None]) for c in cells])
    return float(np.abs(pts[:, 0]).max()) + pad, float(pts[:, 1].min()) - pad, float(pts[:, 1].max()) + pad


def draw_prediction(ax, c, mean_xy, box, body=sk.RESIDENT_BODY):
    """one prediction cell; a cell whose '_emp' is None (a phase without a measured deviation) shows the prediction alone"""
    hx, y_bot, y_top = box
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlim(-hx, hx)
    ax.set_ylim(y_bot, y_top)
    ax.set_axis_off()
    sk.draw_pose(ax, mean_xy, colour=sk.MEAN_POSE, lw=0.5, dashed=True, dots=False, zorder=0, body=body)
    sk.draw_pose(ax, c["_pose"], body=body)
    sk.draw_arrows(ax, c["_pose"], c["_pred"], sk.PREDICTED, lw=1.0)
    if c["_emp"] is not None:
        sk.draw_arrows(ax, c["_pose"], c["_emp"], sk.EMPIRICAL, lw=0.75)


def prediction_key():
    """legend handles of a prediction cell (draw_prediction)"""
    return [Line2D([], [], color=sk.RESIDENT, marker="o", ms=3, label="mean pose of the phase"),
            Line2D([], [], color=sk.MEAN_POSE, ls=(0, (3, 2)), label=lb.KEY_MEAN_POSE),
            Line2D([], [], color=sk.PREDICTED, label=f"{lb.KEY_PREDICTION} (arrows $\\times${sk.ARROW_GAIN:g})"),
            Line2D([], [], color=sk.EMPIRICAL, label=f"{lb.KEY_MEASURED} (arrows $\\times${sk.ARROW_GAIN:g})"),
            Line2D([], [], color="black", ls="", marker="o", mfc="none", label=f"ring: a keypoint moved less than {sk.RING_PX:g} px")]


def two_animal_cell(ax, resident, intruders, lim, dots=None, deviation=None, mean_shape=None):
    """two animals in the resident's frame (page px): the other animal's centre on each frame as light dots,
    the intruders' mean shapes [(shape, colour, dashed), ...], the mean shape over all frames (grey, dashed), the resident (blue) and its
    deviation from the mean shape as red arrows (x skeleton.ARROW_GAIN).  lim = (xmin, xmax, ymin, ymax) shared by the cells of a figure"""
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlim(lim[0], lim[1])
    ax.set_ylim(lim[2], lim[3])
    ax.set_axis_off()
    if dots is not None:
        ax.scatter(dots[:, 0], dots[:, 1], s=0.8, color=sk.INTRUDER_DOT, alpha=0.35, linewidths=0, rasterized=True, zorder=0)
    for shape, colour, dashed in intruders:
        sk.draw_pose(ax, shape, colour=colour, lw=1.0, dashed=dashed, dots=not dashed, zorder=2)
    if mean_shape is not None:
        sk.draw_pose(ax, mean_shape, colour=sk.MEAN_POSE, lw=0.5, dashed=True, dots=False, zorder=1)
    sk.draw_pose(ax, resident, colour=sk.RESIDENT, lw=1.0, zorder=3)
    if deviation is not None:
        sk.draw_arrows(ax, resident, deviation, sk.EMPIRICAL, lw=0.75)


def histogram(ax, values, line, text=None, xlim=(0.0, 1.02), n_bins=40, xticks=(0, 0.5, 1), line_colour=sk.EMPIRICAL,
              colour="#c4c7cc"):
    """grey histogram of values on a fixed range with one marked value (a vertical line) and `text` (built with labels.py) in black
    at the top left; bars and line keep to the lower half so the text never sits on them; no y tick labels"""
    counts, _, _ = ax.hist(values, bins=np.linspace(*xlim, n_bins + 1), color=colour, edgecolor="white", linewidth=0.3)
    top = 2.0 if text else 1.08
    ax.set_ylim(0, top * counts.max())
    ax.axvline(line, ymax=1 / top, color=line_colour, lw=1.2)
    if text:
        ax.text(0.03, 0.97, text, transform=ax.transAxes, ha="left", va="top", fontsize=style.MIN_PT, color=BLACK)
    ax.set_xlim(*xlim)
    ax.set_xticks(list(xticks))
    ax.set_xticklabels([f"{t:g}" for t in xticks])
    ax.set_yticks([])
    despine(ax)


def null_histogram(ax, null, obs, text, **kw):
    """a circular-shift (or permutation) null with the observed value in red (the axis is labelled 'null count' once per row)"""
    histogram(ax, null, obs, text, **kw)


def eigenvalues(ax, values, used, lim=1.15):
    """eigenvalues of a square block in the complex plane with the unit circle (every |lambda| <= 1 since |f|_2 = 1); the ones the
    prediction uses (the first `used`, by |lambda|) in green, the rest grey"""
    values = np.asarray(values)
    t = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(t), np.sin(t), color="#9a9a9a", lw=0.5, ls=(0, (3, 2)), zorder=0)
    ax.axhline(0, color="#bbbbbb", lw=0.4, zorder=0)
    ax.axvline(0, color="#bbbbbb", lw=0.4, zorder=0)
    ax.scatter(values[used:, 0], values[used:, 1], s=6, color="#8a8a8a", linewidths=0, zorder=2)
    ax.scatter(values[:used, 0], values[:used, 1], s=14, color=sk.PREDICTED, edgecolors=BLACK, linewidths=0.4, zorder=3)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xticks([-1, 0, 1])
    ax.set_yticks([-1, 0, 1])
    despine(ax)


def singular_values(ax, s, used=1):
    """singular values of a rectangular block as bars; the ones the reading uses (the first `used`) in green, the rest grey"""
    s = np.asarray(s)
    i = np.arange(1, s.size + 1)
    ax.bar(i, s, width=0.75, color=[sk.PREDICTED if k < used else "#b9bcc1" for k in range(s.size)], edgecolor="none")
    ax.set_xlim(0.3, s.size + 0.7)
    ax.set_ylim(0, 1.0)
    ax.set_xticks([1, 5, 10] + ([s.size] if s.size > 11 else []))
    ax.set_yticks([0, 0.5, 1])
    ax.set_yticklabels(["0", "0.5", "1"])
    despine(ax)


PHASE_COLOUR = {"+": "#a01818", "-": "#0d3d63"}  # measured deviation of the positive / negative phase (dots: coolwarm by c)
AXIS_GREY = "#8a8a8a"  # leading directions v_1, v_2


def eigenplane_cloud(ax, points, c, d_pred, axes_vectors=(), phases=None, lim=None, dot=2.2, labels=True):
    """Active frames of one operator in its leading plane: dots coloured by the coefficient (blue negative, red positive), the
    leading directions (grey, v_1, v_2), the prediction d_pred (green, unit length) and the unit measured deviation of each phase
    (dark red +, navy -).  points: (n, 2) projected pose deviations; phases: {'+': (x, y), '-': (x, y)}.  labels=False leaves the
    arrows unlabelled for small panels, which then carry one arrow_key."""
    points, c = np.asarray(points), np.asarray(c)
    vmax = max(float(np.abs(c).max()), 1e-6)
    ax.scatter(points[:, 0], points[:, 1], c=c, cmap="coolwarm", vmin=-vmax, vmax=vmax, s=dot, alpha=0.3, linewidths=0, rasterized=True)
    arrow = lambda xy, col, lw, ms: ax.annotate("", xy=xy, xytext=(0, 0), zorder=6,
                                                arrowprops=dict(arrowstyle="-|>", color=col, lw=lw, mutation_scale=ms, shrinkA=0, shrinkB=0))
    for k, v in enumerate(axes_vectors):
        arrow(v, AXIS_GREY, 0.6, 5)
        if labels:
            ax.annotate(lb.vec("v", k + 1), xy=v, xytext=(1.5, 1.5), textcoords="offset points", fontsize=style.MIN_PT, color=BLACK)
    arrow(d_pred, sk.PREDICTED, 1.2, 7)
    if labels:
        ax.annotate(lb.D_PRED, xy=d_pred, xytext=(2, 2), textcoords="offset points", fontsize=style.MIN_PT, color=BLACK)
    for tag, v in (phases or {}).items():
        arrow(v, PHASE_COLOUR[tag], 1.1, 7)
        if labels:
            ax.annotate(lb.d_emp(tag), xy=v, xytext=(2, -7), textcoords="offset points", fontsize=style.MIN_PT, color=BLACK)
    ax.axhline(0, color="#bbbbbb", lw=0.4, zorder=0)
    ax.axvline(0, color="#bbbbbb", lw=0.4, zorder=0)
    if lim is None:
        lim = 1.1 * max([float(np.percentile(np.hypot(points[:, 0], points[:, 1]), 95)), 1.0])
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    despine(ax)
