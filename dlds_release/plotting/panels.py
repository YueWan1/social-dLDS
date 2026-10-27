"""Drawing primitives shared by every figure.

Axes are placed in mm on a piece of fixed printed size (style.figure / style.save).  Every word and number format comes from
labels.py.  All text is black; colour is kept for data
(operator matrices: RdBu_r; skeletons: see skeleton.py).  Building blocks:

  axes_mm / letter / heading / text   placement in mm; the bold panel letter alone; regular-weight plot titles; black text
  operator_matrix                one operator (or a block of one) on a symmetric RdBu_r scale with thin block edges
  readout_cells / readout_box    pose read-outs in px (mean pose, measured deviation, SELF-row prediction) and one common box
  draw_readout                   one read-out cell: mean pose dashed grey, resident pose, prediction (green), measurement (red)
  histogram / null_histogram     values on a fixed range with one marked value and a label; a null with the observed value
  distance_lines                 unit vectors' weights on the eleven distances, one line each, against the uniform vector
  density / outline_block        a 2-D histogram of frames with a least-squares line; a box around one block of a matrix
  eigenvalues / singular_values  the spectrum of a read-out block (eigenvalues in the complex plane / singular values as bars), the
                                 values the reading uses in green
  eigenplane_cloud               an operator's active frames in its leading plane with d_pred and the measured deviations
"""

from __future__ import annotations

import numpy as np

from . import labels as lb, skeleton as sk, style

LETTER_PT = 8.0
BLACK = "black"
BLOCK_EDGES = {27: (13.5, 24.5), 25: (13.5,), 14: (), 11: (), 2: ()}  # SELF | DIST | DIRC boundaries by matrix side


def axes_mm(fig, W, H, x, y, w, h, **kw):
    """axes at (x, y) mm from the bottom left of a W x H mm piece"""
    return fig.add_axes([x / W, y / H, w / W, h / H], **kw)


def letter(fig, W, H, x, y, s):
    """the panel letter, lowercase, top-left anchored at (x, y) mm: the only bold text in a figure"""
    fig.text(x / W, y / H, s, fontsize=LETTER_PT, fontweight="bold", color=BLACK, ha="left", va="top")


def heading(fig, W, H, x, y, s, ha="center", va="top"):
    """a plot or group title in the keypoint-MoSeq style: what the plot shows (not a claim), lowercase start, regular weight,
    centred over the plot(s) it names"""
    fig.text(x / W, y / H, s, fontsize=style.BASE_PT, color=BLACK, ha=ha, va=va)


def text(fig, W, H, x, y, s, size=None, **kw):
    kw = {"color": BLACK, "ha": "left", "va": "center", **kw}
    fig.text(x / W, y / H, s, fontsize=size or style.MIN_PT, **kw)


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


def readout_cells(cells, K, xbar):
    """cells: dicts with normalised 'pose', 'd_emp', 'u_row' (14); adds page coordinates in px ('_pose', '_emp', '_pred'); the
    prediction is drawn along K * u_row at the length of the measured deviation.  Returns the mean pose in page coordinates."""
    for c in cells:
        emp = K * np.asarray(c["d_emp"])
        pred = K * np.asarray(c["u_row"])
        c["_pose"] = sk.to_page(K * np.asarray(c["pose"]))
        c["_emp"] = sk.to_page(emp)
        c["_pred"] = sk.to_page(pred / np.linalg.norm(pred) * np.linalg.norm(emp))
    return sk.to_page(K * np.asarray(xbar))


def readout_box(cells, mean_xy, pad=6.0):
    """one (half width, y bottom, y top) box in px that holds every cell, so all cells share one scale"""
    pts = np.concatenate([np.concatenate([c["_pose"], c["_pose"] + sk.ARROW_GAIN * c["_emp"], c["_pose"] + sk.ARROW_GAIN * c["_pred"],
                                          mean_xy]) for c in cells])
    return float(np.abs(pts[:, 0]).max()) + pad, float(pts[:, 1].min()) - pad, float(pts[:, 1].max()) + pad


def draw_readout(ax, c, mean_xy, box):
    hx, y_bot, y_top = box
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlim(-hx, hx)
    ax.set_ylim(y_bot, y_top)
    ax.set_axis_off()
    sk.draw_pose(ax, mean_xy, colour=sk.MEAN_POSE, lw=0.5, dashed=True, dots=False, zorder=0)
    sk.draw_pose(ax, c["_pose"])
    sk.draw_arrows(ax, c["_pose"], c["_pred"], sk.PREDICTED, lw=1.0)
    sk.draw_arrows(ax, c["_pose"], c["_emp"], sk.EMPIRICAL, lw=0.75)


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
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def null_histogram(ax, null, obs, text, **kw):
    """a circular-shift (or permutation) null with the observed value in red (the axis is labelled 'null count' once per row)"""
    histogram(ax, null, obs, text, **kw)


def distance_lines(ax, profiles, names, order, uniform=True):
    """weights of unit vectors on the eleven distances, one line each, in the fixed display order (dyadic.DIST_ORDER), against the
    uniform vector 1 / sqrt(11) (black dashed).  profiles: [(weights, colour, label, dashed), ...]"""
    x = np.arange(11)
    for w, colour, label, dashed in profiles:
        ax.plot(x, np.asarray(w)[list(order)], color=colour, lw=1.0, ls=(0, (3, 1.5)) if dashed else "-", marker="o", ms=2.2,
                mfc="white" if dashed else colour, mec=colour, mew=0.7, label=label)
    if uniform:
        ax.axhline(1 / np.sqrt(11), color=BLACK, lw=0.6, ls=(0, (2, 2)), zorder=0)
    ax.set_xlim(-0.5, 10.5)
    ax.set_xticks(x)
    ax.set_xticklabels([names[i] for i in order], rotation=90)
    ax.tick_params(axis="x", length=0, pad=1.2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def density(ax, H, xedges, yedges, line=None, line_colour=BLACK):
    """a 2-D histogram of frames (grey, log counts) with an optional least-squares line (slope, intercept)"""
    from matplotlib.colors import LogNorm
    H = np.asarray(H, float)
    ax.pcolormesh(xedges, yedges, np.where(H > 0, H, np.nan), cmap="Greys", norm=LogNorm(vmin=1, vmax=H.max()), rasterized=True)
    if line is not None:
        x = np.array([xedges[0], xedges[-1]])
        ax.plot(x, line[0] * x + line[1], color=line_colour, lw=1.0)
    ax.set_xlim(xedges[0], xedges[-1])
    ax.set_ylim(yedges[0], yedges[-1])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def outline_block(ax, rows, cols, colour, lw=1.0):
    """a box around matrix block [rows, cols] (slices) drawn by operator_matrix"""
    from matplotlib.patches import Rectangle
    ax.add_patch(Rectangle((cols.start - 0.5, rows.start - 0.5), cols.stop - cols.start, rows.stop - rows.start, fill=False,
                           edgecolor=colour, lw=lw, zorder=5))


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
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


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
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def preview(out_pdf, rows, gap_mm=3.0, width_mm=style.TEXTWIDTH_MM):
    """Assemble pieces into one page at the printed size, as a guide for the Illustrator composite.
    rows: [(height_mm, [(piece.pdf, x_mm), ...]), ...] from top to bottom."""
    import fitz
    mm = 72 / 25.4
    height = sum(h for h, _ in rows) + gap_mm * (len(rows) - 1)
    doc = fitz.open()
    page = doc.new_page(width=width_mm * mm, height=height * mm)
    y = 0.0
    for h, pieces in rows:
        for path, x in pieces:
            src = fitz.open(path)
            r = src[0].rect
            page.show_pdf_page(fitz.Rect(x * mm, y * mm, x * mm + r.width, y * mm + r.height), src, 0)
        y += h + gap_mm
    doc.save(out_pdf)
    print(f"preview {out_pdf}  ({width_mm:g} x {height:g} mm)")


PHASE_COLOUR = {"+": "#a01818", "-": "#0d3d63"}  # measured deviation of the positive / negative phase (dots: coolwarm by c)
AXIS_GREY = "#8a8a8a"  # leading directions v_1, v_2


def arrow_key(fig, W, H, x, y, items, length=3.5, gap=2.5):
    """one row of short arrows with black labels, left-anchored at (x, y) mm: items [(colour, label), ...]; returns the end x"""
    from matplotlib.patches import FancyArrowPatch
    r = fig.canvas.get_renderer()
    for colour, label in items:
        fig.add_artist(FancyArrowPatch((x / W, y / H), ((x + length) / W, y / H), transform=fig.transFigure, arrowstyle="-|>",
                                       mutation_scale=5, color=colour, lw=1.0, shrinkA=0, shrinkB=0))
        t = fig.text((x + length + 0.8) / W, y / H, label, fontsize=style.MIN_PT, color=BLACK, ha="left", va="center")
        x += length + 0.8 + t.get_window_extent(r).width / fig.dpi * 25.4 + gap
    return x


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
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
