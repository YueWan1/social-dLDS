"""Resident skeletons as drawn in the dyadic figures (Fig 4e, Fig 5c-f, Supp. Figs S2, S4, S6).

The 14 SELF numbers are (forward, left) pairs of nose, left ear, right ear, neck, left hip, right hip, tail base in the resident's
egocentric frame (+x forward, +y = left).  On the page the resident faces up and its left side is drawn on the left.
Colours: resident blue, measured deviation d_emp red, prediction d_pred green, mean pose grey dashed; arrows are drawn x1.25
(stated in the captions).
"""

from __future__ import annotations

import numpy as np

from ..data.features import SELF_PARTS as PARTS
from ..methods.geometry import points_to_page, to_page  # noqa: F401  (page coordinates, re-exported for the figure scripts)

BONES = (("neck", "nose"), ("neck", "l_ear"), ("neck", "r_ear"), ("neck", "l_hip"), ("neck", "r_hip"), ("l_hip", "tail"), ("r_hip", "tail"))
RESIDENT, EMPIRICAL, PREDICTED, MEAN_POSE = "#3b6ea8", "#d62728", "#1b9e77", "#9a9a9a"
INTRUDER, INTRUDER_DOT = "#e67e22", "#f2b98a"  # the other animal (Fig 5e/f, Supp. Fig. S6), its centre on each frame
ARROW_GAIN = 1.25


def draw_pose(ax, pose_xy, colour=RESIDENT, lw=1.1, dashed=False, dots=True, zorder=1):
    for a, b in BONES:
        i, j = PARTS.index(a), PARTS.index(b)
        ax.plot(pose_xy[[i, j], 0], pose_xy[[i, j], 1], color=colour, lw=lw, solid_capstyle="round",
                ls=(0, (3, 2)) if dashed else "-", zorder=zorder)
    if dots:
        ax.scatter(*pose_xy[1:].T, s=5, color=colour, edgecolors="white", linewidths=0.3, zorder=zorder + 4)
        ax.scatter(*pose_xy[0], s=11, color=colour, edgecolors="white", linewidths=0.4, zorder=zorder + 4)


def draw_arrows(ax, pose_xy, field_xy, colour, lw=1.0, gain=ARROW_GAIN, min_len=2.5):
    """one arrow per keypoint; arrows shorter than min_len (page units, px) are drawn as a ring"""
    for (x0, y0), (dx, dy) in zip(pose_xy, np.asarray(field_xy) * gain):
        if np.hypot(dx, dy) < min_len:
            ax.scatter(x0, y0, s=12, facecolors="none", edgecolors=colour, linewidths=0.6, zorder=8)
            continue
        ax.annotate("", xy=(x0 + dx, y0 + dy), xytext=(x0, y0), zorder=8,
                    arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.18", color=colour, lw=lw, shrinkA=0, shrinkB=0,
                                    mutation_scale=5))
