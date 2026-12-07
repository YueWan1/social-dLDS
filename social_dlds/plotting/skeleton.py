"""Skeletons as drawn in the figures: a pose is the (forward, left) pairs of the 7 SELF keypoints, drawn facing up with its
left on the left."""

from __future__ import annotations

from collections import namedtuple

import numpy as np

from ..data import calms21, open_field
from ..methods.angles import to_page  # noqa: F401  (page coordinates, re-exported for the figure scripts)

Body = namedtuple("Body", "bones nose")  # bones as pairs of keypoint indices; the nose is drawn larger


def _body(parts, bones):
    return Body(tuple((parts.index(a), parts.index(b)) for a, b in bones), parts.index("nose"))


RESIDENT_BODY = _body(calms21.PARTS, (("neck", "nose"), ("neck", "l_ear"), ("neck", "r_ear"), ("neck", "l_hip"), ("neck", "r_hip"),
                                   ("l_hip", "tail"), ("r_hip", "tail")))
SINGLE_BODY = _body(open_field.PARTS, (("spine4", "spine3"), ("spine3", "spine2"), ("spine2", "spine1"), ("spine1", "head"),
                                   ("head", "nose"), ("head", "r_ear"), ("head", "l_ear")))
BODIES = {"dyadic": RESIDENT_BODY, "single": SINGLE_BODY}  # the focal animal of each dataset
RESIDENT, EMPIRICAL, PREDICTED, MEAN_POSE = "#3b6ea8", "#d62728", "#1b9e77", "#9a9a9a"
INTRUDER, INTRUDER_DOT = "#e67e22", "#f2b98a"  # the other animal, its centre on each frame
ARROW_GAIN = 1.25
RING_PX = 2.0  # a keypoint displacement shorter than this (px) is drawn as a ring in the arrow's colour instead of an arrow
RING = dict(s=12, facecolors="none", linewidths=0.6)  # the ring's marker


def draw_pose(ax, pose_xy, colour=RESIDENT, lw=1.1, dashed=False, dots=True, zorder=1, body=RESIDENT_BODY):
    for i, j in body.bones:
        ax.plot(pose_xy[[i, j], 0], pose_xy[[i, j], 1], color=colour, lw=lw, solid_capstyle="round",
                ls=(0, (3, 2)) if dashed else "-", zorder=zorder)
    if dots:
        ax.scatter(*np.delete(pose_xy, body.nose, 0).T, s=5, color=colour, edgecolors="white", linewidths=0.3, zorder=zorder + 4)
        ax.scatter(*pose_xy[body.nose], s=11, color=colour, edgecolors="white", linewidths=0.4, zorder=zorder + 4)


def draw_arrows(ax, pose_xy, field_xy, colour, lw=1.0, gain=ARROW_GAIN, ring_px=RING_PX):
    """one arrow per keypoint, drawn x gain; a displacement shorter than ring_px (px) is drawn as a ring at the keypoint"""
    for (x0, y0), (dx, dy) in zip(pose_xy, np.asarray(field_xy) * gain):
        if np.hypot(dx, dy) < ring_px * gain:
            ax.scatter(x0, y0, edgecolors=colour, zorder=8, **RING)
            continue
        ax.annotate("", xy=(x0 + dx, y0 + dy), xytext=(x0, y0), zorder=8,
                    arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.18", color=colour, lw=lw, shrinkA=0, shrinkB=0,
                                    mutation_scale=5))
