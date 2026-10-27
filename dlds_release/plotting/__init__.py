"""Everything that draws: kept apart from the analysis modules, so that statistics never depend on plotting.

  style            printed size (130.7 mm text width), type sizes (>= 6.5 pt), colours (families, operators), save with checks
  labels           what the figures write, and how (one function per printed item)
  panels           drawing primitives placed in mm (letters, headings, matrices, histograms, read-outs, eigenplane clouds, ...)
  skeleton         the resident's (and intruder's) skeleton and arrow fields
  readout_pieces   the pieces shared by the pose read-out figures (Supp. Figs S3, S4)
  lds_topchain, empirical_wireframe, kpms_clip_video_frames
                   Figs 1-3 diagrams and keypoint-MoSeq video clip frames (August release, used by figures/fig01-03 until those
                   figures are redrawn)
  load_font        a portable font for the PIL-drawn clip frames (kpms_clip_video_frames)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

from PIL import ImageFont


def load_font(
    size: int,
    *,
    preferred: Iterable[str | Path] = (),
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a portable sans-serif font, with an explicit environment override.

    ``SOCIAL_DLDS_FONT`` is useful when exact typography matters.  Otherwise
    Pillow's bundled DejaVu Sans is preferred before common Linux font paths.
    """
    candidates: list[str | Path] = []
    if configured := os.environ.get("SOCIAL_DLDS_FONT"):
        candidates.append(configured)
    candidates.extend(preferred)
    candidates.extend(
        [
            "DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/croscore/Arimo-Bold.ttf",
        ]
    )

    for candidate in candidates:
        try:
            return ImageFont.truetype(str(candidate), size)
        except OSError:
            continue

    # A bitmap fallback keeps the script runnable on minimal systems. Exact
    # publication typography should instead set SOCIAL_DLDS_FONT.
    return ImageFont.load_default()
