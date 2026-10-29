"""Colours, the smallest font size and the panel writer shared by every figure script.

MIN_PT (6.5 pt) is the smallest text on a printed figure; the release scripts (plots/figures/) draw with matplotlib's defaults
and write one pdf per panel with save_panel.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MIN_PT = 6.5

# family colours, for data marks in every dyadic figure (text is always black)
FAMILY_COLOUR = {"substrate": "#0077BB", "geometry": "#009988", "social": "#D55E00", "unused": "#d4d6d9"}
# the geometry operators drawn side by side: f_4 orange, f_11 purple, f_10 brown
OPERATOR_COLOUR = {4: "#c06a2b", 11: "#7d3c98", 10: "#8a4b12"}


def save_panel(fig, path: Path) -> Path:
    """Write one release panel as a pdf (matplotlib's own layout, the bounding box of what is drawn) and close it."""
    path = Path(path).with_suffix(".pdf")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {path}")
    return path


def family_colour(m: int) -> str:
    """the family colour of f_m (dyadic) for data marks (bars, boxes, frames); f_7 / f_8 in a lighter shade of their partner's
    family, unused operators grey.  Text is always black."""
    from ..data.dyadic import FAMILY
    return {7: "#9dd3c9", 8: "#f2b48f"}.get(m) or FAMILY_COLOUR[FAMILY.get(m, "unused")]
