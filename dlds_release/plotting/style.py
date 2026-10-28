"""Figure style for the manuscript panels.

Every panel is drawn at the size it is printed and placed at 100 % in the Illustrator composite, so a font size set here is
the size on the page.  The composites are set at the text width of the journal template (sn-jnl, sn-basic: 372 TeX pt =
130.7 mm); the text height is 194.2 mm.  Every text item must be at least MIN_PT (6.5 pt, which keeps a margin above the
6 pt floor); ``save`` refuses to write a piece that breaks this or that is not at its requested size.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.text import Text  # noqa: E402

TEXTWIDTH_MM = 130.7
MIN_PT = 6.5
BASE_PT = 7.0
MM = 1 / 25.4

# family colours of Fig 4d, for data marks in every dyadic figure (text is always black)
FAMILY_COLOUR = {"substrate": "#0077BB", "geometry": "#009988", "social": "#D55E00", "unused": "#d4d6d9"}
# the geometry operators drawn side by side (Fig 5b, Supp. Fig. S5): f_4 orange, f_11 purple, f_10 brown
OPERATOR_COLOUR = {4: "#c06a2b", 11: "#7d3c98", 10: "#8a4b12"}
# the left edge of a plot with a y axis in Figs 5 and 6 (one figure until 2026-10-27), so their left plots line up
LEFT_MM = 10.0


def use() -> None:
    plt.rcParams.update({
        "font.size": BASE_PT, "axes.titlesize": BASE_PT, "axes.labelsize": BASE_PT,
        "xtick.labelsize": MIN_PT, "ytick.labelsize": MIN_PT, "legend.fontsize": MIN_PT,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "lines.linewidth": 1.0,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600,
    })


def figure(width_mm: float, height_mm: float):
    use()
    return plt.figure(figsize=(width_mm * MM, height_mm * MM))


def small_text(fig) -> list[str]:
    """Visible, non-empty text items below MIN_PT (tick labels, legends and colour bars included)."""
    fig.canvas.draw()
    return [f"{t.get_text()[:24]!r} {t.get_fontsize():.2f} pt" for t in fig.findobj(Text)
            if t.get_visible() and t.get_text().strip() and t.get_fontsize() < MIN_PT - 1e-9]


def save(fig, path: Path, width_mm: float, height_mm: float) -> Path:
    """Write ``fig`` as a pdf at exactly width_mm x height_mm, or raise if any text is below MIN_PT."""
    bad = small_text(fig)
    if bad:
        raise ValueError(f"{path.name}: {len(bad)} text item(s) below {MIN_PT} pt: " + "; ".join(bad[:10]))
    w, h = fig.get_size_inches() / MM
    if abs(w - width_mm) > 0.05 or abs(h - height_mm) > 0.05:
        raise ValueError(f"{path.name}: figure is {w:.1f} x {h:.1f} mm, expected {width_mm} x {height_mm} mm")
    path = Path(path).with_suffix(".pdf")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)  # no bbox_inches='tight': the page size is the printed size
    plt.close(fig)
    print(f"saved {path}  ({width_mm:g} x {height_mm:g} mm)")
    return path


def family_colour(m: int) -> str:
    """Fig 4d family colour of f_m (dyadic) for data marks (bars, boxes, frames); f_7 / f_8 in a lighter shade of their partner's
    family, unused operators grey.  Text is always black."""
    from ..data.dyadic import FAMILY
    return {7: "#9dd3c9", 8: "#f2b48f"}.get(m) or FAMILY_COLOUR[FAMILY.get(m, "unused")]
