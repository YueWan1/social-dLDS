"""Check the drawing rules on the written pieces (out/figures/<figure>/*.pdf, previews excluded), from the pdf text itself:

  letters   the panel letters: single lowercase letters in bold at panels.LETTER_PT, the only bold text
  bold      any other bold text, except mathematical symbols (bold italic vectors and operators, bold upright M, 1, F)
  colour    any text that is not black
  size      the smallest text size (style.save already refuses text below style.MIN_PT outside sub/superscripts)
  page      the printed size of the piece in mm

Usage: PYTHONPATH=$PWD python3 plots/audit_figures.py [S1 S2 ...]
"""

import sys

import fitz

from dlds_release.data import paths
from dlds_release.plotting import panels as pn

MM = 25.4 / 72
MATH_BOLD_UPRIGHT = set("M1F")


def audit(pdf):
    page = fitz.open(pdf)[0]
    letters, bold, colour, sizes = [], [], [], []
    for b in page.get_text("dict")["blocks"]:
        for line in b.get("lines", []):
            for s in line["spans"]:
                t = s["text"].strip()
                if not t:
                    continue
                sizes.append(s["size"])
                is_bold = "Bold" in s["font"]
                if is_bold and len(t) == 1 and t.islower() and abs(s["size"] - pn.LETTER_PT) < 0.05:
                    letters.append(t)
                elif is_bold and not ("Oblique" in s["font"] or set(t) <= MATH_BOLD_UPRIGHT):
                    bold.append(t)
                if s["color"] != 0:
                    colour.append((t, f"#{s['color']:06x}"))
    r = page.rect
    return dict(page=(round(r.width * MM, 1), round(r.height * MM, 1)), letters=letters, bold=bold, colour=colour,
                min_size=round(min(sizes), 2) if sizes else None)


def main():
    figs = sys.argv[1:] or sorted(p.name for p in paths.out_dir("figures").iterdir() if p.is_dir())
    bad = 0
    for f in figs:
        for pdf in sorted(paths.out_dir("figures", f).glob("*.pdf")):
            if "preview" in pdf.name:
                continue
            a = audit(pdf)
            flags = []
            if a["bold"]:
                flags.append(f"bold text {a['bold']}")
            if a["colour"]:
                flags.append(f"coloured text {a['colour'][:4]}")
            bad += bool(flags)
            print(f"{f}/{pdf.name:<14} {a['page'][0]:>6} x {a['page'][1]:<5} mm  letters {''.join(a['letters']) or '-':<4} min size "
                  f"{a['min_size']}  {'; '.join(flags) or 'ok'}")
    print("all pieces follow the rules" if not bad else f"{bad} piece(s) to fix")


if __name__ == "__main__":
    main()
