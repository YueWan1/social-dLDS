"""What the figures write, and how, in one place, so that a quantity reads the same in every figure (user 2026-10-27).

Rules
  1. Every number carries its symbol, or words that say what it is: '|cos| = 0.97', 'd_emp+: 98% in plane', never a bare '0.97'
     or '14°, 98%'.  A column header counts as the label of the numbers below it (Supp. Fig. S1b).
  2. Notation as in the manuscript: operators bold italic (f_m, the manuscript's \\bm{f}_m), a phase as a superscript sign (f_m^+,
     f_m^-), vectors bold italic (d_pred, d_emp^+, u_1, v_1); a minus is a true minus sign.
  3. Formats: |cos|, r, lambda and sigma with two decimals; z with one; angles in whole degrees; fold enrichment with one decimal
     and 'x'; a share as a whole percent
     followed by what it is a share of; p as p_label (three decimals, '<' at the resolution floor of the test).
  4. The words for a quantity are fixed here ('in plane', 'of output on u_1', 'not tested'); figure scripts do not write their own.
  5. Text is black; colour is for data (panels.py).
"""

from __future__ import annotations

import numpy as np

MINUS = "−"


def _sign(s) -> str:
    return "+" if s in ("+", 1, 1.0) or (not isinstance(s, str) and s > 0) else "-"


# ---- symbols -------------------------------------------------------------------------------------------------------------------
def op(m) -> str:
    """operator f_m"""
    return f"$\\mathbfit{{f}}_{{{m}}}$"


def phase(m, sign) -> str:
    """phase f_m^+ / f_m^- (sign '+', '-', or a number)"""
    return f"$\\mathbfit{{f}}_{{{m}}}^{{{_sign(sign)}}}$"


D_PRED = r"$\mathbfit{d}_{\rm pred}$"
COS_PRED_EMP = r"$|\cos(\mathbfit{d}_{\rm pred}, \mathbfit{d}_{\rm emp})|$"


def d_emp(sign) -> str:
    """measured deviation of the + / - phase"""
    return f"$\\mathbfit{{d}}_{{\\rm emp}}^{{{_sign(sign)}}}$"


def vec(name, k) -> str:
    """u_k or v_k"""
    return f"$\\mathbfit{{{name}}}_{{{k}}}$"


def vec_part(name, k, part) -> str:
    """a part of a vector: v_{4,s}, v_{4,d}"""
    return f"$\\mathbfit{{{name}}}_{{{k},{part}}}$"


def vec_prime(k, sign=None) -> str:
    """the DIRC-row axis u'_k, optionally with a sign: '+u'_9'"""
    s = "" if sign is None else ("+" if _sign(sign) == "+" else MINUS)
    return f"{s}$\\mathbfit{{u}}'_{{{k}}}$"


def delta(deg) -> str:
    """the bearing error of a DIRC-row prediction: 'Δ = 5°'"""
    return f"$\\Delta$ = {deg:.0f}°"


def coef(m) -> str:
    """the coefficient c_m"""
    return f"$c_{{{m}}}$"


def coef_dev(m) -> str:
    """c_m minus its mean over the analysed frames"""
    return f"$c_{{{m}}} - \\bar{{c}}_{{{m}}}$"


def coef_abs(m) -> str:
    return f"$|c_{{{m}}}|$"


def seconds(t, unit=True) -> str:
    """a time tick: '−2 s', '+1', with a true minus"""
    v = f"{t:+g}".replace("-", MINUS)
    return f"{v} s" if unit else v


MEAN_POSE = r"$\bar{\mathbfit{x}}^{\rm SELF}$"

# usage (Fig 1c, d): what a usage bar is a share of, and what the ranking ranks
USAGE_OF_FRAMES = "% of frames"
USAGE_OF_MASS = r"% of $|c|$ mass"


def ranked(what) -> str:
    """the axis of a usage ranking: 'syllables, ranked by usage'"""
    return f"{what}, ranked by usage"


def at_least(k, n, threshold) -> str:
    """how many of a ranking reach a threshold (a fraction): '21 of 72 ≥ 0.5%'"""
    return f"{k} of {n} ≥ {100 * threshold:g}%"


# ---- numbers -------------------------------------------------------------------------------------------------------------------
def p_text(p, floor=None) -> str:
    """p as printed: three decimals, '<' at the resolution floor of the test (1/1001 -> '<.001'), mantissa x 10^k below 0.001"""
    if floor is not None and p <= floor * (1 + 1e-9):
        digits = int(round(-np.log10(floor)))
        return "<." + "0" * (digits - 1) + "1"
    if p >= 1e-3:
        return f"{p:.3f}".replace("0.", ".", 1)
    m, e = f"{p:.1e}".split("e")
    return f"{m}$\\times10^{{{int(e)}}}$"


def p_label(p, floor=None) -> str:
    """'p = .009' / 'p < .001'"""
    t = p_text(p, floor)
    return f"$p$ < {t[1:]}" if t.startswith("<") else f"$p$ = {t}"


def cos(v) -> str:
    return f"$|\\cos|$ = {v:.2f}"


R_ABSC_PROJ = r"|c|,\,|{\rm proj}|"  # r between |c| and |projection of the pose deviation on d_pred| (readout.plane)


def r(v, of=None, kind="") -> str:
    """'r = 0.88', 'r(|c|, |proj|) = 0.88', 'median r = 0.97' (kind 'median' / 'pooled')"""
    head = "$r$" if of is None else f"$r({of})$"
    return f"{kind + ' ' if kind else ''}{head} = {v:.2f}"


def R(v, of=None) -> str:
    """mean resultant length of a set of angles: 'R = 0.90', 'bearing R = 0.90'"""
    return f"{of + ' ' if of else ''}$R$ = {v:.2f}"


def z(v) -> str:
    """effect size against a null, (obs - null mean) / null s.d."""
    return f"$z$ = {v:.1f}"


def angle_to(a, deg) -> str:
    """'v_4,d: 2°', when the panel title names what the angle is measured against"""
    return f"{a}: {deg:.0f}°"


def fold(v) -> str:
    return f"{v:.1f}$\\times$"


def share(v, of) -> str:
    """'98% in plane', '5% of attack frames'"""
    return f"{v:.0%} {of}"


def in_plane(v, sign) -> str:
    """share of a measured deviation inside the plotted plane: 'd_emp+: 98% in plane'"""
    return f"{d_emp(sign)}: {share(v, 'in plane')}"


def output_on(v, name="u", k=1, sep="\n") -> str:
    """share of a block's output on its active frames along its leading left singular vector u_k (operators.output_share)"""
    return share(v, f"of output{sep}on {vec(name, k)}")


def eigenvalue(k, v) -> str:
    return f"$\\lambda_{{{k}}}$ = ${v:+.2f}$"


def singular_value(k, v) -> str:
    return f"$\\sigma_{{{k}}}$ = {v:.2f}"


def not_tested(n=None, frac=None) -> str:
    """why a phase has no test: it covers almost every frame (its mean pose is the mean pose), or it has too few frames"""
    if frac is not None:
        return f"on {frac:.0%} of frames,\nnot tested"
    return f"{n:,} frames,\nnot tested" if n else "no frames"
