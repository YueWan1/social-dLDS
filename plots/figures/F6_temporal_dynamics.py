"""Fig 6 (Temporal dynamics and co-activation of operators), the data panels as pieces at their printed size:

  F6a.pdf         64 x 27 mm     a: c_9 - mean and |c_4| (right axis) around the onset and offset of the mount bouts, mean and s.e.m.
  F6b_top.pdf     66.7 x 27 mm   b top: one mount bout, c_9 and the pose along u_9 (right axis), with r
  F6b_bottom.pdf  66.7 x 26 mm   b bottom: the c_9 pulses on the near frames, trough to trough with the peak at the middle: the pose
                                 along u_9 (red); the neck (orange) and tail base (purple) along the body axis from the pulse start
  F6c_top.pdf     64 x 26 mm     c top: as a, for c_15 around the attack bouts
  F6c_bottom.pdf  64 x 29 mm     c bottom: the f_15+ events in attack bouts, aligned at the c_15 peak (dashed): the resident's chase
                                 speed (blue) and the intruder's flee speed (orange) along the line joining the body centres; dotted,
                                 where the speeds cross (the closest approach)
  F6e.pdf         130.7 x 47 mm  e: investigation bouts by the intruder's side: c_2 and c_6 minus their means and |c_4|; below, the share
                                 of the bouts' frames per syllable in 0.1 s bins, stacked by the syllable's mean angular velocity
                                 (green right turn, purple left turn, grey outside the 28 syllables), with the colour key
  F6f.pdf         130.7 x 38 mm  f: greedy-minimum decoding ladders (operators added one at a time, weakest first, each labelled
                                 beside its point; all eight orange) and the keypoint-MoSeq syllables (enriched, all 28; grey); x axis
                                 = number of units; error bars bootstrap s.d. over sessions

d (video frames) and the two photos of e are drawn by plots/figures/F6_video_frames.py (needs the CalMS21 videos); the preview places
them when present.  Reads out/statistics/F6/{bouts,pulses_events,syllables,decoding}.json (e and f are skipped when the last two,
which need the keypoint-MoSeq results, are missing).  Writes out/figures/F6/.
"""

import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

from dlds_release import paths
from dlds_release.plotting import labels as lb, panels as pn, skeleton as sk, style

COL = dict(c9="#2c8c3c", c15="#d62728", a4=style.OPERATOR_COLOUR[4], c2="#8c6bb1", c6="#1b9e77", fold="#d62728", neck="#f39c12",
           tail="#7d3c98", chase=sk.RESIDENT, flee=sk.INTRUDER, ops="#16365c", all8="#c55a11", syl="#6f6f6f", other="#b5b8bc")
GREY = "#4a4f55"
ZERO = dict(color="#9298a0", lw=0.5, ls=":", zorder=1)


def tidy(ax):
    pn.despine(ax)
    ax.tick_params(length=2, pad=1.5)


def time_ticks(ax, ticks, event, outer=True):
    """labelled ticks at the ends and at the event; unlabelled minor ticks at the whole seconds between"""
    ax.set_xticks(ticks)
    ax.set_xticklabels([event if t == 0 else lb.seconds(t) for t in ticks])
    ax.set_xticks([t for t in range(int(ticks[0]), int(ticks[-1]) + 1) if t not in ticks], minor=True)
    ax.tick_params(which="minor", length=1.2)
    if outer:
        tl = ax.get_xticklabels()
        tl[0].set_ha("left")
        tl[-1].set_ha("right")


def band(ax, x, c, colour, lw=1.1, alpha=0.22):
    m, s = np.asarray(c["mean"]), np.asarray(c["sem"])
    ax.fill_between(x, m - s, m + s, color=colour, alpha=alpha, lw=0, zorder=3)
    ax.plot(x, m, color=colour, lw=lw, zorder=4)


def onset_offset(st, beh, m, letter, path, W=64.0, H=27.0):
    """c_m - mean (left) and |c_4| (right axis) around onset and offset (panels a and c top)"""
    b = st["behaviours"][beh]
    fig = style.figure(W, H)
    x = np.arange(-st["margin"], st["margin"]) / st["fps"]
    ax_w, y0, h = 21.5, 4.5, H - 11.0
    xs = (10.5, 34.0)
    pn.letter(fig, W, H, 0.5, H - 0.3, letter)
    pn.heading(fig, W, H, (xs[0] + xs[1] + ax_w) / 2, H - 0.4, f"{b['n']} {beh} bouts")
    lo = min(min(np.subtract(b[k]["c"]["mean"], b[k]["c"]["sem"])) for k in ("on", "off"))
    hi = max(max(np.add(b[k]["c"]["mean"], b[k]["c"]["sem"])) for k in ("on", "off"))
    ylim = (min(-0.004, lo * 1.15), hi * 1.12)
    top4 = max(max(np.add(b[k]["a4"]["mean"], b[k]["a4"]["sem"])) for k in ("on", "off")) * 1.08
    for j, (key, event) in enumerate((("on", "onset"), ("off", "offset"))):
        ax = pn.axes_mm(fig, W, H, xs[j], y0, ax_w, h)
        ax.axhline(0, **ZERO)
        ax.axvline(0, color=GREY, lw=0.6, zorder=2)
        band(ax, x, b[key]["c"], COL[f"c{m}"])
        ax.set_xlim(x[0], x[-1] + 1 / st["fps"])
        ax.set_ylim(*ylim)
        time_ticks(ax, [-2, 0, 2], event)
        tidy(ax)
        rx = ax.twinx()
        band(rx, x, b[key]["a4"], COL["a4"], alpha=0.18)
        rx.set_ylim(-top4 * abs(ylim[0]) / ylim[1], top4)
        pn.despine(rx, ("top", "left") if j == 1 else ("top", "left", "right"))
        rx.tick_params(length=2, pad=1.5, right=j == 1, labelright=j == 1)
        if j == 0:
            ax.set_ylabel(lb.coef_dev(m), labelpad=1)
        else:
            ax.tick_params(labelleft=False)
            rx.set_ylabel(lb.coef_abs(4), rotation=270, labelpad=8)
    fig.legend([Line2D([], [], color=COL[f"c{m}"], lw=1.1), Line2D([], [], color=COL["a4"], lw=1.1)], [lb.coef(m), lb.coef_abs(4)],
               loc="center", bbox_to_anchor=((xs[0] + xs[1] + ax_w) / 2 / W, (y0 + h + 2.6) / H), ncol=2, frameon=False, handlelength=1.4,
               columnspacing=1.0, handletextpad=0.4, borderaxespad=0)
    style.save(fig, path, W, H)


def piece_b_top(pe, path, W=66.7, H=27.0):
    e = pe["example"]
    fig = style.figure(W, H)
    pn.letter(fig, W, H, 0.5, H - 0.3, "b")
    t = np.arange(len(e["c9"])) / pe["fps"]
    ax = pn.axes_mm(fig, W, H, 9.0, 6.0, 47.0, H - 12.5)
    pn.heading(fig, W, H, 9.0 + 47.0 / 2, H - 0.4, f"one mount bout, {lb.r(e['r'], of=lb.coef(9)[1:-1] + r',\,{\rm pose}')}")
    ax.plot(t, e["c9"], color=COL["c9"], lw=0.8, zorder=4)
    ax.axhline(0, **ZERO)
    ax.set_xlim(0, t[-1])
    ax.set_ylim(-0.005, max(e["c9"]) * 1.1)
    ax.set_ylabel(lb.coef(9), labelpad=1)
    ax.set_xlabel("time in the bout (s)", labelpad=1)
    tidy(ax)
    rx = ax.twinx()
    rx.plot(t, e["fold"], color=GREY, lw=0.7, alpha=0.9, zorder=3)
    rx.set_ylabel(f"pose along {lb.vec('u', 9)}", rotation=270, labelpad=8)
    pn.despine(rx, ("top",))
    rx.tick_params(length=2, pad=1.5)
    fig.legend([Line2D([], [], color=COL["c9"], lw=1.0), Line2D([], [], color=GREY, lw=1.0)], [lb.coef(9), f"pose along {lb.vec('u', 9)}"],
               loc="center", bbox_to_anchor=(32.5 / W, (H - 4.6) / H), ncol=2, frameon=False, handlelength=1.4, columnspacing=1.0,
               handletextpad=0.4, borderaxespad=0)
    style.save(fig, path, W, H)


def phase_ticks(ax, peak):
    """one pulse from trough to trough; only the peak is labelled"""
    ax.set_xlim(0, 1)
    ax.set_xticks([0, peak, 1])
    ax.set_xticklabels(["", "peak", ""])
    ax.set_xlabel("trough to trough", labelpad=1)


def piece_b_bottom(pe, path, W=66.7, H=26.0):
    q = pe["pulses"]
    ph = np.asarray(q["phase"])
    fig = style.figure(W, H)
    pn.heading(fig, W, H, W / 2 + 2.0, H - 0.4, f"{q['n']} {lb.coef(9)} pulses on the near frames")
    ax = pn.axes_mm(fig, W, H, 9.0, 6.5, 22.0, H - 11.0)
    band(ax, ph, q["fold"], COL["fold"], alpha=0.3)
    ax.axvline(q["peak_phase"], color="#777777", lw=0.6, ls=(0, (3, 2)), zorder=0)
    ax.set_ylabel(f"pose along {lb.vec('u', 9)}", labelpad=1)
    phase_ticks(ax, q["peak_phase"])
    tidy(ax)
    bx = pn.axes_mm(fig, W, H, 43.0, 6.5, 22.0, H - 11.0)
    for k in ("neck", "tail"):
        band(bx, ph, q[k], COL[k], alpha=0.3)
    bx.axhline(0, **ZERO)
    bx.axvline(q["peak_phase"], color="#777777", lw=0.6, ls=(0, (3, 2)), zorder=0)
    bx.set_ylabel("shift (px)", labelpad=1)
    lo = min(np.subtract(q["neck"]["mean"], q["neck"]["sem"]))
    hi = max(np.add(q["tail"]["mean"], q["tail"]["sem"]))
    bx.set_ylim(lo - 1.0, hi + 0.8 * (hi - lo))  # room for the legend above the curves
    phase_ticks(bx, q["peak_phase"])
    tidy(bx)
    bx.legend([Line2D([], [], color=COL["neck"], lw=1.1), Line2D([], [], color=COL["tail"], lw=1.1)], ["neck", "tail base"],
              loc="upper left", frameon=False, handlelength=1.2, handletextpad=0.4, borderaxespad=0.1, labelspacing=0.2)
    style.save(fig, path, W, H)


def piece_c_bottom(pe, path, W=64.0, H=29.0):
    ev = pe["events"]
    lag = np.asarray(ev["lag"])
    fig = style.figure(W, H)
    ax = pn.axes_mm(fig, W, H, 10.5, 7.5, 45.0, H - 12.0)
    pn.heading(fig, W, H, 10.5 + 45.0 / 2, H - 0.4, f"{ev['n']} {lb.phase(15, '+')} events in attack bouts")
    for k in ("chase", "flee"):
        band(ax, lag, ev[k], COL[k], alpha=0.25)
    ax.axvline(0, color="#777777", lw=0.6, ls=(0, (3, 2)), zorder=0)
    ax.axvline(ev["cross_s"], color=GREY, lw=0.6, ls=":", zorder=0)
    ax.set_xlim(lag[0], lag[-1])
    ax.set_ylim(0, 560)
    ax.set_yticks([0, 200, 400])
    ax.set_xticks([-0.5, 0, 0.5])
    ax.set_xticklabels([lb.seconds(-0.5), "peak", lb.seconds(0.5)])
    ax.get_xticklabels()[0].set_ha("left")
    ax.get_xticklabels()[-1].set_ha("right")
    ax.set_ylabel("speed (px/s)", labelpad=1)
    ax.set_xlabel(f"time from the {lb.coef(15)} peak", labelpad=1)
    tidy(ax)
    ax.legend([Line2D([], [], color=COL["chase"], lw=1.1), Line2D([], [], color=COL["flee"], lw=1.1)],
              ["resident (chasing)", "intruder (fleeing)"], loc="upper left", frameon=False,
              handlelength=1.2, handletextpad=0.4, borderaxespad=0.1, labelspacing=0.2)
    style.save(fig, path, W, H)


def piece_e(st, sy, path, W=style.TEXTWIDTH_MM, H=47.0):
    """st: bouts.json (the traces); sy: syllables.json (the syllable bars)"""
    b = st["behaviours"]["investigation"]
    fig = style.figure(W, H)
    x = np.arange(-st["half_e"], st["half_e"]) / st["fps"]
    stack = sy["stack"]
    omega = np.array([sy["omega"][str(s)] for s in stack])
    vmax = float(np.abs(omega).max())
    left_side = sy["sides"]["left"]["omega_weighted"] > sy["sides"]["right"]["omega_weighted"]
    cmap = plt.get_cmap("PRGn_r" if left_side else "PRGn")  # purple = turning to the left
    norm = Normalize(-vmax, vmax)
    order = [i for i in range(len(stack)) if omega[i] < 0] + [len(stack)] + [i for i in range(len(stack)) if omega[i] >= 0]
    colours = [cmap(norm(omega[i])) if i < len(stack) else COL["other"] for i in order]
    pn.letter(fig, W, H, 0.5, H - 0.3, "e")
    w, gap = 20.5, 1.5
    groups = {"left": 13.0, "right": 80.0}
    y_top, h_top, y_bar, h_bar = 23.5, 15.0, 12.0, 10.5
    top_lim = (-0.065, 0.085)
    a4_top = 0.0
    for side in groups:
        for key in ("on", "off"):
            c = b["sides"][side][key]["a4"]
            a4_top = max(a4_top, max(np.add(c["mean"], c["sem"])))
    a4_top = np.ceil(a4_top * 1.08 * 20) / 20
    for side, x0 in groups.items():
        e = b["sides"][side]
        pn.heading(fig, W, H, x0 + w + gap / 2, H - 0.4, f"intruder on the {side}, {e['n']} bouts")
        for j, (key, event) in enumerate((("on", "onset"), ("off", "offset"))):
            xa = x0 + j * (w + gap)
            ax = pn.axes_mm(fig, W, H, xa, y_top, w, h_top)
            ax.axhline(0, **ZERO)
            ax.axvline(0, color=GREY, lw=0.6, zorder=2)
            band(ax, x, e[key]["c2"], COL["c2"])
            band(ax, x, e[key]["c6"], COL["c6"])
            ax.set_xlim(x[0], x[-1] + 1 / st["fps"])
            ax.set_ylim(*top_lim)
            ax.set_yticks([-0.05, 0, 0.05])
            ax.set_xticks([-1, 0, 1])
            ax.tick_params(labelbottom=False)
            tidy(ax)
            rx = ax.twinx()
            band(rx, x, e[key]["a4"], COL["a4"], alpha=0.18)
            rx.set_ylim(-a4_top * abs(top_lim[0]) / top_lim[1], a4_top)
            rx.set_yticks([t for t in (0, 0.1, 0.2, 0.3) if t <= a4_top])
            last = side == "right" and j == 1
            pn.despine(rx, ("top", "left") if last else ("top", "left", "right"))
            rx.tick_params(length=2, pad=1.5, right=last, labelright=last)
            if last:
                rx.set_ylabel(lb.coef_abs(4), rotation=270, labelpad=8)
            if side == "left" and j == 0:
                ax.set_ylabel(r"$c_i - \bar{c}_i$", labelpad=1)
            else:
                ax.tick_params(labelleft=False)
            bx = pn.axes_mm(fig, W, H, xa, y_bar, w, h_bar)
            bars = np.asarray(sy["sides"][side][key])[:, order] * 100
            nb = bars.shape[0]
            xc = (np.arange(nb) * 3 + 1.5) / st["fps"] - st["half_e"] / st["fps"]
            cum = np.zeros(nb)
            for k in range(bars.shape[1]):
                bx.bar(xc, bars[:, k], bottom=cum, width=3 / st["fps"] * 0.9, color=colours[k], lw=0.1, edgecolor="white", zorder=3)
                cum += bars[:, k]
            bx.axvline(0, color=GREY, lw=0.6, zorder=5)
            bx.set_xlim(x[0], x[-1] + 1 / st["fps"])
            bx.set_ylim(0, 100)
            bx.set_yticks([0, 50, 100])
            time_ticks(bx, [-1, 0, 1], event)
            tidy(bx)
            if side == "left" and j == 0:
                bx.set_ylabel("% frames", labelpad=1)
            else:
                bx.tick_params(labelleft=False)
    fig.legend([Line2D([], [], color=COL[k], lw=1.1) for k in ("c2", "c6", "a4")], [lb.coef(2), lb.coef(6), lb.coef_abs(4)],
               loc="center", bbox_to_anchor=((groups["left"] + w + gap / 2) / W, (y_top + h_top + 2.7) / H), ncol=3, frameon=False, handlelength=1.4,
               columnspacing=1.0, handletextpad=0.4, borderaxespad=0)
    # colour key: the syllables' mean angular velocity
    y_key = 4.6
    pn.text(fig, W, H, 13.0, y_key + 0.9, r"syllable $\bar{\omega}$ (deg/s):")
    pn.text(fig, W, H, 49.0, y_key + 0.9, "right turn", ha="right")
    kx = pn.axes_mm(fig, W, H, 50.0, y_key, 40.0, 1.8)
    kx.imshow(np.linspace(-vmax, vmax, 256)[None, :], cmap=cmap, norm=norm, aspect="auto", extent=(-vmax, vmax, 0, 1))
    kx.set_yticks([])
    ticks = [t for t in (-50, 0, 50) if abs(t) <= vmax]
    kx.set_xticks(ticks)
    kx.set_xticklabels([lb.seconds(t, unit=False) if t else "0" for t in ticks])
    kx.tick_params(length=1.5, pad=1)
    for sp in kx.spines.values():
        sp.set_linewidth(0.4)
    pn.text(fig, W, H, 91.0, y_key + 0.9, "left turn")
    ox = pn.axes_mm(fig, W, H, 105.0, y_key, 3.0, 1.8)
    ox.set_facecolor(COL["other"])
    ox.set_xticks([])
    ox.set_yticks([])
    for sp in ox.spines.values():
        sp.set_visible(False)
    pn.text(fig, W, H, 109.0, y_key + 0.9, "other syllables")
    style.save(fig, path, W, H)


def ladder_labels(ax, x, y, sd, ops, steep=0.05):
    """the operator added at each rung beside its point ('f_10', '+f_15', ...).  On a steep climb the label goes where the line is not:
    below-right or above-left when the line rises on both sides (opposite to the right neighbour's label), above-left when it rises
    only into the point, below when it rises only out of it; the last label sits right of its point; along the flat part labels
    alternate, opposite to their right neighbour."""
    n = len(y)
    rise = np.diff(y)
    side = [None] * n
    side[-1] = "right"
    for i in range(n - 2, -1, -1):
        up_in = i > 0 and rise[i - 1] > steep
        up_out = rise[i] > steep
        if up_in and up_out:  # both free corners work: take the one opposite to the right neighbour's
            side[i] = "above-left" if side[i + 1] in ("below", "below-right") else "below-right"
        elif up_in:
            side[i] = "above-left"
        elif up_out:
            side[i] = "below"
        else:
            side[i] = "below" if side[i + 1] in ("above", "above-left", "right") else "above"
    place = {"above": (0.0, 1.6, "center", "bottom"), "below": (0.0, -1.6, "center", "top"),
             "above-left": (-1.5, 1.6, "right", "bottom"), "below-right": (1.5, -1.6, "left", "top"), "right": (3.5, 0.0, "left", "center")}
    for i, (xx, yy, ee, op) in enumerate(zip(x, y, sd, ops)):
        dx, dy, ha, va = place[side[i]]
        anchor = yy + ee if dy > 0 else yy - ee if dy < 0 else yy
        ax.annotate(lb.op(op) if i == 0 else "+" + lb.op(op), (xx, anchor), textcoords="offset points", xytext=(dx, dy), ha=ha, va=va,
                    fontsize=style.MIN_PT)


def piece_f(dc, path, W=style.TEXTWIDTH_MM, H=38.0):
    fig = style.figure(W, H)
    pn.letter(fig, W, H, 0.5, H - 0.3, "f")
    order = ("attack", "mount", "investigation")
    w, y0, h = 34.5, 7.5, H - 15.0
    for j, name in enumerate(order):
        r = dc["behaviours"][name]
        x0 = 10.0 + j * 41.0
        ax = pn.axes_mm(fig, W, H, x0, y0, w, h)
        pn.heading(fig, W, H, x0 + w / 2, y0 + h + 3.4, f"{name} ({r['n_sessions']} sessions)")
        rungs = r["rungs"]
        xr = np.arange(1, len(rungs) + 1)
        ya = np.array([g["auc"] for g in rungs])
        ye = np.array([g["sd"] for g in rungs])
        ax.axhline(0.5, **ZERO)
        ax.plot(xr, ya, "-", color=COL["ops"], lw=0.9, alpha=0.6, zorder=2)
        ax.errorbar(xr[:-1], ya[:-1], yerr=ye[:-1], fmt="o", color=COL["ops"], ms=2.6, capsize=1.2, elinewidth=0.6, mec="white",
                    mew=0.3, zorder=4)
        ax.errorbar(xr[-1:], ya[-1:], yerr=ye[-1:], fmt="D", color=COL["all8"], ms=3.4, capsize=1.2, elinewidth=0.6, mec="white",
                    mew=0.3, zorder=5)
        ladder_labels(ax, xr, ya, ye, [g["op"] for g in rungs])
        refs = [r["references"]["enriched"], r["references"]["substantive"]]
        xm = np.array([len(rungs) + 1.4, len(rungs) + 2.4])
        ax.plot(xm, [q["auc"] for q in refs], "--", color=COL["syl"], lw=0.8, zorder=2)
        ax.errorbar(xm, [q["auc"] for q in refs], yerr=[q["sd"] for q in refs], fmt="s", color=COL["syl"], ms=2.4, capsize=1.2,
                    elinewidth=0.6, mec="white", mew=0.3, zorder=4)
        ax.set_xticks(list(xr) + list(xm))
        ax.set_xticklabels([str(k) for k in xr] + [str(q["n"]) for q in refs])
        ax.tick_params(axis="x", pad=1)
        ax.set_xlim(0.4, xm[-1] + 0.6)
        span = xm[-1] + 0.2
        pn.text(fig, W, H, x0 + w * (xr.mean() - 0.4) / span, y0 - 4.4, "operators", ha="center", va="center")
        pn.text(fig, W, H, x0 + w * (xm.mean() - 0.4) / span, y0 - 4.4, "syllables", ha="center", va="center")
        ax.set_ylim(0.35, 0.95)
        ax.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
        tidy(ax)
        if j == 0:
            ax.set_ylabel("AUC", labelpad=1)
        else:
            ax.tick_params(labelleft=False)
    fig.legend([Line2D([], [], color=COL["ops"], marker="o", ms=2.6, lw=0.9), Line2D([], [], color=COL["all8"], marker="D", ms=3.4, lw=0),
                Line2D([], [], color=COL["syl"], marker="s", ms=2.4, lw=0.8, ls="--")],
               ["operators, added one at a time", "all eight operators", "keypoint-MoSeq syllables"], loc="center right",
               bbox_to_anchor=(1.0, (H - 1.6) / H), ncol=3, frameon=False, handlelength=1.6, columnspacing=1.2, handletextpad=0.4,
               borderaxespad=0)
    style.save(fig, path, W, H)


def main():
    sd = paths.out_dir("statistics", "F6")
    st = json.loads((sd / "bouts.json").read_text())
    pe = json.loads((sd / "pulses_events.json").read_text())
    out = paths.out_dir("figures", "F6")
    onset_offset(st, "mount", 9, "a", out / "F6a.pdf")
    piece_b_top(pe, out / "F6b_top.pdf")
    piece_b_bottom(pe, out / "F6b_bottom.pdf")
    onset_offset(st, "attack", 15, "c", out / "F6c_top.pdf", H=26.0)
    piece_c_bottom(pe, out / "F6c_bottom.pdf")
    # e and f need the keypoint-MoSeq statistics (F6_syllables.py, F6_decoding.py), which need its results.h5
    if (sd / "syllables.json").exists():
        piece_e(st, json.loads((sd / "syllables.json").read_text()), out / "F6e.pdf")
    else:
        print("skip e: out/statistics/F6/syllables.json missing (plots/statistics/F6_syllables.py needs the keypoint-MoSeq results)")
    if (sd / "decoding.json").exists():
        piece_f(json.loads((sd / "decoding.json").read_text()), out / "F6f.pdf")
    else:
        print("skip f: out/statistics/F6/decoding.json missing (plots/statistics/F6_decoding.py needs the keypoint-MoSeq results)")
    right = 64.0
    rows = [(27, [(out / "F6a.pdf", 0), (out / "F6b_top.pdf", right)]),
            (26, [(out / "F6c_top.pdf", 0), (out / "F6b_bottom.pdf", right)]),
            (29, [(out / "F6c_bottom.pdf", 0)] + ([(out / "F6d.pdf", right)] if (out / "F6d.pdf").exists() else [])),
            (47, [(out / "F6e.pdf", 0)] + ([(out / "F6e_photos.pdf", 57.0)] if (out / "F6e_photos.pdf").exists() else [])),
            (38, [(out / "F6f.pdf", 0)])]
    pn.preview(out / "F6_preview.pdf", rows, gap_mm=1.5)


if __name__ == "__main__":
    main()
