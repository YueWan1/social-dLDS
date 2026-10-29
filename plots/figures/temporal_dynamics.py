"""The operators in time: the bouts, the c_9 pulses and the f_15+ events of out/analyses/timecourse.json (analyses/timecourse.py) and
the decoding ladders of out/analyses/decoding.json (analyses/decoding.py).  One file per panel, in out/figures/temporal_dynamics/:

  gate_around_mount.pdf       c_9 and |c_4| (right axis) around the onset and the offset of the mount bouts, mean and s.e.m.; n bouts
  mount_bout_example.pdf      one mount bout: c_9 and the pose along u_9 (right axis), with their r
  c9_pulses.pdf               the c_9 pulses on the near frames, trough to trough with the peak in the middle: the pose along u_9 (red);
                              the neck (orange) and the tail base (purple) along the body axis from the pulse start; n pulses
  gate_around_attack.pdf      as gate_around_mount.pdf, for c_15 around the attack bouts
  chase_flee_around_f15.pdf   the f_15+ events in attack bouts, aligned at the c_15 peak (dashed): the resident's chase speed (blue)
                              and the intruder's flee speed (orange) along the line joining the body centres; dotted, and written,
                              the time at which the two speeds cross (the closest approach); n events
  investigation_by_side.pdf   the investigation bouts by the intruder's side: c_2, c_6 and |c_4| (right axis) around onset and
                              offset, dashed the means of c_2 and c_6 over the present transitions; below, when
                              timecourse_syllables.json is present, the share of the bouts' frames per syllable in 0.1 s bins, stacked by the
                              syllable's mean angular velocity (green right turn, purple left turn, grey outside the 28 syllables)
  decoding_ladders.pdf        the greedy-minimum decoding ladders of attack, mount and investigation (operators added one at a time,
                              weakest first, each named beside its point; all eight orange) and, when keypoint-MoSeq's
                              decoding_syllables.json is present, the syllable references (enriched, all 28; grey); error bars,
                              bootstrap s.d. over sessions; the AUC of all eight operators and of the syllables written on the plot

The syllable parts read out/statistics/kpms/timecourse_syllables.json and decoding_syllables.json (kpms/analyses, 'bash reproduce.sh
kpms') and are left out when those files are missing.  The video frames of the figure are drawn by video_frames.py.

The draw_* functions draw the data of a panel on an axes and are shared with the print layout of the paper's figure (kept by the
authors, not in the release); everything else here is the plain layout of this release.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from dlds_release.data import paths
from dlds_release.plotting import labels as lb, skeleton as sk, style

COL = dict(c9="#2c8c3c", c15="#d62728", a4=style.OPERATOR_COLOUR[4], c2="#8c6bb1", c6="#1b9e77", fold="#d62728", neck="#f39c12",
           tail="#7d3c98", chase=sk.RESIDENT, flee=sk.INTRUDER, ops="#16365c", all8="#c55a11", syl="#6f6f6f", other="#b5b8bc")
GREY = "#4a4f55"
ZERO = dict(color="#9298a0", lw=0.5, ls=":", zorder=1)
PEAK = dict(color="#777777", lw=0.6, ls=(0, (3, 2)), zorder=0)  # the aligning moment (pulse or event peak), dashed
MEAN = dict(color="#9298a0", lw=0.5, ls=(0, (3, 1.5)), zorder=1)  # a coefficient's mean over the present transitions (e), dashed
EVENTS = (("on", "onset"), ("off", "offset"))


# ---- the data of each panel ----------------------------------------------------------------------------------------------------
def band(ax, x, c, colour, lw=1.1, alpha=0.22):
    """a mean (line) and its s.e.m. (band)"""
    m, s = np.asarray(c["mean"]), np.asarray(c["sem"])
    ax.fill_between(x, m - s, m + s, color=colour, alpha=alpha, lw=0, zorder=3)
    ax.plot(x, m, color=colour, lw=lw, zorder=4)


def line_handles(keys, lw=1.1):
    """legend entries for the lines of these COL keys"""
    return [Line2D([], [], color=COL[k], lw=lw) for k in keys]


def draw_around_event(ax, x, cell, m):
    """c_m around the onset or offset of the bouts (cell: one of 'on' / 'off'), a zero line and the event (grey)"""
    ax.axhline(0, **ZERO)
    ax.axvline(0, color=GREY, lw=0.6, zorder=2)
    band(ax, x, cell["c"], COL[f"c{m}"])


def draw_gate(rx, x, cell):
    """|c_4| of the same bouts, on the right axis"""
    band(rx, x, cell["a4"], COL["a4"], alpha=0.18)


def draw_mount_bout(ax, e, fps):
    """c_9 through the example mount bout; returns its time axis (s)"""
    t = np.arange(len(e["c9"])) / fps
    ax.plot(t, e["c9"], color=COL["c9"], lw=0.8, zorder=4)
    ax.axhline(0, **ZERO)
    return t


def draw_bout_pose(rx, t, e):
    """the pose along u_9 through the example bout, on the right axis"""
    rx.plot(t, e["fold"], color=GREY, lw=0.7, alpha=0.9, zorder=3)


def draw_pulse_pose(ax, q):
    """the pose along u_9 through the c_9 pulses (phase 0 to 1, trough to trough); dashed, the peak"""
    band(ax, np.asarray(q["phase"]), q["fold"], COL["fold"], alpha=0.3)
    ax.axvline(q["peak_phase"], **PEAK)


def draw_pulse_shifts(bx, q):
    """the neck and the tail base along the body axis from the pulse start; dashed, the peak"""
    ph = np.asarray(q["phase"])
    for k in ("neck", "tail"):
        band(bx, ph, q[k], COL[k], alpha=0.3)
    bx.axhline(0, **ZERO)
    bx.axvline(q["peak_phase"], **PEAK)


def draw_chase_flee(ax, ev):
    """the chase and flee speeds around the f_15+ events; dashed, the c_15 peak; dotted, where the speeds cross.  Returns the lags (s)"""
    lag = np.asarray(ev["lag"])
    for k in ("chase", "flee"):
        band(ax, lag, ev[k], COL[k], alpha=0.25)
    ax.axvline(0, **PEAK)
    ax.axvline(ev["cross_s"], color=GREY, lw=0.6, ls=":", zorder=0)
    return lag


def draw_investigation(ax, x, cell, mean_c):
    """c_2 and c_6 around an investigation onset or offset; dashed, their means over the present transitions"""
    ax.axhline(0, **ZERO)
    for m in (2, 6):
        ax.axhline(mean_c[str(m)], **MEAN)
    ax.axvline(0, color=GREY, lw=0.6, zorder=2)
    band(ax, x, cell["c2"], COL["c2"])
    band(ax, x, cell["c6"], COL["c6"])


def syllable_colours(sy):
    """the stacking order of the syllable bars (right turns, the other syllables, left turns) and their colours by mean angular
    velocity; purple is always the turn toward the side the intruder is on more often"""
    stack = sy["stack"]
    omega = np.array([sy["omega"][str(s)] for s in stack])
    vmax = float(np.abs(omega).max())
    left_side = sy["sides"]["left"]["omega_weighted"] > sy["sides"]["right"]["omega_weighted"]
    cmap = plt.get_cmap("PRGn_r" if left_side else "PRGn")  # purple = turning to the left
    norm = Normalize(-vmax, vmax)
    order = [i for i in range(len(stack)) if omega[i] < 0] + [len(stack)] + [i for i in range(len(stack)) if omega[i] >= 0]
    colours = [cmap(norm(omega[i])) if i < len(stack) else COL["other"] for i in order]
    return order, colours, cmap, norm, vmax


def draw_syllable_bars(bx, bars, colours, fps, half_e):
    """the share of the bouts' frames per syllable (%) in 0.1 s bins (bars: bins x syllables, in stacking order), stacked"""
    nb = bars.shape[0]
    xc = (np.arange(nb) * 3 + 1.5) / fps - half_e / fps
    cum = np.zeros(nb)
    for k in range(bars.shape[1]):
        bx.bar(xc, bars[:, k], bottom=cum, width=3 / fps * 0.9, color=colours[k], lw=0.1, edgecolor="white", zorder=3)
        cum += bars[:, k]
    bx.axvline(0, color=GREY, lw=0.6, zorder=5)


def ladder_labels(ax, x, y, sd, ops, steep=0.05, size=style.MIN_PT):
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
                    fontsize=size)


def draw_ladder(ax, r, refs, label_size=style.MIN_PT):
    """one behaviour's ladder: the AUC of each rung (all eight a diamond) with its bootstrap s.d., the operator added beside each
    point, and the syllable references (enriched, all 28) to the right.  Returns the x of the rungs and of the references"""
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
    ladder_labels(ax, xr, ya, ye, [g["op"] for g in rungs], size=label_size)
    if refs:
        xm = np.array([len(rungs) + 1.4, len(rungs) + 2.4])
        ax.plot(xm, [q["auc"] for q in refs], "--", color=COL["syl"], lw=0.8, zorder=2)
        ax.errorbar(xm, [q["auc"] for q in refs], yerr=[q["sd"] for q in refs], fmt="s", color=COL["syl"], ms=2.4, capsize=1.2,
                    elinewidth=0.6, mec="white", mew=0.3, zorder=4)
    else:
        xm = np.array([len(rungs)])
    return xr, xm


def ladder_handles(with_syllables):
    """legend entries and names of draw_ladder"""
    handles = [Line2D([], [], color=COL["ops"], marker="o", ms=2.6, lw=0.9), Line2D([], [], color=COL["all8"], marker="D", ms=3.4, lw=0)]
    names = ["operators, added one at a time", "all eight operators"]
    if with_syllables:
        handles.append(Line2D([], [], color=COL["syl"], marker="s", ms=2.4, lw=0.8, ls="--"))
        names.append("keypoint-MoSeq syllables")
    return handles, names


def optional_statistics(name):
    """a json of kpms/analyses (out/statistics/kpms/), or None when it was not written"""
    return paths.read_statistics("kpms", name) if paths.statistics_path("kpms", name).exists() else None


# ---- the release panels --------------------------------------------------------------------------------------------------------
def align_zeros(ax, rx):
    """the same fraction of the height below zero on the left and the right axis, so both zeros sit on the zero line"""
    (a0, a1), (b0, b1) = ax.get_ylim(), rx.get_ylim()
    k = max(-a0 / a1, -b0 / b1, 0.02)
    ax.set_ylim(-k * a1, a1)
    rx.set_ylim(-k * b1, b1)


def minus(s):
    return s.replace("-", lb.MINUS)


def around_bouts(b, beh, m, x, path):
    """c_m and |c_4| around the onset and offset of one behaviour's bouts"""
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True, layout="constrained")
    twins = []
    for ax, (key, event) in zip(axes, EVENTS):
        draw_around_event(ax, x, b[key], m)
        rx = ax.twinx()
        draw_gate(rx, x, b[key])
        twins.append(rx)
        ax.set_xlim(x[0], x[-1])
        ax.set_xlabel(f"time from the bout {event} (s)")
        ax.set_title(f"{beh} {event}")
    twins[1].sharey(twins[0])
    align_zeros(axes[0], twins[0])
    axes[0].set_ylabel(lb.coef(m))
    twins[0].tick_params(right=False, labelright=False)
    twins[1].set_ylabel(lb.coef_abs(4))
    fig.legend(line_handles((f"c{m}", "a4")), [lb.coef(m), f"{lb.coef_abs(4)} (right axis)"], frameon=False, loc="outside lower center",
               ncol=2)
    fig.suptitle(f"{lb.coef(m)} and {lb.coef_abs(4)} around {b['n']} {beh} bouts ({b['sessions']} sessions), mean and s.e.m.")
    style.save_panel(fig, path)


def mount_bout(e, fps, path):
    fig, ax = plt.subplots(figsize=(7, 3.2), layout="constrained")
    t = draw_mount_bout(ax, e, fps)
    rx = ax.twinx()
    draw_bout_pose(rx, t, e)
    ax.set_xlim(0, t[-1])
    ax.set_xlabel("time in the bout (s)")
    ax.set_ylabel(lb.coef(9))
    rx.set_ylabel(f"pose along {lb.vec('u', 9)}")
    ax.legend(line_handles(("c9",), lw=1.0) + [Line2D([], [], color=GREY, lw=1.0)], [lb.coef(9), f"pose along {lb.vec('u', 9)} (right axis)"],
              frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, borderaxespad=0.2)
    ax.text(1.0, 1.03, lb.r(e["r"], of=lb.coef(9)[1:-1] + r",\,{\rm pose}"), transform=ax.transAxes, ha="right", va="bottom")
    fig.suptitle(f"one mount bout (session {e['session']}, frames {e['frames'][0]} to {e['frames'][1]})")
    style.save_panel(fig, path)


def pulses(q, path):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(8, 3.2), layout="constrained")
    draw_pulse_pose(ax, q)
    draw_pulse_shifts(bx, q)
    for a in (ax, bx):
        a.set_xlim(0, 1)
        a.set_xticks([0, q["peak_phase"], 1], ["trough", "peak", "trough"])
        a.set_xlabel("phase of the pulse")
    ax.set_ylabel(f"pose along {lb.vec('u', 9)}")
    ax.set_title(f"pose along {lb.vec('u', 9)}")
    bx.set_ylabel("shift along the body axis (px)")
    bx.set_title("neck and tail base")
    bx.legend(line_handles(("neck", "tail")), ["neck", "tail base"], frameon=False, loc="upper left")
    fig.suptitle(f"{q['n']} {lb.coef(9)} pulses on the near frames ({q['sessions']} sessions), mean and s.e.m.")
    style.save_panel(fig, path)


def chase_flee(ev, path):
    fig, ax = plt.subplots(figsize=(6, 3.5), layout="constrained")
    lag = draw_chase_flee(ax, ev)
    ax.set_xlim(lag[0], lag[-1])
    ax.set_ylim(bottom=0)
    cross = minus(f"{ev['cross_s']:+.2f}")
    ax.text(ev["cross_s"] - 0.02, 0.03, f"speeds cross at {cross} s", transform=ax.get_xaxis_transform(), ha="right", va="bottom")
    ax.set_xlabel(f"time from the {lb.coef(15)} peak (s)")
    ax.set_ylabel("speed along the line between the mice (px/s)")
    ax.legend(line_handles(("chase", "flee")), ["resident (chasing)", "intruder (fleeing)"], frameon=False, loc="upper left")
    ax.set_title(f"{ev['n']} {lb.phase(15, '+')} events in attack bouts ({ev['sessions']} sessions), mean and s.e.m.")
    style.save_panel(fig, path)


def investigation(b, mean_c, sy, fps, half_e, path):
    """c_2, c_6 and |c_4| around the investigation bouts by the intruder's side; below, the syllables of their frames (sy, or None)"""
    x = np.arange(-half_e, half_e) / fps
    rows = 2 if sy is not None else 1
    fig, axes = plt.subplots(rows, 4, figsize=(13, 6 if sy is not None else 3.5), sharex=True, sharey="row", squeeze=False,
                             gridspec_kw=dict(height_ratios=[1.3, 1] if sy is not None else [1]), layout="constrained")
    if sy is not None:
        order, colours, cmap, norm, vmax = syllable_colours(sy)
    twins = []
    for g, side in enumerate(("left", "right")):
        e = b["sides"][side]
        for j, (key, event) in enumerate(EVENTS):
            ax = axes[0, 2 * g + j]
            draw_investigation(ax, x, e[key], mean_c)
            rx = ax.twinx()
            draw_gate(rx, x, e[key])
            twins.append(rx)
            ax.set_title(f"intruder on the {side}, {e['n']} bouts\n{event}")
            if sy is not None:
                draw_syllable_bars(axes[1, 2 * g + j], np.asarray(sy["sides"][side][key])[:, order] * 100, colours, fps, half_e)
            axes[-1, 2 * g + j].set_xlabel(f"time from the bout {event} (s)")
    for rx in twins[1:]:
        rx.sharey(twins[0])
    align_zeros(axes[0, 0], twins[0])
    for rx in twins[:-1]:
        rx.tick_params(right=False, labelright=False)
    twins[-1].set_ylabel(lb.coef_abs(4))
    axes[0, 0].set_xlim(x[0], x[-1] + 1 / fps)
    axes[0, 0].set_ylabel(lb.coef("i"))
    means = "/".join(f"{mean_c[str(m)]:.3f}" for m in (2, 6))
    handles = line_handles(("c2", "c6", "a4")) + [Line2D([], [], **MEAN)]
    names = [lb.coef(2), lb.coef(6), f"{lb.coef_abs(4)} (right axis)", f"mean {lb.coef(2)} / {lb.coef(6)} over the present transitions ({means})"]
    if sy is not None:
        axes[1, 0].set_ylim(0, 100)
        axes[1, 0].set_ylabel("% of the bouts' frames")
        handles.append(Patch(color=COL["other"]))
        names.append("frames outside the 28 syllables")
        fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=axes[1, :], pad=0.01, fraction=0.03, aspect=12,
                     label="syllable mean angular velocity (deg/s)\n< 0 right turn, > 0 left turn")
    fig.legend(handles, names, frameon=False, loc="outside lower center", ncol=len(handles))
    fig.suptitle(f"{lb.coef(2)}, {lb.coef(6)} and {lb.coef_abs(4)} around the investigation bouts, by the intruder's side, mean and s.e.m." + ("; below, the keypoint-MoSeq syllables of their frames" if sy is not None else ""))
    style.save_panel(fig, path)


def ladders(dc, ds, path):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True, layout="constrained")
    for ax, name in zip(axes, ("attack", "mount", "investigation")):
        r = dc[name]
        refs = [ds["behaviours"][name]["references"][k] for k in ("enriched", "substantive")] if ds is not None else []
        xr, xm = draw_ladder(ax, r, refs, label_size=8)
        ax.set_xticks(list(xr) + list(xm[:len(refs)]), [str(k) for k in xr] + [str(q["n"]) for q in refs])
        ax.set_xlim(0.4, xm[-1] + (0.6 if refs else 1.0))  # without the syllables, room for the label of the last rung
        ax.set_xlabel("operators" + (" | syllables" if refs else "") + " (number of units)")
        note = f"all eight operators: AUC {r['rungs'][-1]['auc']:.2f}"
        for q, kind in zip(refs, ("{} enriched syllables", "all {} syllables")):
            note += f"\n{kind.format(q['n'])}: AUC {q['auc']:.2f}"
        ax.text(0.97, 0.03, note, transform=ax.transAxes, ha="right", va="bottom")
        ax.set_title(f"{name} ({r['n_sessions']} sessions)")
    axes[0].set_ylim(0.35, 0.95)
    axes[0].set_ylabel("AUC (held-out sessions)")
    handles, names = ladder_handles(ds is not None)
    fig.legend(handles, names, loc="outside upper center", ncol=3, frameon=False)
    style.save_panel(fig, path)


def main():
    G = paths.read_result("timecourse")
    S, R = G["settings"], G["results"]
    out = paths.out_dir("figures", "temporal_dynamics")
    x = np.arange(-S["margin"], S["margin"]) / S["fps"]
    around_bouts(R["bouts"]["mount"], "mount", 9, x, out / "gate_around_mount.pdf")
    mount_bout(R["example"], S["fps"], out / "mount_bout_example.pdf")
    pulses(R["pulses"], out / "c9_pulses.pdf")
    around_bouts(R["bouts"]["attack"], "attack", 15, x, out / "gate_around_attack.pdf")
    chase_flee(R["events"], out / "chase_flee_around_f15.pdf")
    investigation(R["bouts"]["investigation"], R["mean_c"], optional_statistics("timecourse_syllables"), S["fps"], S["half_e"],
                  out / "investigation_by_side.pdf")
    ladders(paths.read_result("decoding")["results"], optional_statistics("decoding_syllables"), out / "decoding_ladders.pdf")


if __name__ == "__main__":
    main()
