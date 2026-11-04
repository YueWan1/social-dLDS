"""Video frames of the operators in time: f_15+ events of the attack bouts and two investigation frames, from the CalMS21 videos
(paths.RAW_ROOT/calms21/task1_videos_mp4/train; not shipped, so reproduce.sh test does not run this script) and the event list of
out/analyses/timecourse.json (analyses/timecourse.py).  One file per panel, in out/figures/video_frames/:

  attack_event_frames.pdf   two f_15+ events (temporal_dynamics.py, chase_flee_around_f15.pdf), five frames each (-0.2, -0.1 s, the
                            c_15 peak, +0.1, +0.2 s), one crop per event holding both mice over the five frames; beside each row its
                            session, frame and c_15 at the peak
  investigation_photos.pdf  two investigation frames (mouse054 frame 1226, mouse055 frame 2443)

Drawing: the video frame (grey) with the raw MARS keypoints of that frame drawn over it as vectors, resident blue and intruder orange
(skeleton.py colours), nose larger; a keypoint with MARS confidence < 0.5 as a ring.  Frame numbers are video frames (= keypoint and
annotation frames; the event list gives the produced frame t + 1 of the peak transition).  --events S:F,S:F picks the two events
(default DEFAULT_EVENTS).

The draw_* functions draw the data of a panel on an axes and are shared with the print layout of the paper's figure (kept by the
authors, not in the release); everything else here is the plain layout of this release.
"""

import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from dlds_release.data import dyadic as dy, paths
from dlds_release.plotting import labels as lb, skeleton as sk, style

DEFAULT_EVENTS = ((34, 76), (2, 18115))
PHOTOS = ((54, 1226), (55, 2443))
OFFSETS = (-6, -3, 0, 3, 6)
BONES = ((3, 0), (3, 1), (3, 2), (3, 4), (3, 5), (4, 6), (5, 6))
COLOURS = (sk.RESIDENT, sk.INTRUDER)
MARGIN_PX = 40


# ---- the frames and keypoints ----------------------------------------------------------------------------------------------------
def video(sid):
    return paths.videos() / f"mouse{sid:03d}_task1_annotator1.mp4"


def frames(sid, idx):
    cap = cv2.VideoCapture(str(video(sid)))
    out = {}
    for f in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        ok, fr = cap.read()
        if ok:
            out[f] = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
    cap.release()
    return out


def raw_keypoints(sid):
    """(T, mouse, 7, 2) MARS keypoints as tracked and (T, mouse, 7) confidences (dyadic.mars_keypoints, keypoint-major for drawing)"""
    kp, sc = dy.mars_keypoints(sid)
    return kp.transpose(0, 1, 3, 2), sc


def box(points, shape, aspect=1.0, margin=MARGIN_PX, min_h=200):
    """crop (x0, y0, w, h) around the points with a margin, at the given width / height (kept exactly, so the crop may cut the
    points when they span more than the frame allows), inside the frame"""
    lo, hi = points.min(0) - margin, points.max(0) + margin
    h = max(hi[1] - lo[1], (hi[0] - lo[0]) / aspect, min_h)
    h = min(h, shape[0], shape[1] / aspect)
    w = h * aspect
    cx, cy = (lo + hi) / 2
    x0 = int(np.clip(cx - w / 2, 0, shape[1] - w))
    y0 = int(np.clip(cy - h / 2, 0, shape[0] - h))
    return x0, y0, int(w), int(h)


def picked_events(ev):
    """the two events to draw: DEFAULT_EVENTS, or those of --events S:F,S:F, each checked against the event list"""
    pick = DEFAULT_EVENTS
    if "--events" in sys.argv:
        pick = tuple(tuple(int(v) for v in e.split(":")) for e in sys.argv[sys.argv.index("--events") + 1].split(","))
    known = {(r["session"], r["frame"]) for r in ev}
    assert all(e in known for e in pick), f"not an f_15+ event of the attack bouts: {pick}"
    return pick


def event_crops(sid, f):
    """the frames, keypoints and confidences of one event's five frames and their common crop"""
    kp, sc = raw_keypoints(sid)
    idx = [f + o for o in OFFSETS]
    imgs = frames(sid, idx)
    crop = box(kp[idx].reshape(-1, 2), next(iter(imgs.values())).shape)
    return idx, imgs, kp, sc, crop


# ---- the data of each panel ----------------------------------------------------------------------------------------------------
def draw_frame(ax, img, kp, sc, crop, lw=0.6, dot=1.6):
    """one video frame inside the crop with both mice's keypoints over it (intruder first, then resident)"""
    x0, y0, w, h = crop
    ax.imshow(img[y0:y0 + h, x0:x0 + w], cmap="gray", vmin=0, vmax=255, interpolation="bilinear", extent=(x0, x0 + w, y0 + h, y0))
    for m in (1, 0):
        q, c = kp[m], sc[m]
        for a, b in BONES:
            ax.plot(q[[a, b], 0], q[[a, b], 1], color=COLOURS[m], lw=lw, solid_capstyle="round", zorder=3)
        for i in range(7):
            s = dot * (1.6 if i == 0 else 1.0)
            if c[i] < 0.5:
                ax.scatter(*q[i], s=s * 2, facecolors="none", edgecolors=COLOURS[m], linewidths=0.4, zorder=4)
            else:
                ax.scatter(*q[i], s=s, color=COLOURS[m], linewidths=0, zorder=4)
    ax.set_xlim(x0, x0 + w)
    ax.set_ylim(y0 + h, y0)
    ax.set_axis_off()


# ---- the release panels --------------------------------------------------------------------------------------------------------
def mouse_legend(fig, **kw):
    handles = [Line2D([], [], color=COLOURS[0], marker="o", ms=4, lw=1), Line2D([], [], color=COLOURS[1], marker="o", ms=4, lw=1),
               Line2D([], [], color="grey", marker="o", ms=4, mfc="none", lw=0)]
    fig.legend(handles, ["resident", "intruder", "keypoint confidence < 0.5"], ncol=3, frameon=False, **kw)


def attack_events(ev, pick, path):
    c15 = {(r["session"], r["frame"]): r["c15"] for r in ev}
    fig, axes = plt.subplots(len(pick), len(OFFSETS), figsize=(11, 2.2 * len(pick) + 0.9), squeeze=False, layout="constrained")
    for i, (sid, f) in enumerate(pick):
        idx, imgs, kp, sc, crop = event_crops(sid, f)
        for j, g in enumerate(idx):
            draw_frame(axes[i, j], imgs[g], kp[g], sc[g], crop, lw=1.0, dot=6)
            if i == 0:
                axes[i, j].set_title("peak" if OFFSETS[j] == 0 else lb.seconds(round(OFFSETS[j] / 30, 1)))
        axes[i, 0].text(-0.06, 0.5, f"mouse{sid:03d}, frame {f}\n{lb.coef(15)} = {c15[(sid, f)]:.2f}", transform=axes[i, 0].transAxes,
                        rotation=90, ha="right", va="center")
    fig.suptitle(f"two {lb.phase(15, '+')} events of the attack bouts, around the {lb.coef(15)} peak")
    mouse_legend(fig, loc="outside lower center")
    style.save_panel(fig, path)


def investigation_photos(path):
    aspect = 481 / 233  # the aspect of the Fig 4a crops
    fig, axes = plt.subplots(2, 1, figsize=(5, 5.2), layout="constrained")
    for ax, (sid, f) in zip(axes, PHOTOS):
        kp, sc = raw_keypoints(sid)
        img = frames(sid, [f])[f]
        draw_frame(ax, img, kp[f], sc[f], box(kp[f].reshape(-1, 2), img.shape, aspect=aspect, margin=25), lw=1.0, dot=8)
        ax.set_title(f"mouse{sid:03d}, frame {f}")
    fig.suptitle("two investigation frames")
    mouse_legend(fig, loc="outside lower center", fontsize="small")
    style.save_panel(fig, path)


def main():
    if not any(paths.videos().glob("mouse*_task1_annotator1.mp4")):
        raise paths.Skip("needs the CalMS21 videos (README, Data)")
    ev = paths.read_result("timecourse")["results"]["events"]["list"]
    pick = picked_events(ev)
    out = paths.out_dir("figures", "video_frames")
    attack_events(ev, pick, out / "attack_event_frames.pdf")
    investigation_photos(out / "investigation_photos.pdf")


if __name__ == "__main__":
    main()
