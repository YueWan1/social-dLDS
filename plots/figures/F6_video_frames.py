"""Fig 6d and the two photographs of Fig 6e, from the CalMS21 videos (paths.RAW_ROOT/calms21/task1_videos_mp4/train; not shipped,
so reproduce.sh test does not run this script).

  F6d.pdf          66.7 x 29 mm   d: two f_15+ events of Fig 6c, five frames each (-0.2, -0.1 s, the c_15 peak, +0.1, +0.2 s), one crop
                                  per event holding both mice over the five frames
  F6e_photos.pdf   22 x 47 mm     e, middle: two investigation frames (Fig 4a candidates: mouse054 frame 1226, mouse055 frame 2443)
  candidates/F6d_candidates.pdf   the strips of the CANDIDATES events that follow the mean chase / flee speeds most closely (r between the
                                  event's flee - chase speed and the mean one, plots/statistics/F6_pulses_events.py), to choose d

Drawing: the video frame (grey) with the raw MARS keypoints of that frame drawn over it as vectors, resident blue and intruder orange
(skeleton.py colours), nose larger; a keypoint with MARS confidence < 0.5 as a ring.  Frame numbers are video frames (= keypoint and
annotation frames; the event list gives the produced frame t + 1 of the peak transition).
--events S:F,S:F picks d's two events (default DEFAULT_EVENTS).  Reads out/statistics/F6/pulses_events.json.  Writes out/figures/F6/.
"""

import json
import sys

import cv2
import numpy as np

from dlds_release import dyadic as dy, paths
from dlds_release.plotting import labels as lb, panels as pn, skeleton as sk, style

DEFAULT_EVENTS = ((34, 76), (2, 18115))
PHOTOS = ((54, 1226), (55, 2443))
OFFSETS = (-6, -3, 0, 3, 6)
CANDIDATES = 12
BONES = ((3, 0), (3, 1), (3, 2), (3, 4), (3, 5), (4, 6), (5, 6))
COLOURS = (sk.RESIDENT, sk.INTRUDER)
MARGIN_PX = 40


def video(sid):
    return paths.require(paths.RAW_ROOT / "calms21" / "task1_videos_mp4" / "train" / f"mouse{sid:03d}_task1_annotator1.mp4",
                         "calms21_videos")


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


def draw(ax, img, kp, sc, crop, lw=0.6, dot=1.6):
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


def strips(events, path, W=66.7, letter="d"):
    """one row of five square frames per event"""
    x_left, head = 3.0, 3.2
    tile = (W - x_left - 0.4 * (len(OFFSETS) - 1)) / len(OFFSETS)
    H = head + len(events) * tile + 0.6 * (len(events) - 1)
    fig = style.figure(W, H)
    if letter:
        pn.letter(fig, W, H, 0.3, H - 0.3, letter)
    for j, o in enumerate(OFFSETS):
        pn.text(fig, W, H, x_left + j * (tile + 0.4) + tile / 2, H - 0.3, "peak" if o == 0 else lb.seconds(round(o / 30, 1)),
                ha="center", va="top")
    for i, (sid, f) in enumerate(events):
        kp, sc = raw_keypoints(sid)
        idx = [f + o for o in OFFSETS]
        imgs = frames(sid, idx)
        crop = box(kp[idx].reshape(-1, 2), next(iter(imgs.values())).shape)
        y = H - head - (i + 1) * tile - i * 0.6
        for j, g in enumerate(idx):
            ax = pn.axes_mm(fig, W, H, x_left + j * (tile + 0.4), y, tile, tile)
            draw(ax, imgs[g], kp[g], sc[g], crop)
    style.save(fig, path, W, H)
    return H


def photos(path, W=22.0, H=47.0, centre=25.0):
    """the two investigation frames, stacked, at the aspect of the Fig 4a crops (481 : 233), on a piece as tall as F6e with the
    pair centred at `centre` mm from its bottom (the middle of e's plots)"""
    aspect = 481 / 233
    h = W / aspect
    fig = style.figure(W, H)
    fig.patch.set_alpha(0)  # placed over F6e: transparent outside the photographs
    top = centre + h + 0.5
    for i, (sid, f) in enumerate(PHOTOS):
        kp, sc = raw_keypoints(sid)
        img = frames(sid, [f])[f]
        crop = box(kp[f].reshape(-1, 2), img.shape, aspect=aspect, margin=25)
        ax = pn.axes_mm(fig, W, H, 0, top - (i + 1) * h - i * 1.0, W, h)
        draw(ax, img, kp[f], sc[f], crop, lw=0.7, dot=2.0)
    style.save(fig, path, W, H)


def main():
    ev = json.loads((paths.out_dir("statistics", "F6") / "pulses_events.json").read_text())["events"]["list"]
    pick = DEFAULT_EVENTS
    if "--events" in sys.argv:
        pick = tuple(tuple(int(v) for v in e.split(":")) for e in sys.argv[sys.argv.index("--events") + 1].split(","))
    known = {(r["session"], r["frame"]) for r in ev}
    assert all(e in known for e in pick), f"not an event of Fig 6c: {pick}"
    out = paths.out_dir("figures", "F6")
    strips(pick, out / "F6d.pdf")
    photos(out / "F6e_photos.pdf")
    best = sorted(ev, key=lambda r: -r["match"])[:CANDIDATES]
    cand = paths.out_dir("figures", "F6", "candidates")
    for r in best:
        print(f"candidate s{r['session']} f{r['frame']}: r {r['match']:.2f}, closest at {r['closest_lag']:+d} frames, c_15 {r['c15']:.2f}")
    import fitz
    doc = fitz.open()
    for k in range(0, len(best), 4):
        page_events = [(r["session"], r["frame"]) for r in best[k:k + 4]]
        tmp = cand / f"_page{k // 4}.pdf"
        strips(page_events, tmp, letter=None)
        doc.insert_pdf(fitz.open(tmp))
        tmp.unlink()
    doc.save(cand / "F6d_candidates.pdf")
    (cand / "F6d_candidates.tsv").write_text("rank\tsession\tframe\tmatch_r\tclosest_lag\tc15\n" + "".join(
        f"{i + 1}\t{r['session']}\t{r['frame']}\t{r['match']:.3f}\t{r['closest_lag']}\t{r['c15']:.3f}\n" for i, r in enumerate(best)))
    print("wrote", cand / "F6d_candidates.pdf")


if __name__ == "__main__":
    main()
