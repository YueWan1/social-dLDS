"""Fig 1a, four video frames of the single mouse in a 2 x 2 grid, from the open-field video of the keypoint-MoSeq dataset (Zenodo
15171335, open_field_2D/videos; bash features/fetch_zenodo_kpms.sh).

  F1a.pdf                         49.6 x 46.6 mm   a: FRAMES of session SESSION, in time order (top left, top right, bottom left,
                                                   bottom right); no text other than the letter
  candidates/F1a_candidates.pdf   every CANDIDATE_STEP-th frame of CLIP in which all eight keypoints are confident, with its frame
                                  number and time in the clip, to choose FRAMES

The frames come from CLIP, the 7-s interval of Fig 1e,f.  Every tile is the same CROP_PX square of the video (so the mouse is drawn
at one scale), centred on the keypoints and kept inside the frame, enlarged UPSAMPLE times (Lanczos) so the printed pixels are not
visible; the video itself is not otherwise changed.  Over it, as vectors, the eight keypoints the models use (tail dropped) joined by
the DeepLabCut skeleton, coloured as in Fig 1b.  Each frame of FRAMES has every keypoint at DeepLabCut confidence >= CONF_THRESHOLD
and none marked as an outlier, so the drawn keypoints are the tracked ones, not interpolated.
--frames A,B,C,D picks other frames.  Writes out/figures/F1/.
"""

import sys

import cv2
import numpy as np

from dlds_release.data import paths
from dlds_release.plotting import kpms_clip_video_frames as kcv
from dlds_release.plotting import panels as pn, style

SESSION = "22_04_26_cage4_1_1"
CLIP = (38280, 38490)  # Fig 1e,f
FRAMES = (38304, 38337, 38373, 38415)
CROP_PX = 130
UPSAMPLE = 4
TILE, GAP, X_LEFT = 23.0, 0.6, 3.0  # mm
CANDIDATE_STEP = 3
KP_COLOUR = [tuple(c / 255 for c in kcv.KP_RGB[p]) for p in kcv.USE_PARTS]
BONES = [(kcv.USE_PARTS.index(a), kcv.USE_PARTS.index(b)) for a, b in kcv.BONES]


def keypoints():
    """(T, 8, 2) keypoints in video pixels as the models saw them, and (T, 8) DeepLabCut confidences with outliers set to 0"""
    kpfp = kcv.kpfp
    h5 = paths.require(next(kcv.VID_DIR.glob(f"{SESSION}.top.ir*500000.h5"), kcv.VID_DIR / f"{SESSION}.top.ir.h5"), "feature16")
    xy, conf = kpfp.load_dlc_h5(h5)
    conf, _ = kpfp.mark_outliers(xy, conf, kpfp.OUTLIER_SCALE)
    xy, conf = xy[:, kpfp.USE_INDICES], conf[:, kpfp.USE_INDICES]
    return kpfp.interp_bad_frames(xy, conf, kpfp.CONF_THRESHOLD), conf


def frames(idx):
    cap = cv2.VideoCapture(str(paths.require(kcv.mp4_path(SESSION), "feature16")))
    out = {}
    for f in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        ok, fr = cap.read()
        assert ok, f"frame {f} of {SESSION} could not be read"
        out[f] = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
    cap.release()
    return out


def draw(ax, img, kp):
    """the CROP_PX square around the keypoints, enlarged, with the keypoints and bones on top"""
    lo, hi = kp.min(0), kp.max(0)
    x0 = int(np.clip(round((lo[0] + hi[0]) / 2 - CROP_PX / 2), 0, img.shape[1] - CROP_PX))
    y0 = int(np.clip(round((lo[1] + hi[1]) / 2 - CROP_PX / 2), 0, img.shape[0] - CROP_PX))
    crop = img[y0:y0 + CROP_PX, x0:x0 + CROP_PX]
    big = cv2.resize(crop, None, fx=UPSAMPLE, fy=UPSAMPLE, interpolation=cv2.INTER_LANCZOS4)
    # pixel centres at integer coordinates, as in the DeepLabCut tracks
    ax.imshow(big, cmap="gray", vmin=0, vmax=255, interpolation="none",
              extent=(x0 - 0.5, x0 + CROP_PX - 0.5, y0 + CROP_PX - 0.5, y0 - 0.5))
    for a, b in BONES:
        ax.plot(kp[[a, b], 0], kp[[a, b], 1], color="white", lw=0.6, solid_capstyle="round", zorder=3)
    ax.scatter(kp[:, 0], kp[:, 1], s=4.0, c=KP_COLOUR, edgecolors="white", linewidths=0.35, zorder=4)
    ax.set_xlim(x0 - 0.5, x0 + CROP_PX - 0.5)
    ax.set_ylim(y0 + CROP_PX - 0.5, y0 - 0.5)
    ax.set_axis_off()


def grid(path, idx, kp, ncol=2, letter="a", captions=None):
    nrow = -(-len(idx) // ncol)
    head = 3.0 if captions else 0.0
    W = X_LEFT + ncol * TILE + (ncol - 1) * GAP
    H = nrow * (TILE + head) + (nrow - 1) * GAP
    fig = style.figure(W, H)
    if letter:
        pn.letter(fig, W, H, 0.5, H - 0.3, letter)
    imgs = frames(idx)
    for i, f in enumerate(idx):
        r, c = divmod(i, ncol)
        x, y = X_LEFT + c * (TILE + GAP), H - (r + 1) * (TILE + head) - r * GAP
        draw(pn.axes_mm(fig, W, H, x, y, TILE, TILE), imgs[f], kp[f])
        if captions:
            pn.text(fig, W, H, x + TILE / 2, y + TILE + head / 2, captions[i], ha="center")
    style.save(fig, path, W, H)


def main():
    pick = FRAMES
    if "--frames" in sys.argv:
        pick = tuple(int(v) for v in sys.argv[sys.argv.index("--frames") + 1].split(","))
    kp, conf = keypoints()
    good = (conf >= kcv.kpfp.CONF_THRESHOLD).all(1)
    assert all(CLIP[0] <= f < CLIP[1] for f in pick), f"not in the clip of Fig 1e,f {CLIP}: {pick}"
    assert good[list(pick)].all(), f"a keypoint below confidence {kcv.kpfp.CONF_THRESHOLD}: {[f for f in pick if not good[f]]}"
    out = paths.out_dir("figures", "F1")
    grid(out / "F1a.pdf", pick, kp)

    cand = [f for f in range(*CLIP) if good[f]][::CANDIDATE_STEP]
    grid(paths.out_dir("figures", "F1", "candidates") / "F1a_candidates.pdf", cand, kp, ncol=6, letter=None,
         captions=[f"{f}  ({(f - CLIP[0]) / kcv.FPS:.1f} s)" for f in cand])
    print(f"{len(cand)} candidates shown of {good[CLIP[0]:CLIP[1]].sum()} confident frames in the clip")


if __name__ == "__main__":
    main()
