"""Fit keypoint-MoSeq to the 69 dyadic sessions with the paper's settings (Methods, keypoint-MoSeq baseline); needs the `moseq` extra.

Input: the resident's seven MARS keypoints of every session with dLDS coefficients (syllables.resident_keypoints: low-confidence
samples interpolated as for dLDS, not smoothed) with unit confidences, egocentric along centroid -> neck (anterior the neck,
posterior all seven keypoints, so the heading is the dLDS forward axis).  keypoint-MoSeq's own pipeline: PCA with 5 latent
dimensions, 50 iterations of the AR-HMM, then 500 of the full model at kappa = 3e4.  The published fit has a median syllable of
367 ms and 28 syllables on at least 0.5% of frames.  About 2.5 h on a CPU; each checkpoint.h5 is about 3 GB.

    bash reproduce.sh fit-kpms [--output DIR] [--demo]

Writes the keypoint-MoSeq project into DIR/kpms_project (default DIR: results_root/keypoint_moseq, where the analyses read the fit)
and copies its results.h5 and config.yml to DIR.  It does not overwrite a fit already in DIR (the published one): give another
--output, or set results_root elsewhere for a full refit.  A refit is a new Gibbs chain, so its syllables are numbered differently
and do not match the published fit frame for frame.  --demo fits two sessions for three iterations of each stage, to check that
keypoint-MoSeq runs.
"""

import argparse
import shutil
from pathlib import Path

import numpy as np

from dlds_release.data import dyadic as dy, paths
from kpms import syllables

BODYPARTS = ["nose", "l_ear", "r_ear", "neck", "l_hip", "r_hip", "tail"]  # MARS order
SKELETON = [["neck", "nose"], ["neck", "l_ear"], ["neck", "r_ear"], ["neck", "l_hip"], ["neck", "r_hip"], ["l_hip", "tail"],
            ["r_hip", "tail"]]
FPS = 30
LATENT_DIM = 5
KAPPA = 3e4
AR_ITERS, FULL_ITERS = 50, 500


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--output", type=Path, help="where the fit goes (default results_root/keypoint_moseq)")
    ap.add_argument("--demo", action="store_true", help="two sessions, three iterations per stage")
    args = ap.parse_args()
    out = args.output or (paths.results_path("keypoint_moseq_demo") if args.demo else paths.moseq_dir())
    if (out / "results.h5").exists():
        raise SystemExit(f"{out / 'results.h5'} exists (the published fit?); give another --output, or set results_root elsewhere")
    sids = dy.sessions()[:2] if args.demo else dy.sessions()
    ar_iters, full_iters = (3, 3) if args.demo else (AR_ITERS, FULL_ITERS)

    import keypoint_moseq as kpms
    project = out / "kpms_project"
    project.mkdir(parents=True, exist_ok=True)
    kpms.setup_project(str(project), overwrite=True)
    kpms.update_config(str(project), bodyparts=BODYPARTS, use_bodyparts=BODYPARTS, skeleton=SKELETON, anterior_bodyparts=["neck"],
                       posterior_bodyparts=BODYPARTS, fps=FPS)
    config = lambda: kpms.load_config(str(project))  # noqa: E731

    coordinates = {f"mouse{s:03d}": syllables.resident_keypoints(s) for s in sids}
    confidences = {k: np.ones(v.shape[:2]) for k, v in coordinates.items()}
    data, metadata = kpms.format_data(coordinates, confidences, **config())
    pca = kpms.fit_pca(**data, **config())
    kpms.save_pca(pca, str(project))
    kpms.update_config(str(project), latent_dim=LATENT_DIM)
    kpms.update_config(str(project), sigmasq_loc=float(kpms.estimate_sigmasq_loc(data["Y"], data["mask"], filter_size=FPS)))

    model = kpms.init_model(data, pca=pca, **config())
    model, name = kpms.fit_model(model, data, metadata, str(project), ar_only=True, num_iters=ar_iters)
    model, data, metadata, it = kpms.load_checkpoint(str(project), name, iteration=ar_iters)
    model = kpms.update_hypparams(model, kappa=KAPPA)
    model = kpms.fit_model(model, data, metadata, str(project), name, ar_only=False, start_iter=it, num_iters=it + full_iters)[0]
    kpms.extract_results(model, metadata, str(project), name)

    shutil.copy(project / name / "results.h5", out / "results.h5")
    shutil.copy(project / "config.yml", out / "config.yml")
    s = syllables.fit_summary(out / "results.h5")
    print(f"wrote {out / 'results.h5'}: {s['sessions']} sessions, {s['frames']:,} frames, median syllable {s['median_ms']:.0f} ms, "
          f"{s['observed']} syllables observed, {s['substantive']} on >= {syllables.USAGE_MIN:.1%} of frames")


if __name__ == "__main__":
    main()
