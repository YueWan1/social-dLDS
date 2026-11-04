#!/usr/bin/env python3
"""Build FEATURE27, the input of the fits, from the CalMS21 arrays (clean, smooth, encode); the defaults are the paper's."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from dlds_release.data import calms21, features, keypoints
from dlds_release.data.paths import results_path


def export_session(mouse_id: int, *, kp_sigma: float, pose_sigma: float, out_dir: Path, raw_dir: Path | None, overwrite: bool) -> dict:
    """write FEATURE27_mouseNNN.npy (27, T) and failure_mask_mouseNNN.npy (T,) of one session"""
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{mouse_id:03d}"
    outputs = {"feature": out_dir / f"FEATURE27_mouse{tag}.npy", "mask": out_dir / f"failure_mask_mouse{tag}.npy"}
    if not overwrite and all(path.exists() for path in outputs.values()):
        feature, failure = np.load(outputs["feature"]), np.load(outputs["mask"])
        return _summary(mouse_id, feature, failure, skipped=True)
    kp, sc, _ = calms21.load(mouse_id, raw_dir)
    clean, failure = keypoints.clean_calms21(kp, sc)
    feature = features.encode_dyadic(keypoints.smooth_calms21(clean, kp_sigma), pose_sigma=pose_sigma)
    np.save(outputs["feature"], feature)
    np.save(outputs["mask"], failure)
    return _summary(mouse_id, feature, failure, skipped=False)


def _summary(mouse_id: int, feature: np.ndarray, failure: np.ndarray, *, skipped: bool) -> dict:
    return {"mouse_id": mouse_id, "n_frames": int(feature.shape[1]), "n_dim": int(feature.shape[0]),
            "n_failure_frames": int(failure.sum()), "skipped_existing": skipped}


def parse_session_ids(raw: str, *, exclude: set[int] | None = None) -> list[int]:
    """Parse comma-separated ids and inclusive ranges such as ``1:10,20``."""
    raw = raw.strip() or "1:70"
    ids: set[int] = set()
    for token in raw.split(","):
        if not token.strip():
            continue
        if ":" not in token:
            ids.add(int(token))
            continue
        start, stop = map(int, token.split(":", 1))
        step = 1 if stop >= start else -1
        ids.update(range(start, stop + step, step))
    return sorted(ids - (exclude or set()))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--kp-sigma", type=float, default=keypoints.KP_SIGMA)
    parser.add_argument("--pose-sigma", type=float, default=features.POSE_SIGMA)
    parser.add_argument("--raw-dir", type=Path, help="Default: <results_root>/calms21_raw (calms21.raw_dir)")
    parser.add_argument("--session-ids", default="1:70")
    parser.add_argument("--exclude-36", action="store_true")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--reuse-existing", action="store_true")
    return parser.parse_args()


def output_dir(args) -> Path:
    """the export directory (named by the two smoothing sigmas unless --out-dir), refusing to mix with an earlier export"""
    kp_tag = str(args.kp_sigma).replace(".", "p")
    pose_tag = str(args.pose_sigma).replace(".", "p")
    output = args.out_dir or results_path(f"feature_inputs_feature27_kp{kp_tag}_pose{pose_tag}")
    existing = list(output.glob("FEATURE27_mouse*.npy"))
    if existing and not (args.overwrite or args.reuse_existing):
        raise SystemExit(
            f"{output} already contains {len(existing)} feature files; use a new "
            "results_root, --reuse-existing or --overwrite."
        )
    return output


def write_record(output: Path, args, session_ids, rows) -> None:
    """export_params.json (the settings of this export) and session_summary.json (one row per session)"""
    params = {
        "kp_sigma": args.kp_sigma,
        "pose_sigma": args.pose_sigma,
        "session_ids": session_ids,
        "exclude_36": args.exclude_36,
        "confidence_threshold": keypoints.CONF_THRESHOLD,
        "bad_frame_fraction": keypoints.BAD_FRAME_FRACTION,
        "source_raw_root": str(args.raw_dir or calms21.raw_dir()),
        "output_dir": str(output),
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "export_params.json").write_text(json.dumps(params, indent=2))
    (output / "session_summary.json").write_text(json.dumps(rows, indent=2))


def main() -> None:
    args = parse_args()
    session_ids = parse_session_ids(args.session_ids, exclude={36} if args.exclude_36 else set())
    if not session_ids:
        raise SystemExit("No session ids selected")
    output = output_dir(args)
    rows = []
    for mouse_id in session_ids:
        row = export_session(mouse_id, kp_sigma=args.kp_sigma, pose_sigma=args.pose_sigma, out_dir=output, raw_dir=args.raw_dir,
                             overwrite=args.overwrite)
        rows.append(row)
        state = "reused" if row["skipped_existing"] else "saved"
        print(f"mouse{mouse_id:03d}: {state} shape=(27,{row['n_frames']}) failure_frames={row['n_failure_frames']}")
    write_record(output, args, session_ids, rows)
    print(f"Saved {len(rows)} sessions to {output}")


if __name__ == "__main__":
    main()
