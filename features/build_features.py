#!/usr/bin/env python3
"""Build the model input of a dataset from its tracking: clean, smooth and encode every session (Methods, "Dataset and
preprocessing" and "Egocentric interaction feature encoding").  Writes <results_root>/features/<dataset>/<session>.npy and a
summary of the sessions; existing sessions are kept unless --overwrite."""

from __future__ import annotations

import argparse
import csv
import json

import numpy as np

from dlds_release.data import calms21, open_field, paths
from dlds_release.data.features import encode


def sessions(dataset):
    """(session name, function -> (keypoints, summary)) for every session of the dataset"""
    if dataset == "calms21":
        def one(sid):
            kp, failure = calms21.prepared(sid)
            return kp, dict(failure_frames=int(failure.sum()))
        return [(f"mouse{sid:03d}", lambda sid=sid: one(sid)) for sid in range(1, 71)]

    def one_field(path):
        kp, conf = open_field.prepared(path)
        return kp, open_field.qc(conf)
    return [(open_field.session_id(p), lambda p=p: one_field(p)) for p in open_field.files()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", choices=("calms21", "open_field"), required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    out = paths.RESULTS_ROOT / paths.INPUTS[f"features_{args.dataset}"]
    out.mkdir(parents=True, exist_ok=True)
    recipe = calms21.ENCODING if args.dataset == "calms21" else open_field.ENCODING
    rows = []
    for name, prepare in sessions(args.dataset):
        path = out / f"{name}.npy"
        if path.exists() and not args.overwrite:
            continue
        kp, summary = prepare()
        y = encode(kp, **recipe)
        np.save(path, y)
        rows.append(dict(session=name, frames=y.shape[1], **summary))
        print(f"{name}: {y.shape[0]} x {y.shape[1]}" + "".join(f", {k} {v}" for k, v in summary.items()))
    if rows:
        with open(out / "sessions.csv", "a" if (out / "sessions.csv").exists() and not args.overwrite else "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            if f.tell() == 0:
                w.writeheader()
            w.writerows(rows)
        (out / "encoding.json").write_text(json.dumps(recipe, indent=1))
    print(f"{len(rows)} sessions written to {out}")


if __name__ == "__main__":
    main()
