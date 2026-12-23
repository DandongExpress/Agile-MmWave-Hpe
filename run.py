"""Agile mmWave HPE on mmRadPose in one command.

    python run.py --data data/mmRadPose_rawdata            # prepare the data, load the released weights, test
    python run.py --data data/mmRadPose_rawdata --train    # the same, then train from scratch and test the new model

1. weights:   the released checkpoints are read from checkpoints/; a missing file is downloaded from the GitHub page
2. data:      the raw recordings are converted once into data/mmradpose_prepared (about 22 GB). The format is the same as in the
              PULSE repository, so a folder prepared there can be used with --prepared.
3. test:      the models are built, the weights loaded and tested on participants 1, 2 and 12, who are never used in training
4. training:  with --train, a new model is trained and tested in the same way
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import numpy as np
import torch
import yaml

from data.preprocess_mmradpose import is_prepared, prepare
from evaluate import load_checkpoint, open_split, predict, scores
from metrics import METRICS
from train import train

HERE = os.path.dirname(os.path.abspath(__file__))


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def released_weights(folder, seeds):
    """Paths of the released checkpoints. Missing files are downloaded, every file is checked."""
    with open(os.path.join(HERE, "weights.json")) as f:
        release = json.load(f)
    paths = []
    for w in release["files"]:
        if w["seed"] not in seeds:
            continue
        path = os.path.join(folder, w["name"])
        if not os.path.exists(path):
            os.makedirs(folder, exist_ok=True)
            print("downloading", w["name"], flush=True)
            try:
                torch.hub.download_url_to_file(f"{release['url']}/{w['name']}", path, progress=sys.stderr.isatty())
            except OSError as e:
                sys.exit(f"could not download {w['name']} ({e}); put the file into {folder}/ by hand")
        if sha256(path) != w["sha256"]:
            sys.exit(f"{path} is damaged; delete it and run the command again")
        paths.append(path)
    if not paths:
        sys.exit(f"no released weights with seeds {seeds}")
    return paths


def test_all(paths, root, device):
    """Metrics of every checkpoint on the test people -> (frame by frame, with the motion filter)."""
    plain, filtered = [], []
    for path in paths:
        model, config = load_checkpoint(path, device)
        dataset = open_split(root, "test", config)
        poses = predict(model, dataset, device)
        plain.append(scores(poses, dataset))
        filtered.append(scores(poses, dataset, config["filter"]))
        print(f"  {path}\n    " + "  ".join(f"{k} {plain[-1][k]:.2f}" for k in METRICS), flush=True)
    return plain, filtered


def summary(rows):
    print("\nTest on participants 1, 2, 12. MPJPE and PA-MPJPE in mm, MPJVE and AKV in mm per frame.\n")
    print(f"{'model':<40}{'seeds':>5}" + "".join(f"{k:>16}" for k in METRICS))
    for name, results in rows:
        values = np.array([[m[k] for k in METRICS] for m in results])
        n, spread = len(values), values.std(0, ddof=1) if len(values) > 1 else [None] * len(METRICS)
        cells = [f"{a:.2f}" + (f" ± {s:.2f}" if n > 1 else "") for a, s in zip(values.mean(0), spread)]
        print(f"{name:<40}{n:>5}" + "".join(f"{c:>16}" for c in cells))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", help="unpacked mmRadPose_rawdata folder (radar/ and skeletons/); only needed the first time")
    parser.add_argument("--prepared", default="data/mmradpose_prepared", help="folder for the converted data")
    parser.add_argument("--config", default=os.path.join(HERE, "configs", "mmradpose.yaml"), help="settings of the new training")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="released checkpoints to test")
    parser.add_argument("--train", action="store_true", help="also train from scratch")
    parser.add_argument("--train_seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--weights", default="checkpoints", help="folder of the released checkpoints")
    parser.add_argument("--runs", default="runs", help="folder for new trainings")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = parser.parse_args()

    print("== 1. released weights", flush=True)
    weights = released_weights(a.weights, a.seeds)
    print(f"{len(weights)} checkpoints in {a.weights}/")

    print("== 2. data", flush=True)
    if not is_prepared(a.prepared):
        if not a.data:
            sys.exit("give the folder of the raw recordings with --data (download: https://zenodo.org/records/14738837)")
        prepare(a.data, a.prepared, a.device)
    print(f"prepared data in {a.prepared}/")

    print("== 3. test of the released weights", flush=True)
    plain, filtered = test_all(weights, a.prepared, a.device)
    rows = [("released weights", plain), ("released weights + motion filter", filtered)]

    if a.train:
        print("== 4. training", flush=True)
        with open(a.config, encoding="utf8") as f:
            config = yaml.safe_load(f)
        new = []
        for seed in a.train_seeds:
            config["train"]["seed"] = seed
            new.append(train(config, os.path.join(a.runs, f"seed{seed}"), a.device, a.prepared))
        plain, filtered = test_all(new, a.prepared, a.device)
        rows += [("trained here", plain), ("trained here + motion filter", filtered)]
    summary(rows)


if __name__ == "__main__":
    main()
