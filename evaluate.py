"""Test a checkpoint on mmRadPose.

    python evaluate.py --checkpoint checkpoints/<name>.pt [--split test|val] [--filter]

Prints MPJPE and PA-MPJPE in mm, MPJVE and AKV in mm per frame. The network sees one frame at a time. With --filter, the causal
motion filter (models/motion_filter.py) runs over its output.
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from data import MmRadPose
from data.radar import rad_cube
from metrics import METRICS, evaluate
from models import AgileMmWaveHPE, filter_recordings


def load_checkpoint(path, device="cpu"):
    """-> model in evaluation mode, configuration."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = AgileMmWaveHPE(checkpoint["config"]["model"])
    model.load_state_dict(checkpoint["model"])
    return model.float().to(device).eval(), checkpoint["config"]


def open_split(root, split, config):
    return MmRadPose(root, split, config["data"]["val_people"], config["data"]["test_people"])


@torch.no_grad()
def predict(model, dataset, device):
    """Joints of every frame [N, joints, 3] in mm, relative to the pelvis."""
    axis = model.config["range_axis_m"]
    return np.concatenate([model(rad_cube(z.to(device), axis)).cpu().numpy() for _, z in dataset.batches()])


def scores(poses, dataset, filter_config=None):
    """Metrics of the predictions, after the motion filter if its configuration is given."""
    if filter_config:
        poses = filter_recordings(poses, dataset.recording, dataset.frame, filter_config["gain"], filter_config["dead_zone_mm"])
    return evaluate(poses, dataset.pose, dataset.recording, dataset.frame)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--root", default="data/mmradpose_prepared", help="prepared data")
    parser.add_argument("--split", default="test", choices=["test", "val"])
    parser.add_argument("--filter", action="store_true", help="apply the causal motion filter")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = parser.parse_args()
    model, config = load_checkpoint(a.checkpoint, a.device)
    dataset = open_split(a.root, a.split, config)
    m = scores(predict(model, dataset, a.device), dataset, config["filter"] if a.filter else None)
    print(f"{len(dataset)} frames  " + "  ".join(f"{k} {m[k]:.2f}" for k in METRICS))
