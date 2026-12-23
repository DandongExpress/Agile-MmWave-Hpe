"""Train Agile mmWave HPE on mmRadPose.

    python train.py --config configs/mmradpose.yaml --out runs/seed0 [--seed 0]

The front end has no learned parameters, so its features are computed once and kept on the GPU. The whole run needs about 3 GB of
GPU memory and one to two minutes on an RTX 4090. The person in ``val_people`` is only used to report progress; the weights
after the last epoch are kept. The test people are not read here, see evaluate.py.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time

import torch
import yaml

from data.radar import rad_cube
from evaluate import open_split
from metrics import METRICS, evaluate
from models import AgileMmWaveHPE


def learning_rate(step, maximum, total, warm_up=0.1):
    """One-cycle schedule: linear from 4 % to the maximum during the first tenth, then a cosine down to zero."""
    up = max(1, int(warm_up * total))
    if step < up:
        return maximum * (0.04 + 0.96 * step / up)
    return maximum * (1 + math.cos(math.pi * (step - up) / (total - up))) / 2


@torch.no_grad()
def compute_features(model, dataset, device, change=None):
    """Front-end features of all frames [N, features] in half precision. ``change``: optional function applied to the cubes."""
    features = None
    for start, z in dataset.batches():
        cube = rad_cube(z.to(device), model.config["range_axis_m"])
        f = model.front_end(change(cube) if change else cube).half()
        if features is None:
            features = torch.empty(len(dataset), f.shape[1], dtype=f.dtype, device=device)
        features[start : start + len(f)] = f
    return features


@torch.no_grad()
def regress(model, features, size=4096):
    model.eval()
    return torch.cat([model.regress(f.float()) for f in features.split(size)])


def fit(model, features, poses, options, on_epoch=None):
    """Trains the PRN. ``on_epoch(epoch, training error, seconds, losses)`` is called after every epoch."""
    device, n = features.device, len(features) // options["batch_size"]
    sample = features[::7].float()
    mean, std = sample.mean(0), sample.std(0)
    model.feature_mean.copy_(mean), model.feature_std.copy_(std + 1e-3 * sample.std() + 1e-6)
    model.pose_mean.copy_(poses.mean(0)), model.pose_std.copy_(poses.std(0) + 1e-3)  # the pelvis is constant
    adamw = torch.optim.AdamW(model.prn.parameters(), options["lr"], weight_decay=options["weight_decay"], fused=device.type == "cuda")
    total, step, start = options["epochs"] * n, 0, time.time()
    for epoch in range(1, options["epochs"] + 1):
        model.train()
        losses = []
        for batch in torch.randperm(len(features), device=device)[: n * options["batch_size"]].view(n, -1):
            for group in adamw.param_groups:
                group["lr"] = learning_rate(step, options["lr"], total)
            loss = (model.regress(features[batch].float()) - poses[batch]).norm(dim=-1).mean()  # mean joint distance in mm
            adamw.zero_grad(set_to_none=True)
            loss.backward()
            adamw.step()
            losses.append(loss.detach())
            step += 1
        losses = torch.stack(losses)
        if not losses.isfinite().all():
            raise RuntimeError("the loss is not finite")
        if on_epoch:
            on_epoch(epoch, losses.mean().item(), time.time() - start, losses)
    return model.eval()


def save_checkpoint(model, config, path, **more):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({"model": {k: v.cpu() for k, v in model.state_dict().items()}, "config": config, **more}, path)
    return path


def train(config, out, device="cuda", root=None):
    """-> path of the checkpoint."""
    config = copy.deepcopy(config)
    path, root = os.path.join(out, "last.pt"), root or config["data"]["root"]
    if os.path.exists(path):
        if torch.load(path, map_location="cpu", weights_only=True)["config"] != config:
            raise SystemExit(f"{path} was trained with other settings; use another folder")
        print(f"{path}: already finished")
        return path
    torch.manual_seed(config["train"]["seed"])
    model = AgileMmWaveHPE(config["model"]).to(device)
    data, val = open_split(root, "train", config), open_split(root, "val", config)
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f} M parameters, {len(data)} training and {len(val)} validation frames")
    features, val_features = compute_features(model, data, device), compute_features(model, val, device)
    history = []

    def report(epoch, error, seconds, _):
        m = evaluate(regress(model, val_features).cpu().numpy(), val.pose, val.recording, val.frame)
        history.append({"epoch": epoch, "train_MPJPE": error, **{k: m[k] for k in METRICS}})
        print(f"epoch {epoch:2d}: training error {error:.1f} mm | validation " + " ".join(f"{k} {m[k]:.2f}" for k in METRICS), flush=True)

    fit(model, features, torch.from_numpy(data.pose).to(device), config["train"], report)
    save_checkpoint(model, config, path)
    with open(os.path.join(out, "history.json"), "w") as f:
        json.dump(history, f, indent=1)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/mmradpose.yaml")
    parser.add_argument("--out", required=True)
    parser.add_argument("--root", help="prepared data; default: data.root of the configuration")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = parser.parse_args()
    with open(a.config, encoding="utf8") as f:
        config = yaml.safe_load(f)
    if a.seed is not None:
        config["train"]["seed"] = a.seed
    train(config, a.out, a.device, a.root)
