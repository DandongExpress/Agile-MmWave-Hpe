"""python -m pytest tests   (CPU, a few seconds). Needs no dataset."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.preprocess_mmradpose import prepare
from data.radar import DOPPLER_BIN_MPS, RANGE_BIN_M, VIRTUAL, beam_angles, rad_cube, range_doppler
from evaluate import load_checkpoint, open_split, predict, scores
from metrics import evaluate, mpjpe, pa_mpjpe
from models import AgileMmWaveHPE, filter_recordings
from train import compute_features, train

CONFIG = yaml.safe_load((ROOT / "configs" / "mmradpose.yaml").read_text(encoding="utf8"))


def target(range_m, azimuth, elevation, speed):
    """Raw samples of one ideal point target."""
    s, c = torch.arange(64)[:, None], torch.arange(128)[None]
    beat = range_m / RANGE_BIN_M * s / 64 + speed / DOPPLER_BIN_MPS * c / 128
    u, v = np.sin(np.radians(azimuth)) / 2, np.sin(np.radians(elevation)) / 2
    return torch.stack([torch.polar(torch.ones(64, 128), 2 * np.pi * (beat + u * col + v * row)) for row, col in VIRTUAL])[None]


def test_radar_cube_puts_a_target_in_the_right_cell():
    ranges, angles = torch.linspace(*CONFIG["model"]["range_axis_m"], 64), beam_angles()
    for range_m, azimuth, elevation, speed in ((3.4, 20, -10, 0.235), (2.7, -35, 0, -0.392), (4.5, 5, 25, 0.157)):
        cube = rad_cube(range_doppler(target(range_m, azimuth, elevation, speed)))[0]
        assert cube.shape == (64, 64, 16)
        for half, angle in ((slice(0, 32), azimuth), (slice(32, 64), elevation)):
            part = cube[:, half]
            r, a, d = np.unravel_index(int(part.argmax()), part.shape)
            assert abs(ranges[r] - range_m) < 0.05 and abs(angles[half][a] - angle) < 4 and abs((d - 8) * DOPPLER_BIN_MPS - speed) < 0.04


def test_static_returns_are_removed():
    moving, wall = torch.randn(1, 12, 64, 128, dtype=torch.complex64), torch.randn(1, 12, 64, 1, dtype=torch.complex64)
    a, b = rad_cube(range_doppler(moving)), rad_cube(range_doppler(moving + 50 * wall))
    assert (a - b).abs().max() < 1e-3 * a.max()


def test_only_the_regressor_is_learned_and_the_size_is_that_of_the_paper():
    model = AgileMmWaveHPE(CONFIG["model"])
    assert model(torch.rand(2, 64, 64, 16)).shape == (2, 26, 3)
    assert round(sum(p.numel() for p in model.parameters()) / 1e6, 1) == 5.1
    assert all(name.startswith("prn.") for name, _ in model.named_parameters())


def test_front_end_masks():
    settings = {**CONFIG["model"], "spatial_bounds_m": [3.0, 4.0], "spatial_bounds_deg": [-30, 30], "velocity_bounds_mps": [0.2, 0.5]}
    model, cube = AgileMmWaveHPE(settings), torch.rand(1, 64, 64, 16) * 0.1
    mask = model.ssp(cube)[0].sum(-1) > 0
    ranges, angles = torch.linspace(*settings["range_axis_m"], 64), beam_angles()
    assert torch.equal(mask, ((ranges >= 3) & (ranges <= 4))[:, None] & (angles.abs() <= 30)[None])
    cube[..., 8] = 1.0  # dominant velocity 0 everywhere
    cube[0, 20:30, 10:20, 12] = 2.0  # 0.31 m/s
    kept = model.mcp(cube)[0][0].sum(-1) > 0
    assert kept[20:30, 10:20].all() and kept.sum() == 100


def test_features_do_not_depend_on_the_received_power():
    model, cube = AgileMmWaveHPE(CONFIG["model"]), torch.rand(2, 64, 64, 16)
    assert torch.allclose(model.front_end(cube), model.front_end(37 * cube), atol=1e-3)


def test_pa_mpjpe_removes_rotation_and_translation_only():
    rng = np.random.default_rng(0)
    true = rng.normal(size=(6, 26, 3)) * 200
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    pred = true @ (q * np.sign(np.linalg.det(q))) + 300
    assert mpjpe(pred, true).min() > 50 and pa_mpjpe(pred, true).max() < 1e-6 and pa_mpjpe(1.3 * pred, true).min() > 10


def test_filter_is_causal_and_starts_again_for_every_recording():
    rng = np.random.default_rng(0)
    x, recording, frame = rng.normal(size=(12, 26, 3)) * 100, np.repeat([0, 1], 6), np.tile(np.arange(6), 2)
    y = filter_recordings(x, recording, frame, 0.5, 30)
    changed = x.copy()
    changed[4] += 500
    z = filter_recordings(changed, recording, frame, 0.5, 30)
    assert np.array_equal(y[[0, 6]], x[[0, 6]]) and np.array_equal(y[:4], z[:4]) and np.array_equal(y[6:], z[6:]) and not np.allclose(y[4], z[4])
    order = rng.permutation(12)
    assert np.allclose(filter_recordings(x[order], recording[order], frame[order], 0.5, 30), y[order])
    assert np.allclose(filter_recordings(x, recording, frame, 1.0, 0), x)
    assert evaluate(y, x, recording, frame)["AKV"] < evaluate(x, x, recording, frame)["AKV"]


def test_raw_data_to_trained_model(tmp_path):
    rng = np.random.default_rng(0)
    raw, out = tmp_path / "mmRadPose_rawdata", tmp_path / "prepared"
    (raw / "radar").mkdir(parents=True), (raw / "skeletons").mkdir()
    for person in (1, 2, 3, 4, 5, 12):
        cube = (rng.normal(size=(9, 4, 4, 64, 128)) + 1j * rng.normal(size=(9, 4, 4, 64, 128))).astype(np.complex64)
        np.savez(raw / "radar" / f"data_cube_parsed_p{person}_an0_ac0_r0.npz", cube)
        np.save(raw / "skeletons" / f"skeleton_p{person}_an0_ac0_r0.npy", rng.normal(size=(9, 26, 3)))
    prepare(str(raw), str(out), "cpu", workers=1)
    assert len(json.loads((out / "info.json").read_text())["recordings"]) == 6
    config = {**CONFIG, "train": {**CONFIG["train"], "epochs": 2, "batch_size": 4}, "model": {**CONFIG["model"], "hidden_dims": [16, 16]}}
    data = {split: open_split(str(out), split, config) for split in ("train", "val", "test")}
    assert [len(data[s]) for s in ("train", "val", "test")] == [18, 9, 27]
    model, _ = load_checkpoint(train(config, str(tmp_path / "run"), "cpu", str(out)))
    poses = predict(model, data["test"], "cpu")
    assert poses.shape == (27, 26, 3) and np.isfinite(scores(poses, data["test"], config["filter"])["MPJPE"])
    stored = model.regress(compute_features(model, data["test"], "cpu").float()).detach().numpy()  # half precision, as in the training
    assert np.abs(stored - poses).mean() < 0.01 * data["test"].pose.std()


if __name__ == "__main__":
    import pytest

    sys.exit(pytest.main([os.path.abspath(__file__), "-q"]))
