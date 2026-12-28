# Agile mmWave HPE

**ICME 2026** | [Paper](https://arxiv.org/abs/2603.08236) | [IEEE Xplore](https://doi.org/10.1109/icme66108.2026.11790633) | [Tutorial](https://dandongexpress.github.io/RadarHPE-Toolbox/) | [Colab](https://colab.research.google.com/github/DandongExpress/RadarHPE-Toolbox/blob/main/notebooks/radar_to_pose.ipynb) | [Hugging Face](https://huggingface.co/shuntian-zheng/Agile-mmWave-HPE)

[Shuntian Zheng](https://zhengshuntian.github.io/), Jiaqi Li, Minzhe Ni, Xiaoman Lu, Yu Guan

Code for *Why Learn What Physics Already Knows? Realizing Agile mmWave-based Human Pose Estimation via Physics-Guided Preprocessing*: a radar front end without learned parameters, followed by a small regressor. Data preparation, pre-trained weights, training and testing on the public mmRadPose dataset run with one command.

***Update: We have provided the complete code and weight files for Agile, tested on the mmRadPose dataset, which includes 3D labels derived from motion capture, making it particularly well-suited for analyzing patterns in accuracy variations regarding position and velocity.***

**You can run the tests with a single click.**

**New to mmWave radar?** The [step-by-step tutorial](https://dandongexpress.github.io/RadarHPE-Toolbox/) starts with the raw radar signal and ends with a 3D pose. Agile is one of the three models in it. It uses a small sample of real data, so you do not need to download the full dataset. You can also run it [in Colab](https://colab.research.google.com/github/DandongExpress/RadarHPE-Toolbox/blob/main/notebooks/radar_to_pose.ipynb).

<p align="center">
  <img src="assets/visualization.png" width="99%">
</p>

---

## Overview

mmWave radar senses people without a camera and works in the dark. Many radar pose networks spend most of their parameters on a learned front end. This project replaces that front end with fixed operations from radar physics and human kinematics, and learns only a small regressor.

```mermaid
flowchart LR
    RAD["Radar cube\nrange x angle x Doppler"] --> SSP["SSP\nwhere a person can be"]
    SSP --> MCP["MCP\nhow a person can move"]
    MCP --> HMSF["HMSF\ntorso, limb, joint scale"]
    HMSF --> PRN["PRN\ntwo hidden layers"]
    PRN --> Pose["3D pose"]
```

1. **Spatial Structure Preservation (SSP)** keeps the range and angle region where a person can be.
2. **Motion Continuity Preservation (MCP)** takes the dominant Doppler velocity of every cell, keeps the cells that move like a person, and describes the motion of the whole frame with three numbers.
3. **Hierarchical Multi-Scale Fusion (HMSF)** builds three versions of the cube with average pooling: coarse (torso), medium (limbs), fine (joints).
4. **Pose Regression Network (PRN)** maps the pooled features to the 3D joints. It is an MLP with two hidden layers and the only learned part, 5.1 M parameters.

The model sees one frame at a time.

| Paper | Code |
|---|---|
| SSP, Eq. (1)-(2) | `SpatialStructurePreservation` in `models/physics.py` |
| MCP, Eq. (3)-(7) | `MotionContinuityPreservation` in `models/physics.py` |
| HMSF, Eq. (8)-(9) | `HierarchicalMultiScaleFusion` in `models/physics.py` |
| Pooling, Eq. (10) | `front_end` in `models/agile_hpe.py` |
| PRN, Eq. (11)-(12) | `models/pose_regressor.py` |

### Settings for mmRadPose

- **Pooling.** Every scale is pooled to its own small grid of range × angle × Doppler cells: 4 × 4 × 4 (coarse), 8 × 8 × 8 (medium) and 16 × 16 × 16 (fine). The regressor therefore knows where in the scene the energy is. Global pooling, as written in Eq. (10), is the setting `pooling: [[1, 1, 1], [1, 1, 1], [1, 1, 1]]`.
- **Angle axis.** The radar of mmRadPose has a 2D antenna array. The 64 angle cells are 32 azimuth beams followed by 32 elevation beams.
- **Thresholds.** The region of SSP is 2.4 to 5.0 m and ±60°, where the participants stand. The velocity limits of MCP are wide, because most body parts move slowly in this dataset.
- **Scaling.** Static returns are removed, and the magnitudes enter as logarithms relative to the mean of the frame.

---

## Getting Started

### Requirements

- Python >= 3.9, PyTorch >= 2.1 (tested with Python 3.11 and PyTorch 2.14)
- An NVIDIA GPU with about 3 GB of free memory; testing also runs on the CPU, slowly
- Disk space for mmRadPose: 71 GB for the download, 71 GB unpacked, 22 GB for the prepared data

```bash
git clone https://github.com/DandongExpress/Agile-MmWave-Hpe.git
cd Agile-MmWave-Hpe
pip install -r requirements.txt
```

### Quick start: mmRadPose in one command

1. Download `mmRadPose_rawdata.tar` from [Zenodo](https://zenodo.org/records/14738837) and unpack it into `data/`:

   ```bash
   tar -xf mmRadPose_rawdata.tar -C data/
   ```

   ```
   data/mmRadPose_rawdata/
   ├── radar/       # data_cube_parsed_<id>.npz
   └── skeletons/   # skeleton_<id>.npy
   ```

2. Run

   ```bash
   python run.py --data data/mmRadPose_rawdata
   ```

   This prepares the data (once, about 15 minutes), builds the model, loads the [pre-trained checkpoints](#pre-trained-checkpoints) and tests them. At the end it prints MPJPE, PA-MPJPE, MPJVE and AKV on the test people, frame by frame and with the [motion filter](#motion-filter).

3. To also train the model from scratch and test it in the same way, add `--train`:

   ```bash
   python run.py --data data/mmRadPose_rawdata --train
   ```

   On an RTX 4090 this takes one to two minutes.

**Already prepared the data for [PULSE](https://github.com/DandongExpress/Doppler-Prompting-for-Stable-mmWave-based-Human-Pose-Estimation)?** The format is the same. Use that folder and skip the preparation:

```bash
python run.py --prepared ../PULSE/data/mmradpose_prepared
```

Useful options: `--seeds 0` tests one checkpoint instead of three, `--train_seeds 0 1 2` trains several models. `python run.py --help` lists all of them.

**Split.** The split is by person: participants 1, 2 and 12 are the test set, participant 3 is the validation set, the other eight are the training set. It can be changed in `configs/mmradpose.yaml`.

**Metrics.** MPJPE and PA-MPJPE (after the best rotation and translation) in mm over 26 joints relative to the pelvis; the paper calls them MAJPE and PA-MAJPE. MPJVE is the error of the joint velocity and AKV the mean speed of the predicted joints, both in mm per frame.

### Step by step

`run.py` calls these scripts, which can also be used on their own:

```bash
# raw recordings -> data/mmradpose_prepared
python data/preprocess_mmradpose.py --data data/mmRadPose_rawdata

# train
python train.py --config configs/mmradpose.yaml --out runs/seed0

# test any checkpoint, frame by frame or with the motion filter
python evaluate.py --checkpoint runs/seed0/last.pt
python evaluate.py --checkpoint runs/seed0/last.pt --filter
```

### Use the model in your own code

```python
import torch
from data.radar import rad_cube
from evaluate import load_checkpoint, open_split

model, config = load_checkpoint("checkpoints/<name>.pt", "cuda")
data = open_split("data/mmradpose_prepared", "test", config)

spectra = data.spectra(0, 8)                                       # the first 8 test frames
cube = rad_cube(spectra.cuda(), config["model"]["range_axis_m"])   # [8, 64 range, 64 angle, 16 Doppler]
with torch.no_grad():
    joints = model(cube)                                           # [8, 26, 3] in mm, relative to the pelvis
```

### Motion filter

The model has no memory, so its output jitters from frame to frame. `models/motion_filter.py` is an optional causal filter without learned parameters: each joint follows the new prediction by half of the change and ignores changes below 30 mm. It uses the previous output, so results with the filter are not single-frame results. It is not part of the paper.

---

## Pre-trained Checkpoints

| Model | Dataset | Input | Parameters | Files |
|---|---|---|---|---|
| Agile mmWave HPE | mmRadPose | current frame | 5.1 M | [seed 0](checkpoints/Agile-1F_mmRadPose_26j_test-p1p2p12_ep20_seed0.pt) · [seed 1](checkpoints/Agile-1F_mmRadPose_26j_test-p1p2p12_ep20_seed1.pt) · [seed 2](checkpoints/Agile-1F_mmRadPose_26j_test-p1p2p12_ep20_seed2.pt) |

The files are in `checkpoints/` and come with `git clone`. Each one holds the weights in half precision and the full configuration. The file name gives the model, the dataset, the number of joints, the test people, the epochs and the seed.

The same files are on [Hugging Face](https://huggingface.co/shuntian-zheng/Agile-mmWave-HPE). With the [RadarHPE-Toolbox](https://github.com/DandongExpress/RadarHPE-Toolbox) you can load them in two lines, without preparing any data:

```bash
pip install huggingface_hub git+https://github.com/DandongExpress/RadarHPE-Toolbox.git
```

```python
import radarhpe

model = radarhpe.create_model('agile_hpe', pretrained='shuntian-zheng/Agile-mmWave-HPE')
predicted, true = radarhpe.predict(model, radarhpe.load_sample())[1]     # [60 frames, 26 joints, 3] in mm
```

---

## Results in the paper (HuPR)

| | Agile mmWave HPE |
|---|---:|
| Parameters | 5.1 M |
| MAJPE | 64.16 mm |
| PA-MAJPE | 60.29 mm |
| Raspberry Pi 5 throughput | 18.2 FPS |

These numbers are from the paper and were measured on HuPR. The checkpoints here are trained on mmRadPose, a different dataset with other people, radar and joints, so the two cannot be compared.

---

## Repository Structure

```
Agile-MmWave-Hpe/
├── run.py                     # Everything in one command: data, weights, test, training
├── train.py                   # Training
├── evaluate.py                # Test one checkpoint
├── metrics.py                 # MPJPE, PA-MPJPE, MPJVE, AKV
├── export_onnx.py             # Export for inference without PyTorch
├── configs/mmradpose.yaml     # All settings
├── checkpoints/               # Pre-trained weights
├── weights.json               # Names and checksums of the weights
├── data/                      # Place the dataset here
│   ├── preprocess_mmradpose.py   # Raw recordings -> prepared data
│   ├── radar.py               # Radar processing: spectra -> radar cube
│   └── mmradpose.py           # Prepared data, split by person
├── models/
│   ├── physics.py             # SSP, MCP, HMSF
│   ├── pose_regressor.py      # PRN
│   ├── agile_hpe.py           # The complete model
│   └── motion_filter.py       # Optional causal filter of the output
├── deploy/                    # Inference with ONNX Runtime
└── tests/                     # Unit tests, no dataset needed
```

---

## Hyperparameters

Settings of `configs/mmradpose.yaml`:

| Parameter | Value |
|---|---|
| Radar cube (range × angle × Doppler) | 64 × 64 × 16 |
| SSP region | 2.4 to 5.0 m, ±60° |
| MCP velocity | 0.05 to 3.0 m/s |
| MCP local standard deviation | at most 3.0 m/s, 3 × 3 window |
| HMSF kernels | 9 (coarse), 5 (medium) |
| Pooled grids | 4 × 4 × 4, 8 × 8 × 8, 16 × 16 × 16 |
| PRN hidden layers | 904, 904 |
| Loss | mean joint distance |
| Optimizer | AdamW, weight decay 0.05 |
| Learning rate | one-cycle, at most 1e-3 |
| Batch size | 256 |
| Epochs | 20 |

---

## Related Projects

- [RadarHPE-Toolbox](https://github.com/DandongExpress/RadarHPE-Toolbox): tutorial, shared data loaders, metrics and models for mmWave human pose estimation
- [VideoRadarSim](https://github.com/DandongExpress/VideoRadarSim): turns videos of people into simulated mmWave radar data with 3D poses, with one command
- [RadarSceneStudio](https://github.com/DandongExpress/RadarSceneStudio): turns a sentence or a few lines of text into a room with people who move, as input for VideoRadarSim
- [RadarFieldKit](https://github.com/DandongExpress/RadarFieldKit): an engineering project for radar sensing in real rooms, on affordable hardware without a GPU, with a known worst-case time for every frame
- [PULSE](https://github.com/DandongExpress/Doppler-Prompting-for-Stable-mmWave-based-Human-Pose-Estimation) (ICML 2026): Doppler as a screened motion prompt, for stable poses
- [PPPR](https://github.com/DandongExpress/PPPR) (ACM IMWUT): an input for pose networks that describes each joint as one Gaussian, with an [interactive demo](https://dandongexpress.github.io/PPPR/)

---

## Citation

```bibtex
@article{zheng2026learn,
  title={Why Learn What Physics Already Knows? Realizing Agile mmWave-based Human Pose Estimation via Physics-Guided Preprocessing},
  author={Zheng, Shuntian and Li, Jiaqi and Ni, Minzhe and Lu, Xiaoman and Guan, Yu},
  journal={arXiv preprint arXiv:2603.08236},
  year={2026}
}
```

---

## Licence

This project is released under the Apache License 2.0.

The mmRadPose dataset has its own licence (CC BY-SA 4.0); see its [download page](https://zenodo.org/records/14738837).
