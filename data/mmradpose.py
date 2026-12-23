"""Prepared mmRadPose data (output of data/preprocess_mmradpose.py), split by person."""

from __future__ import annotations

import json
import os
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch


class MmRadPose:
    """The frames of one split: "train", "val" or "test". ``val_people`` and ``test_people`` are participant numbers, everybody
    else is training data. ``rows`` are the positions of the frames in the prepared files."""

    def __init__(self, root, split, val_people=(3,), test_people=(1, 2, 12)):
        with open(os.path.join(root, "info.json")) as f:
            names = json.load(f)["recordings"]
        person = np.array([int(re.match(r"p(\d+)_", name).group(1)) for name in names])
        val, test = np.isin(person, val_people), np.isin(person, test_people)
        if (val & test).any() or not set(val_people) | set(test_people) <= set(person.tolist()):
            raise ValueError("validation and test people must be different participants of the data set")
        recording = np.load(os.path.join(root, "rec.npy"))
        self.rows = np.flatnonzero({"train": ~val & ~test, "val": val, "test": test}[split][recording])
        self.recording = recording[self.rows]
        self.frame = np.load(os.path.join(root, "frame.npy"))[self.rows]
        self.pose = np.load(os.path.join(root, "pose.npy"), mmap_mode="r")[self.rows]  # [N, 26, 3] in mm, relative to the pelvis
        self._spectra = np.load(os.path.join(root, "spec.npy"), mmap_mode="r")

    def __len__(self):
        return len(self.rows)

    def spectra(self, start, stop):
        """Complex range-Doppler spectra of the frames start ... stop - 1, input of ``rad_cube``."""
        return torch.from_numpy(np.stack([self._spectra[r] for r in self.rows[start:stop]]))

    def batches(self, size=256, workers=6):
        """(start, spectra) of all frames in order, read ahead by a few threads."""
        starts = list(range(0, len(self), size))
        with ThreadPoolExecutor(workers) as pool:
            ahead = [pool.submit(self.spectra, s, s + size) for s in starts[: workers + 2]]
            for i, start in enumerate(starts):
                spectra = ahead.pop(0).result()
                if i + workers + 2 < len(starts):
                    s = starts[i + workers + 2]
                    ahead.append(pool.submit(self.spectra, s, s + size))
                yield start, spectra
