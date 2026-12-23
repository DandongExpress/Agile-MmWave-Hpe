"""Run an exported ONNX model on one or more radar cubes, without PyTorch.

    python deploy/run_rpi.py --model agile.onnx --rad frames.npy      # [64, 64, 16] or [frames, 64, 64, 16]
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import onnxruntime as ort


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True)
    parser.add_argument("--rad", required=True, help="NumPy file with radar cubes; complex values are converted to magnitudes")
    parser.add_argument("--output", help="write the joints [frames, 26, 3] in mm to this .npy file")
    arguments = parser.parse_args()
    radar = np.abs(np.load(arguments.rad)).astype(np.float32)
    radar = radar[None] if radar.ndim == 3 else radar
    if radar.ndim != 4:
        raise SystemExit("expected radar cubes with the axes (frames,) range, angle, Doppler")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(arguments.model, options, providers=["CPUExecutionProvider"])
    joints, latency = [], []
    for frame in radar:
        start = time.perf_counter()
        joints.append(session.run(None, {session.get_inputs()[0].name: frame[None]})[0][0])
        latency.append((time.perf_counter() - start) * 1000)
    print(f"{len(radar)} frames, median latency {np.median(latency):.2f} ms on one CPU thread")
    if arguments.output:
        np.save(arguments.output, np.stack(joints))
    else:
        print(joints[-1])


if __name__ == "__main__":
    main()
