"""Export a checkpoint to ONNX for inference without PyTorch, for example on a Raspberry Pi (see deploy/).

    python export_onnx.py --checkpoint checkpoints/<name>.pt --output agile.onnx

The exported model contains the front end and the PRN: radar cube [batch, 64, 64, 16] -> joints [batch, 26, 3] in mm.
"""

from __future__ import annotations

import argparse

import torch

from evaluate import load_checkpoint


def export(checkpoint, output):
    model, _ = load_checkpoint(checkpoint)
    torch.onnx.export(
        model, (torch.rand(1, 64, 64, 16),), output, opset_version=18, dynamo=False,
        input_names=["radar_cube"], output_names=["joints"], dynamic_axes={"radar_cube": {0: "batch"}, "joints": {0: "batch"}},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="agile.onnx")
    a = parser.parse_args()
    export(a.checkpoint, a.output)
    print(f"Exported {a.output}")
