# Inference without PyTorch

```bash
pip install onnx onnxruntime
python export_onnx.py --checkpoint checkpoints/<name>.pt --output agile.onnx     # on the computer with PyTorch
python deploy/run_rpi.py --model agile.onnx --rad frames.npy                     # on the device
```

The exported model contains the physics-guided front end and the regressor. Its input is a magnitude cube with the axes range (64), angle (64: 32 azimuth, then 32 elevation beams) and Doppler (16), as made by `rad_cube` in `data/radar.py`. Reading the radar and computing the cube depend on the board and are not part of this repository.
