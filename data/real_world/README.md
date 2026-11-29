# Real-world video samples

Run from the project root:

```bash
python scripts/download_real_world_dataset.py
```

This downloads four free-fall clips and four projectile-motion clips from the
Morpheus Real-World Physics Videos dataset into separate folders.

Source: https://huggingface.co/datasets/physics-from-video/morpheus-real-world
License listed by the dataset: MIT.

The clips are 30 FPS. They are real filmed video, not synthetic renders.
The dataset does **not** provide metric calibration for this project's camera
coordinate system. In Experiment Lab, inspect each clip, choose the object's
colour, set an ROI if needed, and calibrate using a known reference length
before tracking. The existing colour-based tracker may not work equally well
on every clip; inspect the mask and tracking overlay before saving results.

Keep these experiments labelled `real-world`; do not mix their metrics with
the synthetic baseline without clearly separating the evaluation.
