"""Shared helpers: analytic (video-free) tracks for fast discovery tests."""
import numpy as np

G = 9.81


def analytic_tracks(n=8, noise=0.0, seed=0, n_frames=30, fps=30):
    rng = np.random.default_rng(seed)
    t = np.arange(n_frames) / fps
    out = {}
    for i in range(n):
        x0, y0 = rng.uniform(0.5, 6), rng.uniform(1, 8)
        vx, vy = rng.uniform(-1, 6), rng.uniform(-1, 6)
        x = x0 + vx * t + rng.normal(0, noise, t.size)
        y = y0 + vy * t - 0.5 * G * t ** 2 + rng.normal(0, noise, t.size)
        out[f"e{i}"] = np.column_stack([t, x, y])
    return out
