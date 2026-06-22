"""Synthetic video clips with injected anomalies.

The "normal" dynamic is a single bright blob that drifts smoothly across the
frame on a fixed, predictable trajectory. Anomalies are frames where that
regularity is broken: a blob teleports to a random spot, an extra object
appears, or a burst of noise corrupts the frame. A model that has learned the
normal motion should reconstruct or predict normal frames well and anomalous
frames poorly.
"""

from __future__ import annotations

import numpy as np


def _gaussian_blob(size, cy, cx, sigma, amplitude=1.0):
    """Render a single 2D Gaussian blob into a (size, size) array."""
    ys = np.arange(size, dtype=np.float32)[:, None]
    xs = np.arange(size, dtype=np.float32)[None, :]
    dist2 = (ys - cy) ** 2 + (xs - cx) ** 2
    return amplitude * np.exp(-dist2 / (2.0 * sigma**2))


def _normal_frame(t, size, sigma, margin):
    """Frame at phase t with the blob on its smooth circular trajectory."""
    radius = (size / 2.0) - margin
    center = (size - 1) / 2.0
    cy = center + radius * np.sin(2.0 * np.pi * t)
    cx = center + radius * np.cos(2.0 * np.pi * t)
    frame = _gaussian_blob(size, cy, cx, sigma)
    return np.clip(frame, 0.0, 1.0).astype(np.float32)


def make_clip(
    num_frames=120,
    size=32,
    sigma=3.0,
    margin=4.0,
    anomaly_frac=0.15,
    seed=0,
    cycles=2.0,
):
    """Generate one synthetic clip with injected anomalies.

    Returns
    -------
    frames : np.ndarray, shape (num_frames, size, size), float32 in [0, 1]
    labels : np.ndarray, shape (num_frames,), int {0 normal, 1 anomalous}
    """
    rng = np.random.default_rng(seed)
    frames = np.zeros((num_frames, size, size), dtype=np.float32)
    labels = np.zeros(num_frames, dtype=np.int64)

    phases = np.linspace(0.0, cycles, num_frames, endpoint=False)
    for i, t in enumerate(phases):
        frames[i] = _normal_frame(t, size, sigma, margin)

    # Choose which frames become anomalous. Never the first frame, so that a
    # predictor always has a normal context to start from.
    num_anom = int(round(anomaly_frac * num_frames))
    candidates = np.arange(1, num_frames)
    anom_idx = rng.choice(candidates, size=min(num_anom, candidates.size), replace=False)

    center = (size - 1) / 2.0
    radius = (size / 2.0) - margin
    for idx in anom_idx:
        labels[idx] = 1
        kind = rng.integers(0, 3)
        if kind == 0:
            # Teleport: blob jumps to a random off trajectory location.
            cy = rng.uniform(margin, size - margin)
            cx = rng.uniform(margin, size - margin)
            frames[idx] = np.clip(_gaussian_blob(size, cy, cx, sigma), 0.0, 1.0)
        elif kind == 1:
            # Extra object: the expected blob plus a second intruder blob.
            cy2 = rng.uniform(margin, size - margin)
            cx2 = rng.uniform(margin, size - margin)
            extra = _gaussian_blob(size, cy2, cx2, sigma)
            frames[idx] = np.clip(frames[idx] + extra, 0.0, 1.0)
        else:
            # Noise burst corrupting an otherwise normal frame.
            noise = rng.uniform(0.0, 1.0, size=(size, size)).astype(np.float32)
            frames[idx] = np.clip(0.4 * frames[idx] + 0.6 * noise, 0.0, 1.0)

    return frames, labels


def make_normal_clip(num_frames=200, size=32, sigma=3.0, margin=4.0, cycles=4.0):
    """Generate a clip with no anomalies, for training the models."""
    frames = np.zeros((num_frames, size, size), dtype=np.float32)
    phases = np.linspace(0.0, cycles, num_frames, endpoint=False)
    for i, t in enumerate(phases):
        frames[i] = _normal_frame(t, size, sigma, margin)
    return frames


def frames_to_tensor(frames):
    """Convert (N, H, W) float frames to a torch tensor of shape (N, 1, H, W)."""
    import torch

    arr = np.asarray(frames, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[:, None, :, :]
    return torch.from_numpy(arr)
