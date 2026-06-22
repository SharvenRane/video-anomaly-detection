"""Models for video anomaly detection.

Two architectures are provided:

* ``FrameAutoencoder`` is a small convolutional autoencoder. It compresses a
  single frame to a bottleneck and reconstructs it. Trained on normal frames,
  it reconstructs them well and struggles on anomalous ones.

* ``FramePredictor`` predicts the next frame from a short stack of previous
  frames. Trained on normal motion, its prediction error spikes when the
  future frame breaks the learned dynamic.

Both are real, fully trainable networks. They are deliberately small so the
tests run quickly on CPU, but the architecture (encoder, bottleneck, decoder
with transposed convolutions) is the standard reconstruction setup.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class FrameAutoencoder(nn.Module):
    """Convolutional autoencoder over single grayscale frames.

    Input and output shape: (batch, 1, H, W) with H and W divisible by 4.
    """

    def __init__(self, in_channels=1, base=16, latent=32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, base, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base, base * 2, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
        )
        self.to_latent = nn.Conv2d(base * 2, latent, kernel_size=1)
        self.from_latent = nn.Conv2d(latent, base * 2, kernel_size=1)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(
                base * 2, base, kernel_size=4, stride=2, padding=1
            ),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(
                base, in_channels, kernel_size=4, stride=2, padding=1
            ),
            nn.Sigmoid(),
        )

    def encode(self, x):
        return self.to_latent(self.encoder(x))

    def decode(self, z):
        return self.decoder(self.from_latent(z))

    def forward(self, x):
        return self.decode(self.encode(x))


class FramePredictor(nn.Module):
    """Predict the next frame from a stack of ``context`` previous frames.

    Input shape: (batch, context, H, W). Output shape: (batch, 1, H, W).
    The context frames are stacked along the channel dimension, which lets a
    plain 2D convolutional net read short range motion.
    """

    def __init__(self, context=3, base=16):
        super().__init__()
        self.context = context
        self.net = nn.Sequential(
            nn.Conv2d(context, base, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base, base * 2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base * 2, base, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base, 1, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x)


def make_predictor_windows(frames, context=3):
    """Build sliding windows for the predictor.

    Parameters
    ----------
    frames : torch.Tensor of shape (N, 1, H, W)
    context : number of past frames used to predict the next one

    Returns
    -------
    inputs : (N - context, context, H, W)  stacked past frames
    targets : (N - context, 1, H, W)        the frame to predict
    target_index : (N - context,) long      original frame index of each target
    """
    if frames.dim() != 4 or frames.size(1) != 1:
        raise ValueError("frames must have shape (N, 1, H, W)")
    n = frames.size(0)
    if n <= context:
        raise ValueError("need more frames than the context length")

    seq = frames[:, 0, :, :]  # (N, H, W)
    inputs = []
    targets = []
    indices = []
    for end in range(context, n):
        inputs.append(seq[end - context : end])  # (context, H, W)
        targets.append(frames[end])  # (1, H, W)
        indices.append(end)
    inputs = torch.stack(inputs, dim=0)
    targets = torch.stack(targets, dim=0)
    target_index = torch.tensor(indices, dtype=torch.long)
    return inputs, targets, target_index
