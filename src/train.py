"""Training loops for the autoencoder and the future frame predictor."""

from __future__ import annotations

import torch
import torch.nn as nn

from .models import FrameAutoencoder, FramePredictor, make_predictor_windows


def train_autoencoder(
    frames,
    epochs=60,
    lr=1e-3,
    base=16,
    latent=32,
    seed=0,
    log_every=0,
):
    """Train a FrameAutoencoder on normal frames.

    Parameters
    ----------
    frames : torch.Tensor of shape (N, 1, H, W), normal frames only
    Returns the trained model and the list of per epoch losses.
    """
    torch.manual_seed(seed)
    model = FrameAutoencoder(in_channels=1, base=base, latent=latent)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    model.train()
    history = []
    for epoch in range(epochs):
        opt.zero_grad()
        recon = model(frames)
        loss = loss_fn(recon, frames)
        loss.backward()
        opt.step()
        history.append(float(loss.item()))
        if log_every and (epoch % log_every == 0):
            print(f"[ae] epoch {epoch} loss {loss.item():.6f}")
    return model, history


def train_predictor(
    frames,
    context=3,
    epochs=80,
    lr=1e-3,
    base=16,
    seed=0,
    log_every=0,
):
    """Train a FramePredictor on normal frame sequences.

    Parameters
    ----------
    frames : torch.Tensor of shape (N, 1, H, W), normal frames only
    Returns the trained model and the list of per epoch losses.
    """
    torch.manual_seed(seed)
    model = FramePredictor(context=context, base=base)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    inputs, targets, _ = make_predictor_windows(frames, context=context)

    model.train()
    history = []
    for epoch in range(epochs):
        opt.zero_grad()
        pred = model(inputs)
        loss = loss_fn(pred, targets)
        loss.backward()
        opt.step()
        history.append(float(loss.item()))
        if log_every and (epoch % log_every == 0):
            print(f"[pred] epoch {epoch} loss {loss.item():.6f}")
    return model, history
