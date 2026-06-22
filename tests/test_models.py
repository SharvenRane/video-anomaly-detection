import pytest
import torch

from src import data
from src.models import (
    FrameAutoencoder,
    FramePredictor,
    make_predictor_windows,
)


def test_autoencoder_preserves_shape():
    model = FrameAutoencoder()
    x = torch.rand(4, 1, 32, 32)
    with torch.no_grad():
        y = model(x)
    assert y.shape == x.shape
    # Sigmoid output stays in the unit interval.
    assert float(y.min()) >= 0.0 and float(y.max()) <= 1.0


def test_autoencoder_bottleneck_smaller_than_input():
    model = FrameAutoencoder(base=16, latent=8)
    x = torch.rand(2, 1, 32, 32)
    z = model.encode(x)
    assert z.numel() < x.numel()


def test_predictor_output_shape():
    model = FramePredictor(context=3)
    x = torch.rand(5, 3, 32, 32)
    with torch.no_grad():
        y = model(x)
    assert y.shape == (5, 1, 32, 32)
    assert float(y.min()) >= 0.0 and float(y.max()) <= 1.0


def test_make_windows_shapes_and_alignment():
    frames = data.frames_to_tensor(data.make_normal_clip(num_frames=20, size=32))
    inputs, targets, idx = make_predictor_windows(frames, context=3)
    assert inputs.shape == (17, 3, 32, 32)
    assert targets.shape == (17, 1, 32, 32)
    assert idx.tolist() == list(range(3, 20))
    # Each target equals the original frame at its recorded index.
    assert torch.equal(targets[0, 0], frames[3, 0])


def test_make_windows_requires_enough_frames():
    frames = data.frames_to_tensor(data.make_normal_clip(num_frames=3, size=32))
    with pytest.raises(ValueError):
        make_predictor_windows(frames, context=3)


def test_autoencoder_is_trainable():
    # A single gradient step must reduce loss on a fixed batch.
    torch.manual_seed(0)
    model = FrameAutoencoder()
    x = torch.rand(8, 1, 32, 32)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    with torch.no_grad():
        before = ((model(x) - x) ** 2).mean()
    for _ in range(5):
        opt.zero_grad()
        loss = ((model(x) - x) ** 2).mean()
        loss.backward()
        opt.step()
    with torch.no_grad():
        after = ((model(x) - x) ** 2).mean()
    assert float(after) < float(before)
