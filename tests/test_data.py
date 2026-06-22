import numpy as np

from src import data


def test_clip_shapes_and_range():
    frames, labels = data.make_clip(num_frames=60, size=32, seed=1)
    assert frames.shape == (60, 32, 32)
    assert labels.shape == (60,)
    assert frames.dtype == np.float32
    assert frames.min() >= 0.0 and frames.max() <= 1.0


def test_clip_has_both_classes():
    frames, labels = data.make_clip(num_frames=80, anomaly_frac=0.2, seed=2)
    assert labels.min() == 0
    assert labels.max() == 1
    # Anomaly fraction is honored approximately.
    frac = labels.mean()
    assert 0.1 < frac < 0.35


def test_clip_is_deterministic():
    f1, l1 = data.make_clip(num_frames=50, seed=7)
    f2, l2 = data.make_clip(num_frames=50, seed=7)
    assert np.array_equal(f1, f2)
    assert np.array_equal(l1, l2)


def test_different_seeds_differ():
    _, l1 = data.make_clip(num_frames=50, seed=1)
    _, l2 = data.make_clip(num_frames=50, seed=2)
    assert not np.array_equal(l1, l2)


def test_first_frame_never_anomalous():
    for seed in range(5):
        _, labels = data.make_clip(num_frames=40, anomaly_frac=0.3, seed=seed)
        assert labels[0] == 0


def test_normal_clip_smoothness():
    # Consecutive normal frames change little; the blob drifts smoothly.
    frames = data.make_normal_clip(num_frames=100, size=32)
    diffs = np.abs(np.diff(frames, axis=0)).reshape(99, -1).mean(axis=1)
    # A smooth trajectory keeps per frame change small relative to the peak.
    assert diffs.max() < 0.05


def test_frames_to_tensor_shape():
    frames = data.make_normal_clip(num_frames=10, size=32)
    t = data.frames_to_tensor(frames)
    assert tuple(t.shape) == (10, 1, 32, 32)
    assert t.dtype.is_floating_point
