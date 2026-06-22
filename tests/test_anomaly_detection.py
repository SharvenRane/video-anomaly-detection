"""End to end behavior: trained models score anomalies above normal frames.

These tests train tiny models on a few normal frames and check the two
properties the project promises: anomalous frames receive higher anomaly
scores than normal frames, and frame level AUROC clears chance by a margin.
Training is small and seeded so the tests are fast and deterministic on CPU.
"""

import numpy as np

from src import data, scoring
from src.train import train_autoencoder, train_predictor


def _build():
    normal = data.frames_to_tensor(
        data.make_normal_clip(num_frames=200, size=32, cycles=4.0)
    )
    frames, labels = data.make_clip(
        num_frames=120, size=32, anomaly_frac=0.15, seed=3, cycles=2.0
    )
    test = data.frames_to_tensor(frames)
    return normal, test, labels


def test_autoencoder_separates_and_beats_chance():
    normal, test, labels = _build()
    model, history = train_autoencoder(normal, epochs=80, lr=1e-3, seed=0)
    assert history[-1] < history[0]  # training actually reduced loss

    scores = scoring.reconstruction_scores(model, test)
    auroc = scoring.frame_auroc(scores, labels)
    sep = scoring.separation(scores, labels)

    assert sep > 0.0, "anomalous frames must score higher on average"
    assert auroc > 0.7, f"frame AUROC {auroc:.3f} should beat chance"


def test_predictor_separates_and_beats_chance():
    normal, test, labels = _build()
    model, history = train_predictor(
        normal, context=3, epochs=100, lr=1e-3, seed=0
    )
    assert history[-1] < history[0]

    scores = scoring.prediction_scores(model, test, context=3)
    auroc = scoring.frame_auroc(scores, labels)
    sep = scoring.separation(scores, labels)

    assert sep > 0.0, "anomalous frames must score higher on average"
    assert auroc > 0.7, f"frame AUROC {auroc:.3f} should beat chance"


def test_anomalous_mean_exceeds_normal_mean_autoencoder():
    normal, test, labels = _build()
    model, _ = train_autoencoder(normal, epochs=80, lr=1e-3, seed=0)
    scores = scoring.reconstruction_scores(model, test)
    labels = np.asarray(labels)
    assert scores[labels == 1].mean() > scores[labels == 0].mean()
