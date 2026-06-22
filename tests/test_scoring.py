import numpy as np
import pytest

from src import scoring


def test_frame_auroc_perfect_separation():
    labels = np.array([0, 0, 0, 1, 1, 1])
    scores = np.array([0.1, 0.2, 0.15, 0.9, 0.8, 0.95])
    assert scoring.frame_auroc(scores, labels) == 1.0


def test_frame_auroc_chance():
    labels = np.array([0, 1, 0, 1])
    scores = np.array([0.5, 0.5, 0.5, 0.5])
    assert abs(scoring.frame_auroc(scores, labels) - 0.5) < 1e-9


def test_frame_auroc_requires_both_classes():
    with pytest.raises(ValueError):
        scoring.frame_auroc(np.array([0.1, 0.2]), np.array([0, 0]))


def test_separation_sign():
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    assert scoring.separation(scores, labels) > 0
