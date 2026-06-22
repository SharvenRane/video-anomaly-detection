"""Anomaly scoring and frame level evaluation."""

from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import roc_auc_score


@torch.no_grad()
def reconstruction_scores(model, frames):
    """Per frame reconstruction error from an autoencoder.

    Parameters
    ----------
    model : FrameAutoencoder
    frames : torch.Tensor of shape (N, 1, H, W)

    Returns
    -------
    scores : np.ndarray of shape (N,) mean squared error per frame
    """
    model.eval()
    recon = model(frames)
    err = (recon - frames) ** 2
    scores = err.flatten(start_dim=1).mean(dim=1)
    return scores.cpu().numpy()


@torch.no_grad()
def prediction_scores(model, frames, context=3):
    """Per frame prediction error from a future frame predictor.

    The first ``context`` frames have no prediction (no history), so they are
    assigned the minimum score of the predicted frames. The function returns
    one score per original frame so the result aligns with the label array.

    Returns
    -------
    scores : np.ndarray of shape (N,)
    """
    from .models import make_predictor_windows

    model.eval()
    inputs, targets, target_index = make_predictor_windows(frames, context=context)
    pred = model(inputs)
    err = (pred - targets) ** 2
    per_window = err.flatten(start_dim=1).mean(dim=1).cpu().numpy()

    n = frames.size(0)
    scores = np.full(n, np.nan, dtype=np.float64)
    idx = target_index.cpu().numpy()
    scores[idx] = per_window
    # Frames without a prediction get the lowest observed score so they never
    # masquerade as anomalies.
    fill = per_window.min() if per_window.size else 0.0
    scores[np.isnan(scores)] = fill
    return scores


def frame_auroc(scores, labels):
    """Frame level AUROC of anomaly scores against binary labels."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels).astype(int)
    if labels.min() == labels.max():
        raise ValueError("labels must contain both classes for AUROC")
    return float(roc_auc_score(labels, scores))


def separation(scores, labels):
    """Mean anomaly score on anomalous frames minus mean on normal frames."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels).astype(int)
    return float(scores[labels == 1].mean() - scores[labels == 0].mean())
