"""Train both detectors on a synthetic clip and print frame level AUROC.

Run with:  python demo.py
"""

from src import data, scoring
from src.train import train_autoencoder, train_predictor


def main():
    normal = data.frames_to_tensor(
        data.make_normal_clip(num_frames=200, size=32, cycles=4.0)
    )
    frames, labels = data.make_clip(
        num_frames=120, size=32, anomaly_frac=0.15, seed=3, cycles=2.0
    )
    test = data.frames_to_tensor(frames)

    ae, _ = train_autoencoder(normal, epochs=80, lr=1e-3, seed=0)
    ae_scores = scoring.reconstruction_scores(ae, test)
    print(
        "autoencoder   AUROC %.3f  separation %.4f"
        % (scoring.frame_auroc(ae_scores, labels), scoring.separation(ae_scores, labels))
    )

    pr, _ = train_predictor(normal, context=3, epochs=100, lr=1e-3, seed=0)
    pr_scores = scoring.prediction_scores(pr, test, context=3)
    print(
        "predictor     AUROC %.3f  separation %.4f"
        % (scoring.frame_auroc(pr_scores, labels), scoring.separation(pr_scores, labels))
    )


if __name__ == "__main__":
    main()
