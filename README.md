# video-anomaly-detection

Frame level anomaly detection in video. The idea is simple: learn what normal
motion looks like, then flag frames the model cannot explain. Two models are
included, and both score a frame by how badly they fail on it.

* A **frame autoencoder** compresses a single frame to a small bottleneck and
  reconstructs it. After training only on normal frames, it rebuilds normal
  frames cleanly and botches anomalous ones, so reconstruction error is the
  anomaly score.
* A **future frame predictor** looks at a short stack of past frames and
  predicts the next one. When the future frame breaks the learned motion, the
  prediction error jumps, and that error is the anomaly score.

Everything runs on CPU with no downloads and no API keys. The data is
synthetic, so the whole pipeline is reproducible from a seed.

## The synthetic data

The normal dynamic is one bright Gaussian blob drifting smoothly along a fixed
circular path. Because the trajectory is regular, a model can learn it from a
couple of hundred frames. Anomalies are frames where that regularity breaks in
one of three ways:

1. the blob teleports to a random off path location,
2. a second intruder blob appears alongside the expected one,
3. a burst of noise corrupts the frame.

`make_clip` returns the frames together with a binary label per frame, so you
always know the ground truth. `make_normal_clip` returns a clean training clip
with no anomalies.

## Layout

```
src/
  data.py      synthetic clips, anomaly injection, tensor helpers
  models.py    FrameAutoencoder, FramePredictor, sliding window builder
  train.py     training loops for both models
  scoring.py   reconstruction and prediction scores, AUROC, separation
tests/         pytest behavior tests
demo.py        train both models and print frame level AUROC
```

## How scoring works

For the autoencoder, the score of a frame is the mean squared error between the
frame and its reconstruction. For the predictor, the score is the mean squared
error between the true next frame and the predicted one. The first few frames
of a clip have no prediction history, so they are assigned the lowest observed
score and never look anomalous by accident. Both score arrays line up one to
one with the label array, which makes frame level AUROC a direct call into
scikit-learn.

## Running it

Install the dependencies and run the demo:

```
pip install -r requirements.txt
python demo.py
```

On one local run the demo produced these frame level results on a 120 frame
test clip with roughly 15 percent anomalous frames:

```
autoencoder   AUROC 0.808  separation 0.0250
predictor     AUROC 0.887  separation 0.0543
```

`separation` is the mean anomaly score on anomalous frames minus the mean on
normal frames. A positive value means anomalies score higher on average, which
is the behavior we want. Your exact numbers will move a little with the seed and
the training length, but both models clear chance comfortably and the predictor
tends to lead because it watches motion rather than single frames.

## Tests

```
python -m pytest tests/ -q
```

The suite checks the data generator (shapes, value range, determinism, smooth
normal motion, both classes present), the models (shape preservation, a real
bottleneck, trainability, correct sliding windows), the scoring math (AUROC on
known cases, sign of the separation), and the end to end promise: after a short
training run, anomalous frames score higher than normal frames and frame level
AUROC beats chance for both the autoencoder and the predictor.

## Notes

The models are small on purpose so the tests stay fast on CPU, but the
architecture is the standard one: a convolutional encoder, a bottleneck, and a
decoder built from transposed convolutions for the autoencoder, and a stacked
frame convolutional net for the predictor. Swapping in larger backbones or real
video is a matter of feeding different frames into the same training and scoring
code.
