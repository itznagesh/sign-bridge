# SignBridge (advanced build)

Browser-based, on-device sign language recognition. This repo is Phase 1: the
training pipeline. Raw video is never stored or uploaded; only hand landmarks
are used.

## Why this design beats a basic alphabet classifier

| Problem | Basic approach | This build |
|---|---|---|
| J and Z (motion letters) | one frame -> CNN, cannot see movement | 30-frame landmark window + velocity features, temporal model |
| Speed | CNN on full images | ~260 numbers per frame, tiny GRU, ONNX int8 in browser |
| Lighting / skin tone / camera | pixel-dependent | landmarks are normalized, so far less sensitive |
| Flicker | letter per frame | commit a letter only after stable predictions (Phase 2) |
| Different alphabets (ASL / ISL) | fixed dataset | you record your own data, any label set |

## Folder layout

```
data/<LABEL>/<n>.npy     one recorded sequence: (30, 126) raw hand landmarks
features.py              normalization + trajectory features
collect_data.py          record sequences from your webcam
train.py                 train, evaluate (per-letter), export ONNX + labels.json
```

## Setup

```
pip install opencv-python mediapipe numpy torch scikit-learn onnx
```

## Step 1: record data

```
python collect_data.py --labels A B C D E F G H I J K L M N O P Q R S T U V W X Y Z --samples 40
```

- Press SPACE to record each 1-second sequence, Q to quit.
- For J and Z, perform the full motion inside the recording window.
- Record with at least 3 different people, 2 lighting conditions, both hands
  if relevant. Variety matters more than count.
- Check which alphabet you target. ISL and ASL fingerspelling differ.

## Step 2: train

```
python train.py --data data --epochs 60
```

Outputs in `export/`: `model.onnx`, `labels.json`, `report.txt`.
Look at the per-letter accuracy first, especially J and Z, and at the
confusion pairs it prints.

## Honest evaluation

Hold out whole people, not random sequences, for the test set. Random
splits leak a person's style into both sets and inflate accuracy.
`train.py --holdout-person` support is a Phase 2 item: name files
`<person>_<n>.npy` and it will split by person.

## Roadmap

1. Phase 1 (this repo): data, features, temporal model, ONNX export.
2. Phase 2: browser app (MediaPipe Tasks Vision + onnxruntime-web), Web Worker,
   stability filter, per-letter confidence display.
3. Phase 3: word-level signs (50-100 words), LLM sentence smoothing.
4. Phase 4: teach-your-own-sign with embedding nearest-neighbor, emergency
   mode, speech to avatar.

## Metrics to report to judges

- Per-letter accuracy, with J and Z shown separately
- Accuracy on unseen people
- Median latency per prediction in the browser (ms)
- Model size (KB)
